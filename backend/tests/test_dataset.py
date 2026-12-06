"""
Tests for the sliding-window dataset and dataloader in data/dataset.py.
"""

import pytest
import tiktoken
import torch

from data import GPTDatasetV1, create_dataloader


class CharTokenizer:
    """Deterministic tokenizer: one token per character (its code point)."""

    def encode(self, text, allowed_special=None):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


@pytest.fixture
def tokenizer():
    return CharTokenizer()


TEXT = "abcdefghijklmnopqrstuvwxyz"  # 26 tokens with CharTokenizer


class TestGPTDatasetV1:
    @pytest.mark.parametrize(
        "max_len, stride, expected_len",
        [
            (4, 1, 22),   # i in range(0, 22, 1)
            (4, 4, 6),    # i in range(0, 22, 4)
            (5, 3, 7),    # i in range(0, 21, 3)
            (25, 1, 1),   # exactly one window fits
        ],
    )
    def test_number_of_windows(self, tokenizer, max_len, stride, expected_len):
        ds = GPTDatasetV1(TEXT, tokenizer, max_len=max_len, stride=stride)
        assert len(ds) == expected_len

    def test_text_shorter_than_window_yields_empty_dataset(self, tokenizer):
        ds = GPTDatasetV1("abc", tokenizer, max_len=10, stride=1)
        assert len(ds) == 0

    def test_target_is_input_shifted_by_one(self, tokenizer):
        ds = GPTDatasetV1(TEXT, tokenizer, max_len=4, stride=1)
        for idx in range(len(ds)):
            x, y = ds[idx]
            assert x.shape == y.shape == (4,)
            assert torch.equal(x[1:], y[:-1])

    def test_window_contents_follow_stride(self, tokenizer):
        ds = GPTDatasetV1(TEXT, tokenizer, max_len=3, stride=2)
        x0, y0 = ds[0]
        x1, y1 = ds[1]
        assert tokenizer.decode(x0.tolist()) == "abc"
        assert tokenizer.decode(y0.tolist()) == "bcd"
        assert tokenizer.decode(x1.tolist()) == "cde"
        assert tokenizer.decode(y1.tolist()) == "def"

    def test_items_are_long_tensors(self, tokenizer):
        x, y = GPTDatasetV1(TEXT, tokenizer, max_len=4, stride=1)[0]
        assert x.dtype == torch.long
        assert y.dtype == torch.long

    def test_works_with_gpt2_tokenizer_and_endoftext(self):
        tok = tiktoken.get_encoding("gpt2")
        text = "Hello world, this is a test. <|endoftext|> Another document begins here."
        ds = GPTDatasetV1(text, tok, max_len=4, stride=2)
        assert len(ds) > 0
        all_ids = torch.cat([x for x, _ in (ds[i] for i in range(len(ds)))]).tolist()
        assert 50256 in all_ids  # <|endoftext|> is encoded as a single special token


class TestCreateDataloader:
    def test_batch_shapes(self, tokenizer):
        loader = create_dataloader(
            TEXT, tokenizer, batch_size=4, max_len=5, stride=1, shuffle=False
        )
        x, y = next(iter(loader))
        assert x.shape == (4, 5)
        assert y.shape == (4, 5)

    def test_drop_last(self, tokenizer):
        # 22 windows with max_len=4, stride=1
        kept = create_dataloader(
            TEXT, tokenizer, batch_size=5, max_len=4, stride=1, shuffle=False, drop_last=True
        )
        not_dropped = create_dataloader(
            TEXT, tokenizer, batch_size=5, max_len=4, stride=1, shuffle=False, drop_last=False
        )
        assert len(kept) == 4
        assert len(not_dropped) == 5

    def test_no_shuffle_preserves_order(self, tokenizer):
        loader = create_dataloader(
            TEXT, tokenizer, batch_size=2, max_len=3, stride=3, shuffle=False
        )
        x, _ = next(iter(loader))
        assert tokenizer.decode(x[0].tolist()) == "abc"
        assert tokenizer.decode(x[1].tolist()) == "def"
