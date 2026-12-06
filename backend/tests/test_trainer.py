"""
Tests for the training utilities in training/trainer.py.

A tiny bigram-style language model is used so the tests run in a
fraction of a second while exercising the real training loop.
"""

import math

import pytest
import tiktoken
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from training.trainer import (
    cal_loss_batch,
    cal_loss_loader,
    evaluate_model,
    generate_text,
    text_to_token,
    token_to_text,
    train_model_simple,
)

VOCAB = 10
CONTEXT = 6


class TinyLM(nn.Module):
    """Minimal model with the same interface as GPTModel (incl. pos_emb)."""

    def __init__(self, vocab=VOCAB, context=CONTEXT, dim=16):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, dim)
        self.pos_emb = nn.Embedding(context, dim)
        self.out_head = nn.Linear(dim, vocab)

    def forward(self, idx):
        pos = torch.arange(idx.shape[1], device=idx.device)
        return self.out_head(self.tok_emb(idx) + self.pos_emb(pos))


class NextTokenModel(nn.Module):
    """Always predicts (last token + 1) % vocab and records the inputs it sees."""

    def __init__(self, vocab=VOCAB):
        super().__init__()
        self.vocab = vocab
        self.seen_lengths = []

    def forward(self, idx):
        self.seen_lengths.append(idx.shape[1])
        logits = torch.zeros(idx.shape[0], idx.shape[1], self.vocab)
        nxt = (idx + 1) % self.vocab
        logits.scatter_(2, nxt.unsqueeze(-1), 10.0)
        return logits


class UniformModel(nn.Module):
    """Returns all-zero logits, i.e. a uniform distribution over the vocabulary."""

    def forward(self, idx):
        return torch.zeros(idx.shape[0], idx.shape[1], VOCAB)


class DigitTokenizer:
    """Maps the characters '0'-'9' to token ids 0-9."""

    def encode(self, text, allowed_special=None):
        return [int(c) for c in text if c.isdigit()]

    def decode(self, ids):
        return "".join(str(i) for i in ids)


def make_loader(n_batches=3, batch_size=2, seq_len=CONTEXT):
    """Counting sequences: target is input shifted by one (mod VOCAB)."""
    n = n_batches * batch_size
    starts = torch.arange(n).unsqueeze(1)
    x = (starts + torch.arange(seq_len)) % VOCAB
    y = (x + 1) % VOCAB
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=False)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(123)


class TestTokenConversion:
    def test_text_to_token_adds_batch_dim(self):
        tok = tiktoken.get_encoding("gpt2")
        t = text_to_token("Hello world", tok)
        assert t.dim() == 2
        assert t.shape[0] == 1
        assert t.dtype == torch.long

    def test_roundtrip(self):
        tok = tiktoken.get_encoding("gpt2")
        text = "Every effort moves you forward."
        assert token_to_text(text_to_token(text, tok), tok) == text

    def test_allows_endoftext(self):
        tok = tiktoken.get_encoding("gpt2")
        t = text_to_token("a<|endoftext|>b", tok)
        assert 50256 in t.squeeze(0).tolist()


class TestGenerateText:
    def test_appends_requested_number_of_tokens(self):
        idx = torch.tensor([[1, 2]])
        out = generate_text(NextTokenModel(), idx, max_new_token=4, context_size=CONTEXT)
        assert out.shape == (1, 6)
        assert out.tolist() == [[1, 2, 3, 4, 5, 6]]

    def test_zero_new_tokens_returns_input(self):
        idx = torch.tensor([[3, 4]])
        out = generate_text(NextTokenModel(), idx, max_new_token=0, context_size=CONTEXT)
        assert torch.equal(out, idx)

    def test_truncates_context(self):
        model = NextTokenModel()
        idx = torch.tensor([[0, 1, 2, 3, 4]])
        generate_text(model, idx, max_new_token=5, context_size=3)
        assert model.seen_lengths == [3, 3, 3, 3, 3]

    def test_batched_generation(self):
        idx = torch.tensor([[0], [7]])
        out = generate_text(NextTokenModel(), idx, max_new_token=3, context_size=CONTEXT)
        assert out.tolist() == [[0, 1, 2, 3], [7, 8, 9, 0]]


class TestLoss:
    def test_uniform_logits_give_log_vocab_loss(self):
        x = torch.randint(0, VOCAB, (2, 4))
        y = torch.randint(0, VOCAB, (2, 4))
        loss = cal_loss_batch(x, y, UniformModel(), "cpu")
        assert loss.item() == pytest.approx(math.log(VOCAB), rel=1e-6)

    def test_confident_correct_model_has_low_loss(self):
        x = torch.tensor([[1, 2, 3]])
        y = (x + 1) % VOCAB
        loss = cal_loss_batch(x, y, NextTokenModel(), "cpu")
        assert loss.item() < 1e-3

    def test_loss_loader_empty_returns_nan(self):
        empty = DataLoader(TensorDataset(torch.empty(0, 4, dtype=torch.long),
                                         torch.empty(0, 4, dtype=torch.long)))
        assert math.isnan(cal_loss_loader(empty, UniformModel(), "cpu"))

    def test_loss_loader_averages_over_batches(self):
        loss = cal_loss_loader(make_loader(), UniformModel(), "cpu")
        assert loss == pytest.approx(math.log(VOCAB), rel=1e-6)

    @pytest.mark.parametrize("num_batches, expected_calls", [(None, 3), (2, 2), (99, 3)])
    def test_loss_loader_respects_num_batches(self, num_batches, expected_calls):
        model = NextTokenModel()
        cal_loss_loader(make_loader(n_batches=3), model, "cpu", num_batches=num_batches)
        assert len(model.seen_lengths) == expected_calls


class TestEvaluateModel:
    def test_returns_losses_and_restores_train_mode(self):
        model = TinyLM().train()
        train_loss, val_loss = evaluate_model(
            model, make_loader(), make_loader(), "cpu", eval_iter=2
        )
        assert model.training
        assert math.isfinite(train_loss)
        assert math.isfinite(val_loss)


class TestTrainModelSimple:
    def test_loss_decreases_and_tracking_is_consistent(self, capsys):
        model = TinyLM()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.05)
        train_loader = make_loader(n_batches=3)
        val_loader = make_loader(n_batches=1)

        initial = cal_loss_loader(train_loader, model, "cpu")
        train_losses, val_losses, tokens_seen = train_model_simple(
            model,
            train_loader,
            val_loader,
            optimizer,
            device="cpu",
            num_epoch=10,
            eval_freq=5,
            eval_iter=1,
            start_context="123",
            tokenizer=DigitTokenizer(),
        )

        # 3 batches * 10 epochs = 30 steps, evaluated at steps 0, 5, ..., 25
        assert len(train_losses) == len(val_losses) == len(tokens_seen) == 6
        assert tokens_seen == sorted(tokens_seen)
        assert tokens_seen[0] == 2 * CONTEXT  # one batch of 2 x CONTEXT tokens
        assert cal_loss_loader(train_loader, model, "cpu") < initial / 2

        out = capsys.readouterr().out
        assert "Train loss" in out and "Val loss" in out
