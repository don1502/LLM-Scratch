"""
Tests for the inference helpers in generate.py:
the sampling loop in ``generate`` and the TF -> PyTorch weight mapping
in ``assign_weights``.
"""

import numpy as np
import pytest
import torch
import torch.nn as nn

from generate import assign_weights, generate
from transformer.layerNormalization import LayerNorm
from transformer.transformerBlock import TransformerBlock

EOT = 50256
VOCAB = 50257


class CharTokenizer:
    """One token per character (its code point)."""

    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


class ScriptedModel(nn.Module):
    """
    Deterministic fake LM: strongly predicts ``next_fn(last_token)``.
    Records the context length of every forward call.
    """

    def __init__(self, next_fn):
        super().__init__()
        self.next_fn = next_fn
        self.seen_lengths = []
        self.dummy = nn.Parameter(torch.zeros(1))  # so .to(device) / .eval() behave

    def forward(self, idx):
        self.seen_lengths.append(idx.shape[1])
        logits = torch.full((idx.shape[0], idx.shape[1], VOCAB), -10.0)
        nxt = self.next_fn(idx[0, -1].item())
        logits[:, -1, nxt] = 10.0
        return logits


def increment(token):
    return token + 1


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


class TestGenerate:
    def test_greedy_returns_only_continuation(self):
        out = generate(
            ScriptedModel(increment), CharTokenizer(), "a",
            max_new_tokens=3, temperature=0.0,
        )
        assert out == "bcd"

    def test_respects_max_new_tokens(self):
        model = ScriptedModel(increment)
        out = generate(model, CharTokenizer(), "a", max_new_tokens=5, temperature=0.0)
        assert len(out) == 5
        assert len(model.seen_lengths) == 5

    def test_stops_and_strips_end_of_text(self):
        def eot_after_c(token):
            return EOT if token == ord("c") else token + 1

        model = ScriptedModel(eot_after_c)
        out = generate(model, CharTokenizer(), "a", max_new_tokens=50, temperature=0.0)
        assert out == "bc"
        assert len(model.seen_lengths) == 3  # b, c, <EOT>

    def test_immediate_end_of_text_returns_empty_string(self):
        out = generate(
            ScriptedModel(lambda t: EOT), CharTokenizer(), "hello",
            max_new_tokens=10, temperature=0.7,
        )
        assert out == ""

    def test_top_k_one_equals_greedy(self):
        kwargs = dict(max_new_tokens=6)
        greedy = generate(ScriptedModel(increment), CharTokenizer(), "k",
                          temperature=0.0, **kwargs)
        sampled = generate(ScriptedModel(increment), CharTokenizer(), "k",
                           temperature=1.5, top_k=1, **kwargs)
        assert sampled == greedy == "lmnopq"

    def test_sampling_only_picks_from_top_k(self):
        class TwoChoiceModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.dummy = nn.Parameter(torch.zeros(1))

            def forward(self, idx):
                logits = torch.full((idx.shape[0], idx.shape[1], VOCAB), -1.0)
                logits[:, -1, ord("x")] = 5.0
                logits[:, -1, ord("y")] = 4.9
                return logits

        out = generate(TwoChoiceModel(), CharTokenizer(), "a",
                       max_new_tokens=200, temperature=1.0, top_k=2)
        assert set(out) <= {"x", "y"}
        assert set(out) == {"x", "y"}  # both should appear in 200 near-uniform draws

    def test_context_is_truncated_to_1024_tokens(self):
        model = ScriptedModel(lambda t: ord("z"))
        prompt = "a" * 1100
        generate(model, CharTokenizer(), prompt, max_new_tokens=3, temperature=0.0)
        assert model.seen_lengths == [1024, 1024, 1024]

    def test_puts_model_in_eval_mode(self):
        model = ScriptedModel(increment).train()
        generate(model, CharTokenizer(), "a", max_new_tokens=1, temperature=0.0)
        assert not model.training


# --------------------------------------------------------------------------- #
# assign_weights
# --------------------------------------------------------------------------- #

CFG = {
    "vocab_size": 20,
    "context_length": 8,
    "emb_dim": 12,
    "n_heads": 3,
    "n_layers": 2,
    "drop_rate": 0.0,
    "qkv_bias": True,
}


class TinyGPT(nn.Module):
    """Same attribute layout as GPTModel, without importing GPTmodel.py
    (which runs a full 124M forward pass at import time)."""

    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.trf_blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)


def fake_tf_params(cfg, rng):
    """Random params with the exact shapes/layout of an OpenAI GPT-2 checkpoint."""
    d, v, c = cfg["emb_dim"], cfg["vocab_size"], cfg["context_length"]

    def r(*shape):
        return rng.standard_normal(shape).astype(np.float32)

    return {
        "wte": r(v, d),
        "wpe": r(c, d),
        "g": r(d),
        "b": r(d),
        "blocks": [
            {
                "attn": {
                    "c_attn": {"w": r(d, 3 * d), "b": r(3 * d)},
                    "c_proj": {"w": r(d, d), "b": r(d)},
                },
                "mlp": {
                    "c_fc": {"w": r(d, 4 * d), "b": r(4 * d)},
                    "c_proj": {"w": r(4 * d, d), "b": r(d)},
                },
                "ln_1": {"g": r(d), "b": r(d)},
                "ln_2": {"g": r(d), "b": r(d)},
            }
            for _ in range(cfg["n_layers"])
        ],
    }


class TestAssignWeights:
    @pytest.fixture
    def loaded(self):
        params = fake_tf_params(CFG, np.random.default_rng(0))
        model = TinyGPT(CFG)
        assign_weights(model, params)
        return model, params

    def test_embeddings_and_output_head(self, loaded):
        model, p = loaded
        np.testing.assert_array_equal(model.tok_emb.weight.detach().numpy(), p["wte"])
        np.testing.assert_array_equal(model.pos_emb.weight.detach().numpy(), p["wpe"])
        np.testing.assert_array_equal(model.out_head.weight.detach().numpy(), p["wte"])
        np.testing.assert_array_equal(model.final_norm.scale.detach().numpy(), p["g"])
        np.testing.assert_array_equal(model.final_norm.shift.detach().numpy(), p["b"])

    def test_qkv_split_and_transpose(self, loaded):
        model, p = loaded
        d = CFG["emb_dim"]
        for block, bp in zip(model.trf_blocks, p["blocks"]):
            w, b = bp["attn"]["c_attn"]["w"], bp["attn"]["c_attn"]["b"]
            att = block.attention
            np.testing.assert_array_equal(att.w_query.weight.detach().numpy(), w[:, :d].T)
            np.testing.assert_array_equal(att.w_key.weight.detach().numpy(), w[:, d:2 * d].T)
            np.testing.assert_array_equal(att.w_value.weight.detach().numpy(), w[:, 2 * d:].T)
            np.testing.assert_array_equal(att.w_query.bias.detach().numpy(), b[:d])
            np.testing.assert_array_equal(att.w_key.bias.detach().numpy(), b[d:2 * d])
            np.testing.assert_array_equal(att.w_value.bias.detach().numpy(), b[2 * d:])

    def test_projection_mlp_and_layernorms(self, loaded):
        model, p = loaded
        for block, bp in zip(model.trf_blocks, p["blocks"]):
            np.testing.assert_array_equal(
                block.attention.out_proj.weight.detach().numpy(), bp["attn"]["c_proj"]["w"].T)
            np.testing.assert_array_equal(
                block.ff.layer[0].weight.detach().numpy(), bp["mlp"]["c_fc"]["w"].T)
            np.testing.assert_array_equal(
                block.ff.layer[2].weight.detach().numpy(), bp["mlp"]["c_proj"]["w"].T)
            np.testing.assert_array_equal(block.norm1.scale.detach().numpy(), bp["ln_1"]["g"])
            np.testing.assert_array_equal(block.norm2.shift.detach().numpy(), bp["ln_2"]["b"])

    def test_loaded_model_shapes_are_consistent(self, loaded):
        """Every assigned tensor must have the shape the module expects."""
        model, _ = loaded
        fresh = TinyGPT(CFG)
        fresh_shapes = {k: v.shape for k, v in fresh.state_dict().items()}
        loaded_shapes = {k: v.shape for k, v in model.state_dict().items()}
        assert loaded_shapes == fresh_shapes
