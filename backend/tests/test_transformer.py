"""
Unit tests for the transformer building blocks:
GELU, LayerNorm, FeedForward, MultiHeadAttention and TransformerBlock.
"""

import pytest
import torch
import torch.nn as nn

from transformer.geluFunction import GELU
from transformer.layerNormalization import LayerNorm
from transformer.feedForward import FeedForward
from transformer.MultiheadAttention import MultiHeadAttention
from transformer.transformerBlock import TransformerBlock


@pytest.fixture
def cfg():
    """A tiny GPT-style config so tests run fast on CPU."""
    return {
        "vocab_size": 100,
        "context_length": 8,
        "emb_dim": 16,
        "n_heads": 4,
        "n_layers": 2,
        "drop_rate": 0.0,
        "qkv_bias": False,
    }


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(123)


# --------------------------------------------------------------------------- #
# GELU
# --------------------------------------------------------------------------- #

class TestGELU:
    def test_zero_maps_to_zero(self):
        assert GELU()(torch.tensor([0.0])).item() == pytest.approx(0.0)

    def test_preserves_shape(self):
        x = torch.randn(2, 3, 5)
        assert GELU()(x).shape == x.shape

    def test_matches_pytorch_tanh_approximation(self):
        x = torch.linspace(-5, 5, steps=101)
        expected = nn.functional.gelu(x, approximate="tanh")
        torch.testing.assert_close(GELU()(x), expected, atol=1e-6, rtol=1e-5)

    def test_asymptotic_behaviour(self):
        x = torch.tensor([-10.0, 10.0])
        out = GELU()(x)
        assert out[0].item() == pytest.approx(0.0, abs=1e-6)
        assert out[1].item() == pytest.approx(10.0, abs=1e-6)


# --------------------------------------------------------------------------- #
# LayerNorm
# --------------------------------------------------------------------------- #

class TestLayerNorm:
    def test_output_is_normalized(self):
        ln = LayerNorm(emb_dim=16)
        x = torch.randn(4, 6, 16) * 5 + 3
        out = ln(x)
        mean = out.mean(dim=-1)
        var = out.var(dim=-1, unbiased=False)
        torch.testing.assert_close(mean, torch.zeros_like(mean), atol=1e-5, rtol=0)
        torch.testing.assert_close(var, torch.ones_like(var), atol=1e-3, rtol=0)

    def test_matches_pytorch_layernorm(self):
        ln = LayerNorm(emb_dim=16)
        ref = nn.LayerNorm(16, eps=1e-5)
        x = torch.randn(3, 16)
        torch.testing.assert_close(ln(x), ref(x), atol=1e-5, rtol=1e-5)

    def test_scale_and_shift_are_learnable_parameters(self):
        ln = LayerNorm(emb_dim=8)
        params = dict(ln.named_parameters())
        assert set(params) == {"scale", "shift"}
        assert torch.equal(params["scale"], torch.ones(8))
        assert torch.equal(params["shift"], torch.zeros(8))

    def test_scale_and_shift_are_applied(self):
        ln = LayerNorm(emb_dim=4)
        with torch.no_grad():
            ln.scale.fill_(2.0)
            ln.shift.fill_(1.0)
        x = torch.randn(5, 4)
        base = LayerNorm(emb_dim=4)(x)
        torch.testing.assert_close(ln(x), base * 2.0 + 1.0)


# --------------------------------------------------------------------------- #
# FeedForward
# --------------------------------------------------------------------------- #

class TestFeedForward:
    def test_preserves_shape(self, cfg):
        ff = FeedForward(cfg)
        x = torch.randn(2, 5, cfg["emb_dim"])
        assert ff(x).shape == x.shape

    def test_layer_structure(self, cfg):
        ff = FeedForward(cfg)
        expand, act, contract = ff.layer
        assert isinstance(expand, nn.Linear)
        assert isinstance(act, GELU)
        assert isinstance(contract, nn.Linear)
        assert expand.in_features == cfg["emb_dim"]
        assert expand.out_features == 4 * cfg["emb_dim"]
        assert contract.in_features == 4 * cfg["emb_dim"]
        assert contract.out_features == cfg["emb_dim"]

    def test_parameter_count(self, cfg):
        d = cfg["emb_dim"]
        expected = (d * 4 * d + 4 * d) + (4 * d * d + d)
        assert sum(p.numel() for p in FeedForward(cfg).parameters()) == expected


# --------------------------------------------------------------------------- #
# MultiHeadAttention
# --------------------------------------------------------------------------- #

def make_mha(d_in=16, d_out=16, context_length=8, num_head=4, dropout=0.0, qkv_bias=False):
    return MultiHeadAttention(
        d_in=d_in,
        d_out=d_out,
        context_length=context_length,
        dropout=dropout,
        num_head=num_head,
        qkv_bias=qkv_bias,
    )


class TestMultiHeadAttention:
    def test_output_shape(self):
        mha = make_mha()
        x = torch.randn(2, 6, 16)
        assert mha(x).shape == (2, 6, 16)

    def test_head_dim(self):
        mha = make_mha(d_out=16, num_head=4)
        assert mha.head_dim == 4

    def test_rejects_indivisible_heads(self):
        with pytest.raises(AssertionError, match="divisible"):
            make_mha(d_out=10, num_head=4)

    def test_qkv_bias_flag(self):
        assert make_mha(qkv_bias=False).w_query.bias is None
        assert make_mha(qkv_bias=True).w_query.bias is not None

    def test_mask_buffer_is_upper_triangular(self):
        mha = make_mha(context_length=5)
        expected = torch.triu(torch.ones(5, 5), diagonal=1)
        assert torch.equal(mha.mask, expected)
        assert "mask" in dict(mha.named_buffers())

    def test_accepts_sequences_shorter_than_context(self):
        mha = make_mha(context_length=8)
        assert mha(torch.randn(1, 3, 16)).shape == (1, 3, 16)

    def test_deterministic_in_eval_mode(self):
        mha = make_mha(dropout=0.5).eval()
        x = torch.randn(2, 4, 16)
        torch.testing.assert_close(mha(x), mha(x))

    @pytest.mark.xfail(
        strict=True,
        reason="Known bug: masked_fill is not in-place, so the causal mask is never applied",
    )
    def test_is_causal(self):
        """Changing a future token must not change outputs at earlier positions."""
        mha = make_mha().eval()
        x = torch.randn(1, 6, 16)
        x_changed = x.clone()
        x_changed[:, -1, :] += 10.0
        torch.testing.assert_close(mha(x)[:, :-1], mha(x_changed)[:, :-1])

    @pytest.mark.xfail(
        strict=True,
        raises=RuntimeError,
        reason="Known bug: out_proj is built as Linear(d_in, d_out) instead of Linear(d_out, d_out)",
    )
    def test_supports_d_in_different_from_d_out(self):
        mha = make_mha(d_in=12, d_out=16)
        assert mha(torch.randn(2, 4, 12)).shape == (2, 4, 16)


# --------------------------------------------------------------------------- #
# TransformerBlock
# --------------------------------------------------------------------------- #

class TestTransformerBlock:
    def test_preserves_shape(self, cfg):
        block = TransformerBlock(cfg)
        x = torch.randn(2, 5, cfg["emb_dim"])
        assert block(x).shape == x.shape

    def test_submodules(self, cfg):
        block = TransformerBlock(cfg)
        assert isinstance(block.attention, MultiHeadAttention)
        assert isinstance(block.ff, FeedForward)
        assert isinstance(block.norm1, LayerNorm)
        assert isinstance(block.norm2, LayerNorm)
        assert block.attention.num_head == cfg["n_heads"]

    def test_gradients_flow_to_all_parameters(self, cfg):
        block = TransformerBlock(cfg)
        x = torch.randn(2, 5, cfg["emb_dim"], requires_grad=True)
        block(x).sum().backward()
        assert x.grad is not None
        for name, param in block.named_parameters():
            assert param.grad is not None, f"no gradient for {name}"

    def test_deterministic_in_eval_mode(self, cfg):
        cfg = {**cfg, "drop_rate": 0.3}
        block = TransformerBlock(cfg).eval()
        x = torch.randn(2, 5, cfg["emb_dim"])
        torch.testing.assert_close(block(x), block(x))

    @pytest.mark.xfail(
        strict=True,
        reason="Known bug: the result of drop_shortcut after the feed-forward is discarded",
    )
    def test_full_dropout_reduces_block_to_identity(self, cfg):
        """With drop_rate=1.0 both residual branches are zeroed, so output == input."""
        cfg = {**cfg, "drop_rate": 1.0}
        block = TransformerBlock(cfg).train()
        x = torch.randn(2, 5, cfg["emb_dim"])
        torch.testing.assert_close(block(x), x)
