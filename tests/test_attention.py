import math

import pytest
import torch
import torch.nn.functional as F

from src.model.attention import SelfAttentionHead, causal_mask, scaled_dot_product_attention

B, T, C, HS, BS = 2, 8, 32, 16, 16


@pytest.fixture
def head():
    torch.manual_seed(0)
    return SelfAttentionHead(C, HS, BS, dropout=0.0).eval()


def test_causal_mask_is_lower_triangular():
    m = causal_mask(4)
    assert m.tolist() == [
        [True, False, False, False],
        [True, True, False, False],
        [True, True, True, False],
        [True, True, True, True],
    ]


def test_output_shape(head):
    assert head(torch.randn(B, T, C)).shape == (B, T, HS)


def test_attention_rows_sum_to_one_and_future_is_zero(head):
    head(torch.randn(B, T, C))
    a = head.last_attn
    assert a.shape == (B, T, T)
    assert torch.allclose(a.sum(-1), torch.ones(B, T), atol=1e-6)
    upper = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    assert (a[:, upper] == 0).all()
    # the first position can only attend to itself
    assert torch.allclose(a[:, 0, 0], torch.ones(B))


def test_changing_future_tokens_does_not_change_past_outputs(head):
    """The core causal property: output at position t depends only on x[:t+1]."""
    x = torch.randn(1, T, C)
    for t in range(T - 1):
        x2 = x.clone()
        x2[:, t + 1 :] = torch.randn_like(x2[:, t + 1 :]) * 10  # scramble the future
        y, y2 = head(x), head(x2)
        assert torch.allclose(y[:, : t + 1], y2[:, : t + 1], atol=1e-6), f"leak into position <= {t}"
        assert not torch.allclose(y[:, t + 1 :], y2[:, t + 1 :])


def test_matches_manual_formula_and_pytorch_reference(head):
    x = torch.randn(B, T, C)
    q, k, v = head.query(x), head.key(x), head.value(x)
    scores = q @ k.transpose(-2, -1) / math.sqrt(HS)
    scores = scores.masked_fill(~causal_mask(T), float("-inf"))
    manual = F.softmax(scores, -1) @ v
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)  # oracle only, not used in the model
    out = head(x)
    assert torch.allclose(out, manual, atol=1e-5)
    assert torch.allclose(out, ref, atol=1e-5)


def test_scaling_keeps_score_variance_near_one():
    torch.manual_seed(0)
    d = 256
    q, k = torch.randn(4096, d), torch.randn(4096, d)
    raw = (q * k).sum(-1)
    assert raw.var().item() == pytest.approx(d, rel=0.1)
    assert (raw / math.sqrt(d)).var().item() == pytest.approx(1.0, rel=0.1)


def test_sdpa_without_mask_attends_everywhere():
    q = k = v = torch.randn(1, 4, 8)
    _, w = scaled_dot_product_attention(q, k, v)
    assert (w > 0).all()


def test_rejects_sequence_longer_than_block(head):
    with pytest.raises(ValueError):
        head(torch.randn(1, BS + 1, C))


def test_gradients_flow_to_qkv(head):
    head.train()
    head(torch.randn(B, T, C)).sum().backward()
    for lin in (head.query, head.key, head.value):
        assert lin.weight.grad is not None and lin.weight.grad.abs().sum() > 0


def test_runs_on_mps_if_available(head):
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")
    h = head.to("mps")
    x = torch.randn(B, T, C)
    assert torch.allclose(h(x.to("mps")).cpu(), head.cpu()(x), atol=1e-4)
