import pytest
import torch
import torch.nn as nn

from src.model.attention import MultiHeadSelfAttention, SelfAttentionHead

B, T, C, H, BS = 2, 10, 32, 4, 16
D = C // H


@pytest.fixture
def mha():
    torch.manual_seed(0)
    return MultiHeadSelfAttention(C, H, BS, dropout=0.0).eval()


def test_output_shape_and_attention_shape(mha):
    out = mha(torch.randn(B, T, C))
    assert out.shape == (B, T, C)
    assert mha.last_attn.shape == (B, H, T, T)
    assert mha.head_dim == D


def test_embedding_must_divide_by_heads():
    with pytest.raises(ValueError, match="divisible"):
        MultiHeadSelfAttention(30, 4, BS)


def test_parameter_count(mha):
    # W_qkv: C x 3C (no bias); W_o: C x C + bias C
    assert sum(p.numel() for p in mha.parameters()) == 3 * C * C + C * C + C


def test_equals_concatenation_of_independent_heads(mha):
    """Fused multi-head == h separate heads, concatenated, then W_o."""
    Wq, Wk, Wv = mha.qkv.weight.split(C, dim=0)  # each (C_out=C, C_in=C)
    heads = []
    for i in range(H):
        h = SelfAttentionHead(C, D, BS).eval()
        rows = slice(i * D, (i + 1) * D)  # head i owns output features i*D .. (i+1)*D
        with torch.no_grad():
            h.query.weight.copy_(Wq[rows])
            h.key.weight.copy_(Wk[rows])
            h.value.weight.copy_(Wv[rows])
        heads.append(h)
    x = torch.randn(B, T, C)
    concat = torch.cat([h(x) for h in heads], dim=-1)  # (B, T, C)
    expected = mha.proj(concat)
    assert torch.allclose(mha(x), expected, atol=1e-5)
    # and the per-head attention maps agree too
    for i, h in enumerate(heads):
        assert torch.allclose(mha.last_attn[:, i], h.last_attn, atol=1e-6)


def test_heads_learn_different_patterns_at_init(mha):
    mha(torch.randn(1, T, C))
    a = mha.last_attn[0]  # (H, T, T)
    assert not torch.allclose(a[0], a[1])


def test_attention_rows_sum_to_one_and_future_is_zero(mha):
    mha(torch.randn(B, T, C))
    a = mha.last_attn
    assert torch.allclose(a.sum(-1), torch.ones(B, H, T), atol=1e-6)
    upper = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
    assert (a[..., upper] == 0).all()


def test_changing_future_tokens_does_not_change_past_outputs(mha):
    x = torch.randn(1, T, C)
    for t in range(T - 1):
        x2 = x.clone()
        x2[:, t + 1 :] = torch.randn_like(x2[:, t + 1 :]) * 10
        y, y2 = mha(x), mha(x2)
        assert torch.allclose(y[:, : t + 1], y2[:, : t + 1], atol=1e-5), f"future leaked into position <= {t}"


def test_matches_pytorch_multihead_reference(mha):
    """Oracle check against nn.MultiheadAttention with the same weights (test only)."""
    ref = nn.MultiheadAttention(C, H, bias=False, batch_first=True).eval()
    with torch.no_grad():
        ref.in_proj_weight.copy_(mha.qkv.weight)
        ref.out_proj.weight.copy_(mha.proj.weight)
    ref.out_proj.bias = nn.Parameter(mha.proj.bias.detach().clone())
    x = torch.randn(B, T, C)
    future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)  # True = blocked
    expected, _ = ref(x, x, x, attn_mask=future, need_weights=False)
    assert torch.allclose(mha(x), expected, atol=1e-5)


def test_dropout_only_active_in_train_mode():
    torch.manual_seed(0)
    m = MultiHeadSelfAttention(C, H, BS, dropout=0.5)
    x = torch.randn(B, T, C)
    m.eval()
    assert torch.equal(m(x), m(x))
    m.train()
    assert not torch.equal(m(x), m(x))


def test_gradients_reach_all_parameters(mha):
    mha.train()
    mha(torch.randn(B, T, C)).sum().backward()
    for name, p in mha.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name
