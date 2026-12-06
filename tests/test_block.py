import pytest
import torch

from src.model.block import MLP, TransformerBlock


def make(**kw):
    args = dict(n_embd=32, n_head=4, block_size=16, dropout=0.0, bias=True)
    args.update(kw)
    return TransformerBlock(**args)


def test_shape_preserved():
    x = torch.randn(3, 10, 32)
    assert make().eval()(x).shape == x.shape


def test_mlp_param_count():
    C = 32
    n = sum(p.numel() for p in MLP(C).parameters())
    assert n == (C * 4 * C + 4 * C) + (4 * C * C + C)


def test_block_param_count():
    C = 32
    n = sum(p.numel() for p in make().parameters())
    attn = C * 3 * C + 3 * C + C * C + C
    mlp = (C * 4 * C + 4 * C) + (4 * C * C + C)
    assert n == attn + mlp + 2 * 2 * C  # two LayerNorms, weight + bias each


def test_matches_manual_pre_norm_formula():
    torch.manual_seed(0)
    b = make().eval()
    x = torch.randn(2, 8, 32)
    h = x + b.attn(b.ln1(x))
    expected = h + b.mlp(b.ln2(h))
    assert torch.allclose(b(x), expected, atol=1e-6)


def test_residual_path_when_sublayers_zeroed():
    b = make().eval()
    for p in list(b.attn.proj.parameters()) + list(b.mlp.proj.parameters()):
        torch.nn.init.zeros_(p)
    x = torch.randn(2, 8, 32)
    assert torch.allclose(b(x), x, atol=1e-6)


def test_causal_no_future_leak():
    torch.manual_seed(1)
    b = make().eval()
    x = torch.randn(1, 12, 32)
    t = 5
    x2 = x.clone()
    x2[:, t + 1:] = torch.randn(1, 12 - t - 1, 32)
    assert torch.allclose(b(x)[:, : t + 1], b(x2)[:, : t + 1], atol=1e-5)


def test_gradients_reach_all_parameters():
    b = make()
    b(torch.randn(2, 6, 32)).sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in b.parameters())


def test_dropout_train_vs_eval():
    torch.manual_seed(0)
    b = make(dropout=0.5)
    x = torch.randn(2, 8, 32)
    b.eval()
    assert torch.equal(b(x), b(x))
    b.train()
    assert not torch.equal(b(x), b(x))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_mps_matches_cpu():
    torch.manual_seed(0)
    b = make().eval()
    x = torch.randn(2, 8, 32)
    out_cpu = b(x)
    out_mps = b.to("mps")(x.to("mps")).cpu()
    assert torch.allclose(out_cpu, out_mps, atol=1e-4)
