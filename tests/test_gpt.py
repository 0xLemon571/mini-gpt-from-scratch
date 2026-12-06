import math

import pytest
import torch

from src.model.gpt import GPT, GPTConfig


def make(**kw):
    args = dict(vocab_size=20, block_size=16, n_embd=32, n_head=4, n_layer=2, dropout=0.0)
    args.update(kw)
    return GPT(GPTConfig(**args))


def test_logits_shape_and_no_loss_without_targets():
    logits, loss = make().eval()(torch.randint(0, 20, (3, 10)))
    assert logits.shape == (3, 10, 20) and loss is None


def test_initial_loss_is_near_log_vocab():
    torch.manual_seed(0)
    m = make().eval()
    x = torch.randint(0, 20, (8, 16))
    y = torch.randint(0, 20, (8, 16))  # independent targets: tied weights make y=x score lower than chance
    _, loss = m(x, y)
    assert abs(loss.item() - math.log(20)) < 0.3


def test_weight_tying_shares_storage():
    m = make()
    assert m.lm_head.weight is m.embed.tok.weight_table.weight
    assert len([p for p in m.parameters() if p.shape == (20, 32)]) == 1


def test_param_count_matches_formula():
    V, T, C, L = 20, 16, 32, 2
    attn = C * 3 * C + 3 * C + C * C + C
    mlp = (C * 4 * C + 4 * C) + (4 * C * C + C)
    block = attn + mlp + 4 * C
    expected = V * C + T * C + L * block + 2 * C  # tok + pos + blocks + final LN (head tied)
    assert make().num_params() == expected


def test_rejects_too_long_sequence():
    with pytest.raises(ValueError):
        make()(torch.zeros(1, 17, dtype=torch.long))


def test_no_future_leak_end_to_end():
    torch.manual_seed(1)
    m = make().eval()
    x = torch.randint(0, 20, (1, 12))
    x2 = x.clone()
    x2[:, 6:] = torch.randint(0, 20, (1, 6))
    a, _ = m(x)
    b, _ = m(x2)
    assert torch.allclose(a[:, :6], b[:, :6], atol=1e-5)


def test_can_overfit_one_batch():
    torch.manual_seed(0)
    m = make()
    x = torch.randint(0, 20, (4, 16))
    y = torch.roll(x, -1, dims=1)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    first = m(x, y)[1].item()
    for _ in range(150):
        opt.zero_grad()
        loss = m(x, y)[1]
        loss.backward()
        opt.step()
    assert loss.item() < 0.5 * first


def test_sinusoidal_variant_runs():
    logits, _ = make(positional="sinusoidal").eval()(torch.randint(0, 20, (2, 8)))
    assert logits.shape == (2, 8, 20)
