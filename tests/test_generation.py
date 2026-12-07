import pytest
import torch

from src.generation.generate import generate, sample_next
from src.model.gpt import GPT, GPTConfig


def tiny():
    torch.manual_seed(0)
    return GPT(GPTConfig(vocab_size=12, block_size=8, n_embd=16, n_head=2, n_layer=1, dropout=0.0))


def test_output_length_and_prompt_preserved():
    m = tiny()
    idx = torch.randint(0, 12, (2, 3))
    out = generate(m, idx, 20, generator=torch.Generator().manual_seed(0))
    assert out.shape == (2, 23) and torch.equal(out[:, :3], idx)
    assert out.min() >= 0 and out.max() < 12


def test_longer_than_block_size_does_not_error():
    out = generate(tiny(), torch.zeros(1, 1, dtype=torch.long), 30)  # 31 tokens > block_size 8
    assert out.shape == (1, 31)


def test_same_seed_same_text_different_seed_differs():
    m, idx = tiny(), torch.zeros(1, 1, dtype=torch.long)
    run = lambda s: generate(m, idx, 40, 1.0, None, torch.Generator().manual_seed(s))
    assert torch.equal(run(1), run(1)) and not torch.equal(run(1), run(2))


def test_temperature_zero_is_greedy():
    logits = torch.tensor([[0.1, 2.0, 0.5]])
    assert sample_next(logits, temperature=0).item() == 1


def test_top_k_only_samples_from_k_best():
    logits = torch.tensor([[5.0, 4.0, 0.0, -1.0, -2.0]]).repeat(500, 1)
    s = sample_next(logits, temperature=5.0, top_k=2, generator=torch.Generator().manual_seed(0))
    assert set(s.flatten().tolist()) <= {0, 1}


def test_top_k_1_equals_greedy():
    logits = torch.randn(6, 10)
    assert torch.equal(sample_next(logits, 1.0, top_k=1), logits.argmax(-1, keepdim=True))


def test_low_temperature_concentrates_and_high_flattens():
    logits = torch.tensor([[2.0, 1.0, 0.0]]).repeat(4000, 1)
    g = lambda: torch.Generator().manual_seed(0)
    top_share = lambda t: (sample_next(logits, t, generator=g()) == 0).float().mean().item()
    assert top_share(0.2) > top_share(1.0) > top_share(5.0)


def test_top_k_larger_than_vocab_is_fine():
    assert sample_next(torch.randn(2, 5), 1.0, top_k=100).shape == (2, 1)


@pytest.mark.parametrize("kw", [dict(temperature=-1.0), dict(top_k=0)])
def test_invalid_args(kw):
    with pytest.raises(ValueError):
        sample_next(torch.randn(1, 5), **kw)


def test_model_mode_restored():
    m = tiny().train()
    generate(m, torch.zeros(1, 1, dtype=torch.long), 3)
    assert m.training


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_seeded_cpu_generator_with_model_on_mps():
    m = tiny().to("mps")
    idx = torch.zeros(1, 1, dtype=torch.long, device="mps")
    run = lambda: generate(m, idx, 10, 0.8, 5, torch.Generator().manual_seed(0))
    a, b = run(), run()
    assert a.device.type == "mps" and torch.equal(a, b)
