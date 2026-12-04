import math

import pytest
import torch

from src.model.embeddings import (
    GPTEmbedding,
    LearnedPositionalEmbedding,
    SinusoidalPositionalEncoding,
    TokenEmbedding,
)

V, T, C, BS = 66, 16, 32, 64


def test_token_embedding_shape_and_lookup():
    emb = TokenEmbedding(V, C)
    idx = torch.randint(V, (4, T))
    out = emb(idx)
    assert out.shape == (4, T, C)
    # the same id always maps to the same row of the table
    assert torch.equal(out[0, 0], emb.weight_table.weight[idx[0, 0]])


def test_learned_positional_shape_and_limit():
    pos = LearnedPositionalEmbedding(BS, C)
    assert pos(T).shape == (T, C)
    with pytest.raises(ValueError):
        pos(BS + 1)


def test_sinusoidal_matches_formula_and_is_not_trained():
    pe = SinusoidalPositionalEncoding(BS, C)
    out = pe(T)
    assert out.shape == (T, C)
    p, i = 5, 3
    angle = p / (10000 ** (2 * i / C))
    assert out[p, 2 * i].item() == pytest.approx(math.sin(angle), abs=1e-6)
    assert out[p, 2 * i + 1].item() == pytest.approx(math.cos(angle), abs=1e-6)
    assert sum(p.numel() for p in pe.parameters()) == 0
    assert "pe" in pe.state_dict()


def test_sinusoidal_positions_are_distinct():
    out = SinusoidalPositionalEncoding(BS, C)(BS)
    assert torch.unique(out, dim=0).shape[0] == BS


@pytest.mark.parametrize("positional", ["learned", "sinusoidal"])
def test_gpt_embedding_shape_and_position_dependence(positional):
    torch.manual_seed(0)
    emb = GPTEmbedding(V, BS, C, dropout=0.0, positional=positional).eval()
    idx = torch.full((2, T), 7)  # same token everywhere
    out = emb(idx)
    assert out.shape == (2, T, C)
    # identical tokens at different positions must get different vectors
    assert not torch.allclose(out[0, 0], out[0, 1])
    # but the same position in different batch rows is identical
    assert torch.equal(out[0], out[1])


def test_gpt_embedding_rejects_unknown_positional():
    with pytest.raises(ValueError):
        GPTEmbedding(V, BS, C, positional="rotary")


def test_gradients_reach_embedding_tables():
    emb = GPTEmbedding(V, BS, C)
    emb(torch.randint(V, (2, T))).sum().backward()
    assert emb.tok.weight_table.weight.grad is not None
    assert emb.pos.table.weight.grad is not None
