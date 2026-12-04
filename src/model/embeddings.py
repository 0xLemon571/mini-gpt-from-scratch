"""Token and positional embeddings.

Shapes (B = batch, T = sequence length, C = n_embd):
    idx (B, T) int64  --token table-->  (B, T, C)
    positions 0..T-1  --position enc-->  (T, C)   broadcast over the batch
    sum + dropout                         (B, T, C)

Why positions are needed: self-attention computes a weighted sum over a *set*
of vectors. Permuting the input tokens permutes the outputs in the same way, so
without position information "dog bites man" and "man bites dog" look the same
to every layer. Adding a position-dependent vector breaks that symmetry.

Two options are implemented:
- Learned (GPT-2 style, default): a trainable (block_size, C) table. Simple and
  flexible, but it cannot represent positions >= block_size.
- Sinusoidal (Vaswani et al., 2017): fixed sin/cos waves of geometrically
  spaced frequencies. No parameters; any offset between positions is a linear
  function (a rotation) of the encoding, which the paper argued helps attend by
  relative position.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """Lookup table: token id -> C-dimensional vector."""

    def __init__(self, vocab_size: int, n_embd: int):
        super().__init__()
        # nn.Embedding is exactly a (vocab_size, n_embd) weight matrix indexed by
        # row; equivalent to one_hot(idx) @ W but without materialising one-hots.
        self.weight_table = nn.Embedding(vocab_size, n_embd)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:  # (B, T) -> (B, T, C)
        return self.weight_table(idx)


class LearnedPositionalEmbedding(nn.Module):
    """Trainable vector per absolute position 0 .. block_size-1."""

    def __init__(self, block_size: int, n_embd: int):
        super().__init__()
        self.block_size = block_size
        self.table = nn.Embedding(block_size, n_embd)

    def forward(self, T: int) -> torch.Tensor:  # -> (T, C)
        if T > self.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.block_size}")
        pos = torch.arange(T, device=self.table.weight.device)
        return self.table(pos)


class SinusoidalPositionalEncoding(nn.Module):
    """Fixed encoding: PE[p, 2i] = sin(p / 10000^(2i/C)), PE[p, 2i+1] = cos(same)."""

    def __init__(self, block_size: int, n_embd: int):
        super().__init__()
        if n_embd % 2:
            raise ValueError("sinusoidal encoding needs an even n_embd")
        self.block_size = block_size
        pos = torch.arange(block_size, dtype=torch.float32)[:, None]  # (T, 1)
        # 1 / 10000^(2i/C) computed in log space for numerical stability
        inv_freq = torch.exp(torch.arange(0, n_embd, 2, dtype=torch.float32) * (-math.log(10000.0) / n_embd))
        pe = torch.zeros(block_size, n_embd)
        pe[:, 0::2] = torch.sin(pos * inv_freq)
        pe[:, 1::2] = torch.cos(pos * inv_freq)
        # buffer: moves with .to(device) and is saved in state_dict, but is not trained
        self.register_buffer("pe", pe)

    def forward(self, T: int) -> torch.Tensor:  # -> (T, C)
        if T > self.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.block_size}")
        return self.pe[:T]


class GPTEmbedding(nn.Module):
    """token embedding + positional encoding + dropout."""

    def __init__(self, vocab_size: int, block_size: int, n_embd: int, dropout: float = 0.0,
                 positional: str = "learned"):
        super().__init__()
        self.tok = TokenEmbedding(vocab_size, n_embd)
        if positional == "learned":
            self.pos = LearnedPositionalEmbedding(block_size, n_embd)
        elif positional == "sinusoidal":
            self.pos = SinusoidalPositionalEncoding(block_size, n_embd)
        else:
            raise ValueError(f"unknown positional encoding {positional!r}")
        self.drop = nn.Dropout(dropout)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:  # (B, T) -> (B, T, C)
        _, T = idx.shape
        # (B, T, C) + (T, C) broadcasts the same position vectors over the batch
        return self.drop(self.tok(idx) + self.pos(T))
