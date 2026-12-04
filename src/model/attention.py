"""Scaled dot-product self-attention with a causal mask (single head).

For an input x of shape (B, T, C) and head size d (= d_k = d_v):

    Q = x Wq,  K = x Wk,  V = x Wv               each (B, T, d)
    S = Q K^T / sqrt(d)                          (B, T, T)  S[b, i, j] = how much
                                                            position i attends to j
    S[:, i, j] = -inf  for j > i                 causal mask: no peeking ahead
    A = softmax(S, dim=-1)                       (B, T, T)  each row sums to 1
    out = A V                                    (B, T, d)

Why divide by sqrt(d): if q and k have independent unit-variance entries, their
dot product has variance d. Large scores push softmax into a near one-hot
regime where gradients vanish; dividing by sqrt(d) keeps the variance ~1.

Why -inf before softmax (not 0 after): exp(-inf) = 0, so masked positions get
exactly zero weight *and* the remaining weights still sum to 1.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def causal_mask(T: int, device=None) -> torch.Tensor:
    """(T, T) bool, True where attention is allowed (j <= i)."""
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))


def scaled_dot_product_attention(q, k, v, mask=None, dropout: nn.Module | None = None):
    """Core attention maths, written out by hand.

    q, k, v: (..., T, d). mask: broadcastable to (..., T, T), True = keep.
    Returns (out (..., T, d), weights (..., T, T)).
    """
    d = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)  # (..., T, T)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    if dropout is not None:
        weights = dropout(weights)
    return weights @ v, weights


class SelfAttentionHead(nn.Module):
    """One causal self-attention head: (B, T, C) -> (B, T, head_size)."""

    def __init__(self, n_embd: int, head_size: int, block_size: int, dropout: float = 0.0, bias: bool = False):
        super().__init__()
        self.query = nn.Linear(n_embd, head_size, bias=bias)
        self.key = nn.Linear(n_embd, head_size, bias=bias)
        self.value = nn.Linear(n_embd, head_size, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.block_size = block_size
        # Precomputed once; a buffer so it follows the module to MPS/CUDA.
        self.register_buffer("mask", causal_mask(block_size), persistent=False)
        self.last_attn: torch.Tensor | None = None  # kept for visualisation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        if T > self.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.block_size}")
        q, k, v = self.query(x), self.key(x), self.value(x)  # each (B, T, hs)
        out, attn = scaled_dot_product_attention(q, k, v, self.mask[:T, :T], self.dropout)
        self.last_attn = attn.detach()
        return out  # (B, T, hs)
