"""Pre-norm Transformer block: MLP with GELU, LayerNorm and residual connections.

    x = x + Attention(LN1(x))
    x = x + MLP(LN2(x))

Pre-norm (LayerNorm *before* each sub-layer, as in GPT-2) keeps the residual
stream an unnormalised "highway": gradients flow straight through the additions,
which makes deeper stacks train stably without long warmup.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.model.attention import MultiHeadSelfAttention


class MLP(nn.Module):
    """Position-wise feed-forward network: Linear(C, 4C) -> GELU -> Linear(4C, C) -> dropout."""

    def __init__(self, n_embd: int, dropout: float = 0.0, bias: bool = True, expansion: int = 4):
        super().__init__()
        self.fc = nn.Linear(n_embd, expansion * n_embd, bias=bias)
        self.act = nn.GELU()
        self.proj = nn.Linear(expansion * n_embd, n_embd, bias=bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.proj(self.act(self.fc(x))))


class TransformerBlock(nn.Module):
    """One pre-norm decoder block. Input and output shape: (B, T, C)."""

    def __init__(self, n_embd: int, n_head: int, block_size: int, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadSelfAttention(n_embd, n_head, block_size, dropout, bias=bias)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, dropout, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x
