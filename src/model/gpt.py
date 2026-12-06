"""The full GPT: embeddings -> N pre-norm blocks -> final LayerNorm -> LM head.

Forward returns logits (B, T, vocab) and, when targets are given, the mean
cross-entropy over all B*T positions. The LM head shares its weight matrix with
the token embedding (weight tying, as in GPT-2): both map between the same
vocab and embedding spaces, and tying saves vocab*C parameters.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.block import TransformerBlock
from src.model.embeddings import GPTEmbedding


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 256
    n_embd: int = 256
    n_head: int = 4
    n_layer: int = 4
    dropout: float = 0.1
    bias: bool = True
    positional: str = "learned"


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = GPTEmbedding(cfg.vocab_size, cfg.block_size, cfg.n_embd, cfg.dropout, cfg.positional)
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg.n_embd, cfg.n_head, cfg.block_size, cfg.dropout, cfg.bias) for _ in range(cfg.n_layer)]
        )
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.tok.weight_table.weight  # weight tying

        self.apply(self._init_weights)
        # GPT-2 trick: scale residual-branch output projections by 1/sqrt(2*n_layer)
        for b in self.blocks:
            for p in (b.attn.proj.weight, b.mlp.proj.weight):
                nn.init.normal_(p, mean=0.0, std=0.02 / (2 * cfg.n_layer) ** 0.5)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        """Number of unique parameters (tied weights counted once)."""
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        if T > self.cfg.block_size:
            raise ValueError(f"sequence length {T} exceeds block_size {self.cfg.block_size}")
        x = self.embed(idx)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss
