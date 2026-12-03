"""Data pipeline: raw text -> token ids -> train/val split -> (input, target) batches.

Language modelling turns one long token stream into supervised examples by
shifting: for a window ``ids[i : i + T + 1]`` the input is the first ``T``
tokens and the target is the last ``T`` tokens. Position ``t`` of the target is
the "next token" for the prefix ``x[: t + 1]``, so one window gives ``T``
training examples at once.

Train/validation split: the stream is cut once at ``train_fraction``
(contiguous, not shuffled). Windows are only ever drawn from inside one split,
so no validation token appears in any training window. A random per-character
shuffle would leak, because neighbouring characters are highly correlated.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.tokenizer.tokenizer import CharTokenizer


def load_text(path: str | Path) -> str:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_data.py")
    text = path.read_text(encoding="utf-8")
    # Light preprocessing only: normalise Windows line endings. We keep case and
    # punctuation because they are part of what a character model should learn.
    return text.replace("\r\n", "\n")


def split_text(text: str, train_fraction: float = 0.9) -> tuple[str, str]:
    """Contiguous split of raw text into (train, val)."""
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be in (0, 1)")
    n = int(len(text) * train_fraction)
    return text[:n], text[n:]


@dataclass
class TextData:
    """Encoded train/val streams plus the tokenizer that produced them."""

    tokenizer: CharTokenizer
    train_ids: torch.Tensor  # (N_train,) int64
    val_ids: torch.Tensor  # (N_val,) int64

    @classmethod
    def from_text(cls, text: str, train_fraction: float = 0.9) -> "TextData":
        train_text, val_text = split_text(text, train_fraction)
        # Vocabulary comes from the training split only; anything new in val -> <unk>.
        tok = CharTokenizer.from_text(train_text)
        return cls(
            tokenizer=tok,
            train_ids=torch.tensor(tok.encode(train_text), dtype=torch.long),
            val_ids=torch.tensor(tok.encode(val_text), dtype=torch.long),
        )

    def split(self, name: str) -> torch.Tensor:
        if name == "train":
            return self.train_ids
        if name == "val":
            return self.val_ids
        raise ValueError(f"unknown split {name!r}; expected 'train' or 'val'")


def get_batch(
    ids: torch.Tensor,
    batch_size: int,
    block_size: int,
    generator: torch.Generator | None = None,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample ``batch_size`` random windows from one token stream.

    Returns ``x, y`` each of shape ``(batch_size, block_size)`` where
    ``y[:, t] == ids[start + t + 1]``, i.e. ``y`` is ``x`` shifted left by one.
    """
    if len(ids) <= block_size:
        raise ValueError(f"stream of length {len(ids)} too short for block_size={block_size}")
    # Highest valid start leaves room for block_size + 1 tokens (input + 1 target).
    starts = torch.randint(len(ids) - block_size, (batch_size,), generator=generator)
    offsets = torch.arange(block_size + 1)
    windows = ids[starts[:, None] + offsets[None, :]]  # (B, T+1)
    x, y = windows[:, :-1], windows[:, 1:]
    return x.to(device), y.to(device)


class TokenWindowDataset(Dataset):
    """Deterministic, non-random view: window ``i`` starts at ``i * stride``.

    Used for evaluation over a whole split (every token scored) and for
    ``DataLoader`` based iteration. ``stride == block_size`` gives
    non-overlapping windows.
    """

    def __init__(self, ids: torch.Tensor, block_size: int, stride: int | None = None):
        if len(ids) <= block_size:
            raise ValueError("stream too short for one window")
        self.ids = ids
        self.block_size = block_size
        self.stride = stride or block_size
        self._n = (len(ids) - block_size - 1) // self.stride + 1

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= i < self._n:
            raise IndexError(i)
        s = i * self.stride
        w = self.ids[s : s + self.block_size + 1]
        return w[:-1], w[1:]
