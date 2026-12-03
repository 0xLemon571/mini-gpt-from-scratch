"""Character-level tokenizer.

Every distinct character in the training text becomes one token. Index 0 is
reserved for an ``<unk>`` token so that text containing characters never seen
during training (e.g. an emoji in a user prompt) can still be encoded instead
of raising an error.

Why character-level for this project (see DECISIONS.md, D-002):
- Tiny Shakespeare is ~1.1M characters with only 65 distinct symbols, so the
  vocabulary is tiny and the embedding/LM-head matrices stay small.
- There is nothing to train, so the tokenizer can be verified exhaustively and
  never hides bugs in the model.
- The trade-off: sequences are ~3-4x longer than with BPE, so a context window
  of 256 tokens covers only ~256 characters of text.
"""

from __future__ import annotations

import json
from pathlib import Path

UNK_TOKEN = "<unk>"


class CharTokenizer:
    """Maps characters <-> integer ids. ``<unk>`` is always id 0."""

    def __init__(self, chars: list[str]):
        if len(set(chars)) != len(chars):
            raise ValueError("vocabulary characters must be unique")
        if any(len(c) != 1 for c in chars):
            raise ValueError("every vocabulary entry must be a single character")
        # id 0 is <unk>; real characters start at 1, in sorted order for determinism.
        self.itos: list[str] = [UNK_TOKEN] + list(chars)
        self.stoi: dict[str, int] = {ch: i for i, ch in enumerate(self.itos) if i > 0}
        self.unk_id = 0

    # ----------------------------------------------------------------- building
    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        """Build the vocabulary from the set of characters in ``text``."""
        if not text:
            raise ValueError("cannot build a vocabulary from empty text")
        return cls(sorted(set(text)))

    # ------------------------------------------------------------ encode/decode
    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        """Text -> token ids. Unknown characters map to ``unk_id``."""
        return [self.stoi.get(ch, self.unk_id) for ch in text]

    def decode(self, ids) -> str:
        """Token ids -> text. ``<unk>`` decodes to U+FFFD (the replacement char)."""
        out = []
        for i in ids:
            i = int(i)
            if not 0 <= i < self.vocab_size:
                raise ValueError(f"token id {i} out of range [0, {self.vocab_size})")
            out.append("�" if i == self.unk_id else self.itos[i])
        return "".join(out)

    # ---------------------------------------------------------------- persisting
    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"type": "char", "chars": self.itos[1:]}, ensure_ascii=False))

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        data = json.loads(Path(path).read_text())
        if data.get("type") != "char":
            raise ValueError(f"unsupported tokenizer type: {data.get('type')}")
        return cls(data["chars"])

    def __repr__(self) -> str:
        return f"CharTokenizer(vocab_size={self.vocab_size})"
