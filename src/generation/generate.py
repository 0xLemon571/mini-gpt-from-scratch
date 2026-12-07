"""Autoregressive sampling with temperature and top-k.

Each step: feed the last ``block_size`` tokens, take the logits at the final position,
divide by temperature, optionally keep only the k largest logits (others -> -inf),
softmax, sample one token, append it, repeat.

- temperature < 1 sharpens the distribution (safer, more repetitive); > 1 flattens it;
  0 is treated as greedy argmax.
- top-k removes the long tail of unlikely characters so one unlucky sample cannot derail the text.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def sample_next(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None,
                generator: torch.Generator | None = None) -> torch.Tensor:
    """logits (B, V) -> sampled token ids (B, 1)."""
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be >= 1")
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None:
        k = min(top_k, logits.size(-1))
        kth = torch.topk(logits, k).values[:, -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    if generator is not None and generator.device.type != probs.device.type:
        # torch.multinomial needs probs on the generator's device (e.g. seeded CPU generator, model on MPS).
        return torch.multinomial(probs.to(generator.device), 1, generator=generator).to(logits.device)
    return torch.multinomial(probs, 1, generator=generator)


@torch.no_grad()
def generate(model, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
             top_k: int | None = None, generator: torch.Generator | None = None) -> torch.Tensor:
    """Extend ``idx`` (B, T) by ``max_new_tokens`` tokens; returns (B, T + max_new_tokens)."""
    was_training = model.training
    model.eval()
    block = model.cfg.block_size
    for _ in range(max_new_tokens):
        logits, _ = model(idx[:, -block:])  # crop context to the window the model was built for
        nxt = sample_next(logits[:, -1, :], temperature, top_k, generator)
        idx = torch.cat([idx, nxt.to(idx.device)], dim=1)
    model.train(was_training)
    return idx
