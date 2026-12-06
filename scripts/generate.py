"""Generate text from a checkpoint. Usage: python scripts/generate.py --ckpt checkpoints/default/best.pt --prompt "ROMEO:" """

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.generation.generate import generate  # noqa: E402
from src.tokenizer.tokenizer import CharTokenizer  # noqa: E402
from src.training.trainer import load_checkpoint  # noqa: E402
from src.utils.config import resolve_device  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tokenizer", default=None, help="defaults to tokenizer.json next to the checkpoint")
    ap.add_argument("--prompt", default="ROMEO:")
    ap.add_argument("--max-new-tokens", type=int, default=500)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    device = resolve_device(a.device)
    model, _ = load_checkpoint(a.ckpt, device)
    tok = CharTokenizer.load(a.tokenizer or Path(a.ckpt).parent / "tokenizer.json")
    idx = torch.tensor([tok.encode(a.prompt)], dtype=torch.long, device=device)
    gen = torch.Generator().manual_seed(a.seed)
    out = generate(model, idx, a.max_new_tokens, a.temperature, a.top_k, gen)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
