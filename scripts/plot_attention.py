"""Attention heatmaps and simple head statistics from a trained checkpoint.
Usage: python scripts/plot_attention.py --ckpt checkpoints/default/best.pt --out-dir experiments"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import load_text, split_text  # noqa: E402
from src.tokenizer.tokenizer import CharTokenizer  # noqa: E402
from src.training.trainer import load_checkpoint  # noqa: E402
from src.utils.visualize import plot_attention  # noqa: E402

SNIPPET = "ROMEO:\nBut soft, what light"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", default="experiments")
    ap.add_argument("--data", default="data/tinyshakespeare.txt")
    a = ap.parse_args()
    model, _ = load_checkpoint(a.ckpt)
    model.eval()
    tok = CharTokenizer.load(Path(a.ckpt).parent / "tokenizer.json")
    out = Path(a.out_dir)

    with torch.no_grad():
        model(torch.tensor([tok.encode(SNIPPET)]))
    n = len(model.blocks)
    for layer in (0, n - 1):
        plot_attention(model.blocks[layer].attn.last_attn[0], tokens=list(SNIPPET),
                       title=f"trained model, layer {layer + 1} of {n}", path=out / f"attention_layer{layer + 1}.png")

    # Head statistics over 20 evenly spaced validation windows (not just the one snippet).
    _, val = split_text(load_text(a.data), 0.9)
    T = model.cfg.block_size
    starts = range(0, len(val) - T, (len(val) - T) // 20)
    batch = torch.tensor([tok.encode(val[s:s + T]) for s in list(starts)[:20]])
    with torch.no_grad():
        model(batch)
    print("layer head | mean weight on the character k positions back, k = 0 (self), 1, 2, 3")
    for i, block in enumerate(model.blocks):
        att = block.attn.last_attn  # (B, h, T, T)
        for h in range(att.size(1)):
            w = [att[:, h].diagonal(offset=-k, dim1=-2, dim2=-1).mean().item() for k in range(4)]
            print(f"{i + 1:5d} {h:4d} | " + "  ".join(f"{v:.3f}" for v in w))


if __name__ == "__main__":
    main()
