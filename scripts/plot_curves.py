"""Plot train/val loss curves from one or more history.json files.
Usage: python scripts/plot_curves.py --run default=checkpoints/default/history.json --out experiments/loss_default.png"""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TRAIN, VAL = "#2370cd", "#c4570c"  # blue / orange: distinct for colour-blind readers; styles differ too
TEXT, MUTED, GRID = "#1f1f1f", "#5f5f5f", "#e6e6e6"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, metavar="NAME=history.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    runs = [r.split("=", 1) for r in a.run]
    fig, axes = plt.subplots(1, len(runs), figsize=(5.2 * len(runs), 3.8), squeeze=False, sharey=True, layout="constrained")
    for ax, (name, path) in zip(axes[0], runs):
        h = json.loads(Path(path).read_text())
        steps = [r["step"] for r in h]
        tr, va = [r["train_loss"] for r in h], [r["val_loss"] for r in h]
        ax.plot(steps, tr, color=TRAIN, lw=2, label="train")
        ax.plot(steps, va, color=VAL, lw=2, ls="--", label="validation")
        ax.annotate(f"{tr[-1]:.3f}", (steps[-1], tr[-1]), xytext=(4, -10), textcoords="offset points", color=TEXT, fontsize=8)
        ax.annotate(f"{va[-1]:.3f}", (steps[-1], va[-1]), xytext=(4, 2), textcoords="offset points", color=TEXT, fontsize=8)
        ax.set_title(name, color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("step", color=MUTED)
        ax.set_ylim(1.0, 2.6)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.legend(frameon=False, labelcolor=TEXT, fontsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=MUTED)
    axes[0][0].set_ylabel("cross-entropy loss (nats)", color=MUTED)
    if a.title:
        fig.suptitle(a.title, color=TEXT, fontsize=11)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
