"""Plotting helpers (static PNGs for the README and docs).

Attention heatmaps: rows are query positions (the token doing the attending),
columns are key positions (the tokens attended to). Weights are a magnitude in
[0, 1], so they use a single-hue sequential ramp (light = ~0, dark = 1) on a
fixed 0..1 scale shared by every head, so panels are comparable. Masked (future)
cells are left blank instead of drawn as "0", so "forbidden by the causal mask"
is visually distinct from "allowed but given ~no weight".
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only; no display needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Sequential blue ramp, steps 100 -> 700 (validated reference palette).
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
SURFACE = "#ffffff"
TEXT = "#1f1f1f"
TEXT_MUTED = "#5f5f5f"

# masked cells render as the background
ATTN_CMAP = LinearSegmentedColormap.from_list("attn_blue", SEQ_BLUE).with_extremes(bad=SURFACE)


def _token_label(tok: str) -> str:
    return {"\n": "\\n", " ": "␣", "\t": "\\t"}.get(tok, tok)


def plot_attention(attn, tokens: list[str] | None = None, title: str = "", path: str | Path | None = None,
                   head_names: list[str] | None = None):
    """Plot attention weights.

    attn: array-like of shape (T, T) for one head or (H, T, T) for several.
    tokens: optional list of T strings used as tick labels.
    Returns the matplotlib Figure; also saves a PNG if ``path`` is given.
    """
    a = np.asarray(attn.detach().cpu() if hasattr(attn, "detach") else attn, dtype=float)
    if a.ndim == 2:
        a = a[None]
    if a.ndim != 3 or a.shape[1] != a.shape[2]:
        raise ValueError(f"expected (T, T) or (H, T, T) attention, got shape {a.shape}")
    H, T, _ = a.shape
    if tokens is not None and len(tokens) != T:
        raise ValueError(f"got {len(tokens)} tokens for T={T}")

    future = np.triu(np.ones((T, T), dtype=bool), k=1)
    cols = min(H, 4)
    rows = int(np.ceil(H / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols + 0.8, 3.2 * rows + 0.6), squeeze=False,
                             layout="constrained")
    im = None
    for h in range(rows * cols):
        ax = axes[h // cols][h % cols]
        if h >= H:
            ax.axis("off")
            continue
        im = ax.imshow(np.ma.masked_where(future, a[h]), cmap=ATTN_CMAP, vmin=0.0, vmax=1.0,
                       interpolation="nearest")
        ax.set_title(head_names[h] if head_names else (f"head {h}" if H > 1 else ""), color=TEXT, fontsize=10)
        for side in ax.spines.values():
            side.set_visible(False)
        if tokens is not None and T <= 48:
            labels = [_token_label(t) for t in tokens]
            ax.set_xticks(range(T), labels, fontsize=7, color=TEXT_MUTED)
            ax.set_yticks(range(T), labels, fontsize=7, color=TEXT_MUTED)
        else:
            ax.tick_params(colors=TEXT_MUTED, labelsize=7)
        ax.tick_params(length=0)
        if h % cols == 0:
            ax.set_ylabel("query (attends from)", color=TEXT_MUTED, fontsize=8)
        if h // cols == rows - 1:
            ax.set_xlabel("key (attends to)", color=TEXT_MUTED, fontsize=8)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8)
    cbar.set_label("attention weight (blank = masked future)", color=TEXT_MUTED, fontsize=8)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=TEXT_MUTED, labelsize=7, length=0)
    if title:
        fig.suptitle(title, color=TEXT, fontsize=11)
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=SURFACE)
    return fig
