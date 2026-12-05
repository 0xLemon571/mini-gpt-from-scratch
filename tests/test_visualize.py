import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from src.model.attention import MultiHeadSelfAttention
from src.utils.visualize import plot_attention


def test_single_head_plot_saves_png(tmp_path):
    a = torch.tril(torch.ones(6, 6))
    a = a / a.sum(-1, keepdim=True)
    path = tmp_path / "one.png"
    fig = plot_attention(a, tokens=list("ROMEO:"), title="test", path=path)
    assert path.exists() and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    plt.close(fig)


def test_multi_head_plot_from_real_module(tmp_path):
    torch.manual_seed(0)
    m = MultiHeadSelfAttention(32, 4, 16).eval()
    m(torch.randn(1, 8, 32))
    fig = plot_attention(m.last_attn[0], path=tmp_path / "heads.png")
    # 4 head panels + 1 colorbar axis
    assert len([ax for ax in fig.axes if ax.images]) == 4
    plt.close(fig)


def test_masked_future_cells_are_not_drawn():
    a = np.tril(np.full((4, 4), 0.25))
    fig = plot_attention(a)
    data = fig.axes[0].images[0].get_array()
    assert data.mask[0, 1] and not data.mask[1, 0]
    plt.close(fig)


@pytest.mark.parametrize("bad", [np.zeros((3, 4)), np.zeros(5), np.zeros((2, 3, 4))])
def test_rejects_bad_shapes(bad):
    with pytest.raises(ValueError):
        plot_attention(bad)


def test_rejects_wrong_token_count():
    with pytest.raises(ValueError):
        plot_attention(np.eye(3), tokens=["a", "b"])
