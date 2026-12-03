import pytest
import torch

from src.data.dataset import TextData, TokenWindowDataset, get_batch, split_text

TEXT = "".join(chr(ord("a") + (i * 7) % 26) for i in range(2000))


def test_split_is_contiguous_and_complete():
    train, val = split_text(TEXT, 0.9)
    assert train + val == TEXT
    assert len(train) == 1800


def test_textdata_vocab_from_train_and_unseen_val_char_is_unk():
    text = "aaaa bbbb " * 20 + "Z"  # 'Z' only in the val tail
    d = TextData.from_text(text, 0.9)
    assert "Z" not in d.tokenizer.stoi
    assert d.val_ids[-1].item() == d.tokenizer.unk_id


def test_get_batch_shapes_and_shift():
    ids = torch.arange(100)
    g = torch.Generator().manual_seed(0)
    x, y = get_batch(ids, batch_size=4, block_size=8, generator=g)
    assert x.shape == y.shape == (4, 8)
    assert x.dtype == torch.long
    # targets are inputs shifted by one position
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert torch.equal(y, x + 1)  # because ids is arange


def test_get_batch_never_reads_past_end():
    ids = torch.arange(10)
    g = torch.Generator().manual_seed(1)
    for _ in range(200):
        x, y = get_batch(ids, batch_size=8, block_size=9, generator=g)
        assert y.max().item() <= 9


def test_get_batch_reproducible_with_seed():
    ids = torch.arange(500)
    a = get_batch(ids, 4, 16, torch.Generator().manual_seed(3))
    b = get_batch(ids, 4, 16, torch.Generator().manual_seed(3))
    assert torch.equal(a[0], b[0])


def test_get_batch_rejects_short_stream():
    with pytest.raises(ValueError):
        get_batch(torch.arange(8), 2, 8)


def test_train_and_val_windows_do_not_overlap():
    # Encode position as value so we can see where every token came from.
    n = 1000
    ids = torch.arange(n)
    cut = 900
    train, val = ids[:cut], ids[cut:]
    g = torch.Generator().manual_seed(0)
    for _ in range(50):
        xt, yt = get_batch(train, 16, 32, g)
        xv, yv = get_batch(val, 16, 32, g)
        assert torch.cat([xt, yt]).max() < cut
        assert torch.cat([xv, yv]).min() >= cut


def test_window_dataset_covers_stream_without_overlap():
    ids = torch.arange(101)
    ds = TokenWindowDataset(ids, block_size=10)
    assert len(ds) == 10
    x0, y0 = ds[0]
    x1, _ = ds[1]
    assert x0.tolist() == list(range(10)) and y0.tolist() == list(range(1, 11))
    assert x1[0].item() == 10
    with pytest.raises(IndexError):
        ds[len(ds)]
