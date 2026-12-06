import json

import pytest
import torch

from src.data.dataset import TextData
from src.model.gpt import GPT, GPTConfig
from src.training.trainer import TrainConfig, cosine_lr, load_checkpoint, make_optimizer, train
from src.utils.config import load_config

TEXT = ("to be or not to be that is the question " * 60)


def tiny(data):
    return GPT(GPTConfig(vocab_size=data.tokenizer.vocab_size, block_size=16, n_embd=32, n_head=4, n_layer=2,
                         dropout=0.0))


def test_lr_schedule_shape():
    lr, mn, w, N = 1e-3, 1e-4, 10, 100
    assert cosine_lr(0, N, lr, mn, w) == pytest.approx(lr / w)          # warmup starts low
    assert cosine_lr(w - 1, N, lr, mn, w) == pytest.approx(lr)          # warmup ends at peak
    assert cosine_lr(w, N, lr, mn, w) == pytest.approx(lr)              # decay starts at peak
    assert cosine_lr(N, N, lr, mn, w) == pytest.approx(mn)              # ends at floor
    vals = [cosine_lr(s, N, lr, mn, w) for s in range(w, N + 1)]
    assert all(a >= b - 1e-12 for a, b in zip(vals, vals[1:]))          # monotone decay


def test_weight_decay_only_on_matrices():
    data = TextData.from_text(TEXT)
    opt = make_optimizer(tiny(data), 1e-3, 0.1, (0.9, 0.99))
    decay, no_decay = opt.param_groups
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    assert all(p.dim() >= 2 for p in decay["params"]) and all(p.dim() < 2 for p in no_decay["params"])


def test_smoke_train_reduces_loss_and_writes_files(tmp_path):
    """End to end: tokenizer -> data -> GPT -> train -> checkpoint -> reload gives identical logits."""
    data = TextData.from_text(TEXT)
    model = tiny(data)
    cfg = TrainConfig(batch_size=8, max_steps=60, learning_rate=3e-3, min_lr=3e-4, warmup_steps=5,
                      eval_interval=20, eval_iters=5, out_dir=str(tmp_path))
    res = train(model, data, cfg, "cpu", log=lambda *_: None)
    assert res.history[-1]["val_loss"] < res.history[0]["val_loss"]
    assert [h["step"] for h in res.history] == [0, 20, 40, 60]
    for name in ("best.pt", "last.pt", "history.json"):
        assert (tmp_path / name).exists()
    assert json.loads((tmp_path / "history.json").read_text())[-1]["step"] == 60
    loaded, ckpt = load_checkpoint(tmp_path / "last.pt")
    x = torch.randint(0, data.tokenizer.vocab_size, (2, 16))
    assert torch.allclose(model.eval()(x)[0], loaded.eval()(x)[0], atol=1e-6)
    assert ckpt["step"] == 60


def test_training_is_deterministic(tmp_path):
    def run(sub):
        torch.manual_seed(0)
        data = TextData.from_text(TEXT)
        cfg = TrainConfig(batch_size=4, max_steps=10, eval_interval=10, eval_iters=3, warmup_steps=2,
                          out_dir=str(tmp_path / sub))
        return train(tiny(data), data, cfg, "cpu", log=lambda *_: None).history[-1]["val_loss"]
    assert run("a") == run("b")


def test_config_overrides(tmp_path):
    cfg = load_config("config/default.yaml", {"model.n_layer": 2, "training.max_steps": 5})
    assert cfg["model"]["n_layer"] == 2 and cfg["training"]["max_steps"] == 5
    with pytest.raises(KeyError):
        load_config("config/default.yaml", {"model.nope": 1})
