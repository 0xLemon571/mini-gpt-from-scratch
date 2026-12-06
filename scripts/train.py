"""Train a mini GPT. Usage: python scripts/train.py [--config config/default.yaml] [--set model.n_layer=2 ...]"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml  # noqa: E402

from src.data.dataset import TextData, load_text  # noqa: E402
from src.model.gpt import GPT, GPTConfig  # noqa: E402
from src.training.trainer import TrainConfig, train  # noqa: E402
from src.utils.config import load_config, resolve_device  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override, e.g. training.max_steps=200")
    args = ap.parse_args()

    overrides = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in args.set)}
    cfg = load_config(args.config, overrides)
    device = resolve_device(cfg["training"]["device"])
    data = TextData.from_text(load_text(cfg["data"]["path"]), cfg["data"]["train_fraction"])

    m = cfg["model"]
    model = GPT(GPTConfig(vocab_size=data.tokenizer.vocab_size, block_size=m["block_size"], n_embd=m["n_embd"],
                          n_head=m["n_head"], n_layer=m["n_layer"], dropout=m["dropout"], bias=m["bias"]))
    t = cfg["training"]
    tcfg = TrainConfig(batch_size=t["batch_size"], max_steps=t["max_steps"], learning_rate=t["learning_rate"],
                       min_lr=t["min_lr"], warmup_steps=t["warmup_steps"], weight_decay=t["weight_decay"],
                       betas=tuple(t["betas"]), grad_clip=t["grad_clip"], eval_interval=t["eval_interval"],
                       eval_iters=t["eval_iters"], out_dir=t["out_dir"], seed=cfg["seed"])
    Path(tcfg.out_dir).mkdir(parents=True, exist_ok=True)
    data.tokenizer.save(Path(tcfg.out_dir) / "tokenizer.json")
    print(f"device {device} | params {model.num_params():,} | vocab {data.tokenizer.vocab_size}")
    res = train(model, data, tcfg, device)
    print(f"done in {res.train_time_s:.0f}s | best val loss {res.best_val_loss:.4f}")


if __name__ == "__main__":
    main()
