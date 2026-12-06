"""Training loop: AdamW, cosine LR with warmup, gradient clipping, evaluation, checkpoints, loss log."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch

from src.data.dataset import TextData, get_batch
from src.model.gpt import GPT, GPTConfig


def cosine_lr(step: int, max_steps: int, lr: float, min_lr: float, warmup: int) -> float:
    """Linear warmup to ``lr``, then cosine decay to ``min_lr`` at ``max_steps``."""
    if step < warmup:
        return lr * (step + 1) / warmup
    if step >= max_steps:
        return min_lr
    progress = (step - warmup) / max(1, max_steps - warmup)
    return min_lr + 0.5 * (1 + math.cos(math.pi * progress)) * (lr - min_lr)


def make_optimizer(model: torch.nn.Module, lr: float, weight_decay: float, betas) -> torch.optim.AdamW:
    """AdamW with weight decay on matrices only (not biases, LayerNorm or embeddings' 1-D params)."""
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=lr, betas=tuple(betas))


@dataclass
class TrainConfig:
    batch_size: int = 32
    max_steps: int = 3000
    learning_rate: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 100
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.99)
    grad_clip: float = 1.0
    eval_interval: int = 250
    eval_iters: int = 50
    out_dir: str = "checkpoints/default"
    seed: int = 1337


@dataclass
class TrainResult:
    history: list = field(default_factory=list)  # dicts: step, train_loss, val_loss, lr, elapsed_s
    train_time_s: float = 0.0
    n_params: int = 0
    best_val_loss: float = float("inf")


@torch.no_grad()
def estimate_loss(model: GPT, data: TextData, batch_size: int, block_size: int, iters: int,
                  device, generator: torch.Generator) -> dict:
    """Mean loss over ``iters`` random batches for each split, with the model in eval mode."""
    was_training = model.training
    model.eval()
    out = {}
    for split in ("train", "val"):
        ids = data.split(split)
        losses = torch.zeros(iters)
        for i in range(iters):
            x, y = get_batch(ids, batch_size, block_size, generator, device)
            losses[i] = model(x, y)[1].item()
        out[split] = losses.mean().item()
    model.train(was_training)
    return out


def save_checkpoint(path: Path, model: GPT, optimizer, step: int, val_loss: float, model_cfg: GPTConfig) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                "val_loss": val_loss, "model_cfg": model_cfg.__dict__}, path)


def load_checkpoint(path: str | Path, device="cpu") -> tuple[GPT, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = GPT(GPTConfig(**ckpt["model_cfg"])).to(device)
    model.load_state_dict(ckpt["model"])
    return model, ckpt


def train(model: GPT, data: TextData, cfg: TrainConfig, device, log=print) -> TrainResult:
    """Run the loop. Writes ``last.pt``, ``best.pt`` (lowest val loss) and ``history.json`` into ``cfg.out_dir``."""
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)
    eval_gen = torch.Generator().manual_seed(cfg.seed + 1)  # fixed eval batches -> comparable curves
    model.to(device).train()
    opt = make_optimizer(model, cfg.learning_rate, cfg.weight_decay, cfg.betas)
    block = model.cfg.block_size
    res = TrainResult(n_params=model.num_params())
    train_ids = data.split("train")
    t0 = time.time()

    for step in range(cfg.max_steps + 1):
        lr = cosine_lr(step, cfg.max_steps, cfg.learning_rate, cfg.min_lr, cfg.warmup_steps)
        for g in opt.param_groups:
            g["lr"] = lr

        if step % cfg.eval_interval == 0 or step == cfg.max_steps:
            eval_gen.manual_seed(cfg.seed + 1)
            losses = estimate_loss(model, data, cfg.batch_size, block, cfg.eval_iters, device, eval_gen)
            rec = {"step": step, "train_loss": losses["train"], "val_loss": losses["val"], "lr": lr,
                   "elapsed_s": time.time() - t0}
            res.history.append(rec)
            log(f"step {step:5d} | train {rec['train_loss']:.4f} | val {rec['val_loss']:.4f} | "
                f"lr {lr:.2e} | {rec['elapsed_s']:.0f}s")
            if rec["val_loss"] < res.best_val_loss:
                res.best_val_loss = rec["val_loss"]
                save_checkpoint(out / "best.pt", model, opt, step, rec["val_loss"], model.cfg)
            save_checkpoint(out / "last.pt", model, opt, step, rec["val_loss"], model.cfg)
            (out / "history.json").write_text(json.dumps(res.history, indent=1))
        if step == cfg.max_steps:
            break

        x, y = get_batch(train_ids, cfg.batch_size, block, gen, device)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()

    res.train_time_s = time.time() - t0
    return res
