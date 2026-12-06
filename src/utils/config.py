"""Load the YAML config and resolve the device."""

from __future__ import annotations

from pathlib import Path

import torch
import yaml


def load_config(path: str | Path, overrides: dict | None = None) -> dict:
    """Read a YAML config. ``overrides`` maps 'section.key' -> value (e.g. {'model.n_layer': 2})."""
    cfg = yaml.safe_load(Path(path).read_text())
    for dotted, value in (overrides or {}).items():
        node = cfg
        *parents, leaf = dotted.split(".")
        for part in parents:
            node = node[part]
        if leaf not in node:
            raise KeyError(f"unknown config key {dotted!r}")
        node[leaf] = value
    return cfg


def resolve_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
