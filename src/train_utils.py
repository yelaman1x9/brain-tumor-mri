"""Seeding, config loading and checkpoints."""
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def load_config(path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Make runs repeatable on the same machine and library versions."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"  # required for deterministic CUDA matmul
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # seeds CPU and all GPUs
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_checkpoint(path: Path, model, cfg: dict, epoch: int, **scores) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch, **scores}, path)


def load_checkpoint(path, device) -> dict:
    return torch.load(path, map_location=device, weights_only=True)
