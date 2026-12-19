"""Seeding, config loading, the epoch loop and checkpoints."""
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from src.metrics import compute_metrics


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


def run_epoch(model, loader, device, optimizer=None):
    """One pass over the data. Trains if an optimizer is given, otherwise only evaluates.

    Returns (metrics including loss, true labels, class probabilities).
    """
    training = optimizer is not None
    model.train(training)  # switches dropout and BatchNorm behaviour
    criterion = nn.CrossEntropyLoss()
    total_loss, all_labels, all_probs = 0.0, [], []

    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)            # (B, 3)
            loss = criterion(logits, labels)  # scalar, mean over the batch
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            all_labels.append(labels.cpu())
            all_probs.append(logits.detach().softmax(dim=1).cpu())

    y_true = torch.cat(all_labels).numpy()
    probs = torch.cat(all_probs).numpy()
    metrics = {"loss": total_loss / len(y_true), **compute_metrics(y_true, probs.argmax(axis=1))}
    return metrics, y_true, probs


def save_checkpoint(path: Path, model, cfg: dict, epoch: int, val_macro_f1: float | None = None, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    scores = extra if val_macro_f1 is None else {"val_macro_f1": val_macro_f1, **extra}
    torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch, **scores}, path)


def load_checkpoint(path, device) -> dict:
    return torch.load(path, map_location=device, weights_only=True)
