"""Run one real batch through every model and print the output shape of each layer.

Usage: python scripts/check_shapes.py [--config configs/cnn.yaml]
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import make_loader  # noqa: E402
from src.models import build_model, count_parameters  # noqa: E402
from src.train_utils import get_device, load_config, set_seed  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", nargs="+", default=["configs/mlp.yaml", "configs/cnn.yaml", "configs/resnet18.yaml", "configs/unet.yaml"])
    args = parser.parse_args()

    for path in args.config:
        cfg = load_config(path)
        set_seed(cfg["seed"])
        model = build_model(cfg).to(get_device()).eval()
        images, labels = next(iter(make_loader(cfg, "train", max_images=cfg["train"]["batch_size"])))

        print(f"\n=== {cfg['name']}: {count_parameters(model):,} trainable parameters ===")
        print(f"{'input':34s} {tuple(images.shape)}, values {images.min():.2f}..{images.max():.2f}")
        for name, module in model.named_modules():
            if not list(module.children()):  # only real layers, not containers
                module.register_forward_hook(
                    lambda m, _, out, name=name: print(f"{name + ' ' + type(m).__name__:34s} {tuple(out.shape)}")
                )
        with torch.no_grad():
            logits = model(images.to(get_device()))
        assert len(logits) == len(labels)


if __name__ == "__main__":
    main()
