"""Baseline without a neural network: Otsu threshold.

python otsu.py

Otsu's method looks only at the brightness histogram of one image. It tries every
threshold and keeps the one that separates dark and bright pixels best. Every pixel
brighter than the threshold is marked as tumor. Nothing is learned from the masks.
"""
import argparse

import cv2
import numpy as np

from evaluate import save_report
from src.segmentation import dice_iou, make_segmentation_loader
from src.train_utils import load_config


def otsu_mask(image: np.ndarray) -> np.ndarray:
    """image: (256, 256), values 0..1. Returns 1.0 for bright pixels, 0.0 for dark ones."""
    image = (image * 255).round().astype(np.uint8)
    _, mask = cv2.threshold(image, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask.astype(np.float32)


def predict(data) -> np.ndarray:
    return np.stack([otsu_mask(image) for image in data.images[:, 0].numpy()])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["test", "val"], default="test")
    args = parser.parse_args()

    cfg = load_config("configs/unet.yaml")  # only the data section is used
    val = make_segmentation_loader(cfg, "val").dataset
    val_dice = np.mean([dice_iou(p, t)[0] for p, t in zip(predict(val), val.masks[:, 0].numpy())])
    data = make_segmentation_loader(cfg, args.split).dataset
    info = {"parameters": 0, "best_epoch": None, "val_dice": float(val_dice)}
    save_report("otsu", info, data, predict(data), args.split, cfg["seed"])


if __name__ == "__main__":
    main()
