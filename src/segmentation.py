"""Everything the segmentation task needs: dataset with masks, loss, Dice and IoU."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms import v2

from src.dataset import load_split, read_image


def read_mask(path, image_size: int) -> np.ndarray:
    """Read a mask PNG and resize it. Returns 0.0 / 1.0 values, shape (H, W)."""
    mask = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Cannot read mask: {path}. Run scripts/prepare_masks.py first.")
    mask = cv2.resize(mask.astype(np.float32) / 255, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return (mask >= 0.5).astype(np.float32)


class SegmentationDataset(Dataset):
    """Pairs (image, mask). Augmentations move the image and its mask together."""

    def __init__(self, df: pd.DataFrame, image_dir, mask_dir, image_size: int, train: bool):
        self.df = df.reset_index(drop=True)
        with ThreadPoolExecutor(max_workers=8) as pool:
            images = list(pool.map(lambda n: read_image(Path(image_dir) / n, image_size), self.df.file))
            masks = list(pool.map(lambda n: read_mask(Path(mask_dir) / n, image_size), self.df.file))
        self.images = torch.from_numpy(np.stack(images)).unsqueeze(1)  # (N, 1, H, W)
        self.masks = torch.from_numpy(np.stack(masks)).unsqueeze(1)    # (N, 1, H, W)
        # training images change a little every time, so the network cannot simply remember them
        self.augment = v2.Compose([
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomRotation(degrees=10, interpolation=v2.InterpolationMode.BILINEAR),
        ]) if train else None

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        image, mask = self.images[index], self.masks[index]
        if self.augment:
            # tv_tensors tell torchvision what is what: the mask stays exactly 0 or 1 after rotation
            image, mask = self.augment(tv_tensors.Image(image), tv_tensors.Mask(mask))
            image, mask = image.as_subclass(torch.Tensor), mask.as_subclass(torch.Tensor)
        return (image - 0.5) / 0.5, mask  # image values [0, 1] -> [-1, 1]


def make_segmentation_loader(cfg: dict, part: str, max_images: int | None = None) -> DataLoader:
    df = load_split(cfg["data"]["splits"], part)
    if max_images is not None and max_images < len(df):
        df = df.sample(n=max_images, random_state=cfg["seed"])
    train = part == "train"
    dataset = SegmentationDataset(df, cfg["data"]["image_dir"], cfg["data"]["mask_dir"], cfg["data"]["image_size"], train)
    generator = torch.Generator().manual_seed(cfg["seed"])
    return DataLoader(dataset, batch_size=cfg["train"]["batch_size"], shuffle=train, generator=generator, pin_memory=True)


def segmentation_loss(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    """Cross-entropy for every pixel + (1 - Dice) for the whole tumor. Both inputs: (B, 1, H, W).

    The tumor is only about 2% of the pixels. With cross-entropy alone, "no tumor
    anywhere" would already look almost perfect; the Dice part makes that answer expensive.
    """
    bce = F.binary_cross_entropy_with_logits(logits, masks)
    probs = logits.sigmoid()
    overlap = (probs * masks).sum(dim=(1, 2, 3))                          # (B,)
    total = probs.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))           # (B,)
    soft_dice = (2 * overlap + 1) / (total + 1)                           # (B,), +1 avoids 0 / 0
    return bce + (1 - soft_dice).mean()


def dice_iou(pred: np.ndarray, true: np.ndarray) -> tuple[float, float]:
    """Overlap of two binary masks: 0 = no overlap, 1 = identical.

    Dice = 2 * |A and B| / (|A| + |B|)      IoU = |A and B| / |A or B|
    """
    pred, true = pred.astype(bool), true.astype(bool)
    overlap, union = (pred & true).sum(), (pred | true).sum()
    if union == 0:
        return 1.0, 1.0
    return float(2 * overlap / (pred.sum() + true.sum())), float(overlap / union)


@torch.no_grad()
def predict_probs(model, loader, device) -> np.ndarray:
    """Tumor probability of every pixel for all images: (N, H, W)."""
    model.eval()
    return np.concatenate([model(images.to(device)).sigmoid()[:, 0].cpu().numpy() for images, _ in loader])
