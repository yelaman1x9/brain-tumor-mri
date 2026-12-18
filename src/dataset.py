"""Dataset, preprocessing and augmentations."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

CLASS_NAMES = ["meningioma", "glioma", "pituitary"]  # index = label in the dataset - 1

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def assert_no_patient_overlap(df: pd.DataFrame) -> None:
    """Fail if any patient appears in more than one part of the split."""
    parts = {name: set(group.pid) for name, group in df.groupby("split")}
    assert set(parts) == {"train", "val", "test"}, f"Unexpected split names: {set(parts)}"
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = parts[a] & parts[b]
        assert not overlap, f"Patients in both {a} and {b}: {sorted(overlap)}"


def read_image(path, image_size: int) -> np.ndarray:
    """Read one image, scale its intensities to [0, 1] and resize it.

    MRI intensities have no fixed scale (the maximum varies from 238 to 12728),
    so every image is scaled by its own values. The upper bound is the 99.5th
    percentile instead of the maximum, so a few very bright pixels do not make
    the rest of the image dark.
    """
    # np.fromfile + imdecode also works for paths with non-ASCII characters on Windows
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    if image.ndim == 3:  # color PNG/JPG passed to predict.py
        image = cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2GRAY)
    image = image.astype(np.float32)
    low, high = image.min(), np.percentile(image, 99.5)
    image = np.clip((image - low) / max(high - low, 1e-6), 0.0, 1.0)
    return cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA).astype(np.float32)


def build_transform(train: bool, channels: int):
    """Transforms for a (1, H, W) tensor with values in [0, 1]."""
    steps = []
    if train:  # the same augmentations for all three models
        steps += [
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomRotation(degrees=10, interpolation=v2.InterpolationMode.BILINEAR, fill=0.0),
        ]
    if channels == 3:  # pretrained ResNet: copy gray to 3 channels, ImageNet statistics
        steps += [v2.Lambda(lambda x: x.repeat(3, 1, 1)), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    else:
        steps += [v2.Normalize([0.5], [0.5])]  # [0, 1] -> [-1, 1]
    return v2.Compose(steps)


class BrainTumorDataset(Dataset):
    """Keeps resized images in memory; augmentations are applied on the fly."""

    def __init__(self, df: pd.DataFrame, image_dir, image_size: int, channels: int, train: bool):
        self.df = df.reset_index(drop=True)
        self.labels = torch.tensor(self.df.label.to_numpy() - 1, dtype=torch.long)
        self.transform = build_transform(train, channels)
        paths = [Path(image_dir) / name for name in self.df.file]
        with ThreadPoolExecutor(max_workers=8) as pool:
            images = list(pool.map(lambda p: read_image(p, image_size), paths))
        self.images = torch.from_numpy(np.stack(images)).unsqueeze(1)  # (N, 1, H, W)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        return self.transform(self.images[index]), self.labels[index]


def load_split(splits_csv, part: str) -> pd.DataFrame:
    df = pd.read_csv(splits_csv, dtype={"pid": str})
    assert_no_patient_overlap(df)
    return df[df.split == part].reset_index(drop=True)


def make_loader(cfg: dict, part: str, max_images: int | None = None) -> DataLoader:
    """Build the DataLoader of one part ("train", "val" or "test")."""
    df = load_split(cfg["data"]["splits"], part)
    if max_images is not None and max_images < len(df):
        df = df.sample(n=max_images, random_state=cfg["seed"])
    train = part == "train"
    dataset = BrainTumorDataset(
        df, cfg["data"]["image_dir"], cfg["data"]["image_size"], cfg["data"]["channels"], train=train
    )
    # num_workers=0: images are already in memory, and a single process keeps runs reproducible
    generator = torch.Generator().manual_seed(cfg["seed"])
    return DataLoader(
        dataset, batch_size=cfg["train"]["batch_size"], shuffle=train, generator=generator, pin_memory=True
    )
