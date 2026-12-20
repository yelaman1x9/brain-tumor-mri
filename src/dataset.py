"""Reading images and the patient-level split."""
import cv2
import numpy as np
import pandas as pd

CLASS_NAMES = ["meningioma", "glioma", "pituitary"]  # index = label in the dataset - 1


def assert_no_patient_overlap(df: pd.DataFrame) -> None:
    """Fail if any patient appears in more than one part of the split."""
    parts = {name: set(group.pid) for name, group in df.groupby("split")}
    assert set(parts) == {"train", "val", "test"}, f"Unexpected split names: {set(parts)}"
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        overlap = parts[a] & parts[b]
        assert not overlap, f"Patients in both {a} and {b}: {sorted(overlap)}"


def read_image(path, image_size: int) -> np.ndarray:
    """Read one image file, see prepare_image."""
    # np.fromfile + imdecode also works for paths with non-ASCII characters on Windows
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    return prepare_image(image, image_size)


def prepare_image(image: np.ndarray, image_size: int) -> np.ndarray:
    """Scale the intensities of an image to [0, 1] and resize it.

    MRI intensities have no fixed scale (the maximum varies from 238 to 12728),
    so every image is scaled by its own values. The upper bound is the 99.5th
    percentile instead of the maximum, so a few very bright pixels do not make
    the rest of the image dark.
    """
    if image.ndim == 3:  # color PNG/JPG passed to predict.py or the demo
        image = cv2.cvtColor(image[..., :3], cv2.COLOR_BGR2GRAY)
    image = image.astype(np.float32)
    low, high = image.min(), np.percentile(image, 99.5)
    image = np.clip((image - low) / max(high - low, 1e-6), 0.0, 1.0)
    return cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_AREA).astype(np.float32)


def load_split(splits_csv, part: str) -> pd.DataFrame:
    df = pd.read_csv(splits_csv, dtype={"pid": str})
    assert_no_patient_overlap(df)
    return df[df.split == part].reset_index(drop=True)
