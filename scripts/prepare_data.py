"""Convert the raw .mat files to PNG images + metadata.csv and print a data report.

The files are MATLAB v7.3 (HDF5), so they are read with h5py, not scipy.io.
Images are saved as 16-bit PNG: the original intensities are kept without loss,
intensity normalization happens later, in the Dataset class.

Usage: python scripts/prepare_data.py
"""
import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import h5py
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CLASS_NAMES = {1: "meningioma", 2: "glioma", 3: "pituitary"}


def read_mat(path: Path):
    """Return (image, label, patient id) from one .mat file."""
    with h5py.File(path, "r") as f:
        data = f["cjdata"]
        # MATLAB stores arrays column-major, so h5py returns them transposed.
        image = data["image"][()].T
        label = int(data["label"][()].item())
        # PID is a MATLAB string: an array of character codes.
        pid = "".join(chr(int(c)) for c in data["PID"][()].flatten()).strip()
    return image, label, pid


def convert(job) -> dict:
    """Convert one .mat file to a PNG and return its metadata row."""
    mat_path, image_dir = job
    image, label, pid = read_mat(mat_path)
    if image.min() < 0 or image.max() > np.iinfo(np.uint16).max:
        raise ValueError(f"{mat_path.name}: intensities do not fit into uint16")

    name = f"{mat_path.stem}.png"
    if not cv2.imwrite(str(image_dir / name), image.astype(np.uint16)):
        raise OSError(f"Could not write {name}")
    return {
        "image_id": int(mat_path.stem),
        "file": name,
        "label": label,
        "class_name": CLASS_NAMES[label],
        "pid": pid,
        "height": image.shape[0],
        "width": image.shape[1],
        "dtype": str(image.dtype),
        "min": int(image.min()),
        "max": int(image.max()),
        "md5": hashlib.md5(np.ascontiguousarray(image).tobytes()).hexdigest(),
    }


def print_report(df: pd.DataFrame) -> None:
    print(f"\nImages:          {len(df)}")
    print(f"Unique patients: {df.pid.nunique()}")
    table = df.groupby("class_name").agg(images=("file", "size"), patients=("pid", "nunique"))
    table["images_%"] = (100 * table.images / len(df)).round(1)
    print(f"\nPer class:\n{table}")
    print(f"\nImage sizes:\n{df.groupby(['height', 'width']).size().to_string()}")
    print(f"\nDtypes: {df['dtype'].value_counts().to_dict()}")
    print(f"Min intensity: {df['min'].min()}..{df['min'].max()}")
    print(f"Max intensity: {df['max'].min()}..{df['max'].max()} (median {df['max'].median():.0f})")
    per_patient = df.groupby("pid").size()
    print(f"Images per patient: min {per_patient.min()}, median {per_patient.median():.0f}, max {per_patient.max()}")

    print("\nSanity checks:")
    print(f"  patients with more than one class: {(df.groupby('pid').label.nunique() > 1).sum()}")
    print(f"  empty patient ids:                 {(df.pid == '').sum()}")
    print(f"  exact duplicate images:            {df.md5.duplicated().sum()}")
    cross = (df.groupby("md5").pid.nunique() > 1).sum()
    print(f"  duplicates shared by 2+ patients:  {cross}")


def save_samples(df: pd.DataFrame, image_dir: Path, out_path: Path, per_class: int = 3, seed: int = 42) -> None:
    """Save a grid with a few images of every class, each from a different patient."""
    fig, axes = plt.subplots(len(CLASS_NAMES), per_class, figsize=(3 * per_class, 3.2 * len(CLASS_NAMES)))
    for row, name in zip(axes, CLASS_NAMES.values()):
        one_per_patient = df[df.class_name == name].sample(frac=1, random_state=seed).drop_duplicates("pid")
        for ax, (_, item) in zip(row, one_per_patient.head(per_class).iterrows()):
            image = cv2.imread(str(image_dir / item.file), cv2.IMREAD_UNCHANGED)
            ax.imshow(image, cmap="gray")
            ax.set_title(f"{name}\n{item.file}, {item.height}x{item.width}", fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mat-dir", type=Path, default=Path("data/raw/mat"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--samples", type=Path, default=Path("results/data_samples.png"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    mat_files = sorted(args.mat_dir.glob("*.mat"), key=lambda p: int(p.stem))
    if not mat_files:
        raise SystemExit(f"No .mat files in {args.mat_dir}. Run scripts/download_data.py first.")
    image_dir = args.out_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    print(f"Converting {len(mat_files)} files...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(convert, [(p, image_dir) for p in mat_files], chunksize=32))

    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "metadata.csv", index=False)
    print_report(df)
    save_samples(df, image_dir, args.samples)
    print(f"\nSaved: {args.out_dir / 'metadata.csv'}, {image_dir}, {args.samples}")


if __name__ == "__main__":
    main()
