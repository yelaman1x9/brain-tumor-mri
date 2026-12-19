"""Save the tumor masks from the .mat files as PNG (0 = background, 255 = tumor).

The masks were drawn by hand by the authors of the dataset. They are the correct
answers for the segmentation model (U-Net).

Usage: python scripts/prepare_masks.py   (after download_data.py and prepare_data.py)
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import h5py
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mat-dir", type=Path, default=Path("data/raw/mat"))
    parser.add_argument("--metadata", type=Path, default=Path("data/processed/metadata.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/masks"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.metadata)

    masks = {}
    for item in df.itertuples():
        with h5py.File(args.mat_dir / f"{item.image_id}.mat", "r") as f:
            mask = f["cjdata"]["tumorMask"][()].T > 0  # transposed like the image in prepare_data.py
        assert mask.shape == (item.height, item.width), f"{item.file}: mask and image sizes differ"
        assert mask.any(), f"{item.file}: empty mask"
        masks[item.file] = mask

    with ThreadPoolExecutor(max_workers=8) as pool:
        saved = pool.map(lambda kv: cv2.imwrite(str(args.out_dir / kv[0]), kv[1].astype(np.uint8) * 255), masks.items())
        assert all(saved), "Could not write some masks"

    df["area"] = [100 * masks[name].mean() for name in df.file]
    print(f"Saved {len(masks)} masks to {args.out_dir}")
    print(f"Tumor area, % of the image:\n{df.groupby('class_name').area.describe()[['min', '50%', 'mean', 'max']].round(2)}")


if __name__ == "__main__":
    main()
