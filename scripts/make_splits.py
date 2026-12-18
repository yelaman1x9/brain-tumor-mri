"""Split the dataset by patient: 70% train, 15% val, 15% test.

Every patient has exactly one tumor class, so patients are split separately
inside each class (stratification) and never shared between the parts.

Patients have from 1 to 38 images, so a 70/15/15 split of patients does not
guarantee 70/15/15 of images. We therefore try many random splits and keep the
one whose image counts per class are closest to the target. Only labels and
patient ids are used here, never images or model results.

Usage: python scripts/make_splits.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.dataset import assert_no_patient_overlap  # noqa: E402

FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}


def random_split(patients: pd.DataFrame, rng: np.random.Generator) -> dict:
    """Map every patient id to a part, class by class."""
    assignment = {}
    for _, group in patients.groupby("label"):
        pids = rng.permutation(group.pid.to_numpy())
        n_val = round(FRACTIONS["val"] * len(pids))
        n_test = round(FRACTIONS["test"] * len(pids))
        for i, pid in enumerate(pids):
            assignment[pid] = "val" if i < n_val else "test" if i < n_val + n_test else "train"
    return assignment


def imbalance(patients: pd.DataFrame, assignment: dict) -> float:
    """Largest deviation from the target image fraction over all classes and parts."""
    counts = patients.assign(split=patients.pid.map(assignment)).pivot_table(
        index="label", columns="split", values="images", aggfunc="sum"
    )
    fractions = counts.div(counts.sum(axis=1), axis=0)
    return max((fractions[part] - target).abs().max() for part, target in FRACTIONS.items())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metadata", type=Path, default=Path("data/processed/metadata.csv"))
    parser.add_argument("--out", type=Path, default=Path("splits.csv"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tries", type=int, default=500)
    args = parser.parse_args()

    df = pd.read_csv(args.metadata, dtype={"pid": str})
    patients = df.groupby(["pid", "label"]).size().reset_index(name="images")
    assert patients.pid.is_unique, "A patient has images of more than one class"

    rng = np.random.default_rng(args.seed)
    candidates = [random_split(patients, rng) for _ in range(args.tries)]
    best = min(candidates, key=lambda a: imbalance(patients, a))

    df["split"] = df.pid.map(best)
    assert_no_patient_overlap(df)
    df[["file", "label", "class_name", "pid", "split"]].to_csv(args.out, index=False, lineterminator="\n")

    order = list(FRACTIONS)
    images = df.pivot_table(index="class_name", columns="split", values="file", aggfunc="count")[order]
    print("Images:\n", images, "\n")
    print("Images, % of class:\n", (100 * images.div(images.sum(axis=1), axis=0)).round(1), "\n")
    print("Patients:\n", df.pivot_table(index="class_name", columns="split", values="pid", aggfunc="nunique")[order], "\n")
    print("Total images:  ", df.split.value_counts()[order].to_dict())
    print("Total patients:", df.groupby("split").pid.nunique()[order].to_dict())
    print(f"No patient overlap: ok. Saved {args.out}")


if __name__ == "__main__":
    main()
