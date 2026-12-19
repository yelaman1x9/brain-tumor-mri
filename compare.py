"""What do skip connections give? The U-Net and the baseline without them on the same images.

python compare.py      (after evaluate.py for both models)

Saves results/summary.csv, results/skip_difference.json and results/skip_connections.png.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models import build_model
from src.plots import plot_comparison
from src.segmentation import make_segmentation_loader, predict_probs
from src.train_utils import get_device, load_checkpoint, set_seed

MODELS = {"no_skip": "Without skip", "unet": "U-Net"}


def compare_dice(repeats: int = 5000) -> dict:
    """Dice with minus without skip connections. Is the difference larger than chance?

    Bootstrap: draw 34 patients with replacement many times and look how much the difference varies.
    Whole patients are drawn, because slices of one patient are not independent.
    """
    without, with_skip = (pd.read_csv(f"results/{name}/test_predictions.csv") for name in MODELS)
    assert (without.file == with_skip.file).all()
    difference = with_skip.dice - without.dice
    patients = [group.to_numpy() for _, group in difference.groupby(with_skip.pid)]
    rng = np.random.default_rng(0)
    draws = [np.concatenate([patients[i] for i in rng.integers(0, len(patients), len(patients))]).mean() for _ in range(repeats)]
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"dice_difference": float(difference.mean()), "interval_95_low": float(low), "interval_95_high": float(high),
            "patients_better_with_skip": int(sum(p.mean() > 0 for p in patients)), "patients": len(patients)}


def main() -> None:
    rows = [json.loads(Path(f"results/{name}/test_metrics.json").read_text()) for name in MODELS]
    columns = ["model", "parameters", "best_epoch", "val_dice", "dice", "dice_median", "iou",
               "dice_meningioma", "dice_glioma", "dice_pituitary", "share_missed_dice_below_0.1"]
    summary = pd.DataFrame(rows)[columns]
    summary.to_csv("results/summary.csv", index=False, float_format="%.4f", lineterminator="\n")
    print(summary.T.to_string(header=False))
    difference = compare_dice()
    Path("results/skip_difference.json").write_text(json.dumps(difference, indent=2) + "\n", newline="\n")
    print("\nU-Net minus the network without skip connections:")
    for key, value in difference.items():
        print(f"  {key:28s} {value:.4f}" if isinstance(value, float) else f"  {key:28s} {value}")

    device, probs = get_device(), {}
    for name, title in MODELS.items():
        checkpoint = load_checkpoint(f"checkpoints/{name}.pt", device)
        cfg = checkpoint["config"]
        set_seed(cfg["seed"])
        model = build_model(cfg).to(device)
        model.load_state_dict(checkpoint["model"])
        loader = make_segmentation_loader(cfg, "test")
        probs[title] = predict_probs(model, loader, device)
    data = loader.dataset

    # the same random images as in evaluate.py: 2 per class, all from different patients
    shown = data.df.sample(frac=1, random_state=42).drop_duplicates("pid").groupby("class_name").head(2).sort_values("class_name")
    i = shown.index.to_numpy()
    labels = [f"{r.file}\n{r.class_name}" for r in shown.itertuples()]
    plot_comparison(data.images[i, 0].numpy(), data.masks[i, 0].numpy(), {k: v[i] for k, v in probs.items()}, labels,
                    "results/skip_connections.png")


if __name__ == "__main__":
    main()
