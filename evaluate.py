"""Evaluate a trained network: Dice, IoU, accuracy of the tumor type, pictures of good and bad results.

python evaluate.py --config configs/unet.yaml --checkpoint checkpoints/unet.pt

Use --split val while experimenting: the test part is meant to be used once.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.dataset import CLASS_NAMES
from src.models import build_model, count_parameters
from src.plots import plot_confusion, plot_dice_by_class, plot_segmentation
from src.segmentation import dice_iou, make_segmentation_loader, predict_probs
from src.train_utils import get_device, load_checkpoint, load_config, set_seed


def save_report(name: str, info: dict, data, probs: np.ndarray, type_probs, split: str, seed: int) -> None:
    """Scores and pictures for one network. probs: (N, 256, 256), above 0.5 = tumor. type_probs: (N, 3)."""
    images, masks = data.images[:, 0].numpy(), data.masks[:, 0].numpy()
    preds = probs > 0.5

    table = data.df[["file", "pid", "class_name"]].copy()
    table[["dice", "iou"]] = [dice_iou(p, t) for p, t in zip(preds, masks)]
    table["true_area_%"] = 100 * masks.mean(axis=(1, 2))
    table["predicted_area_%"] = 100 * preds.mean(axis=(1, 2))

    result = {
        "model": name,
        **info,
        "images": len(table),
        "patients": table.pid.nunique(),
        "dice": table.dice.mean(),
        "dice_median": table.dice.median(),
        "iou": table.iou.mean(),
        "dice_mean_over_patients": table.groupby("pid").dice.mean().mean(),
        "share_dice_above_0.7": (table.dice > 0.7).mean(),
        "share_missed_dice_below_0.1": (table.dice < 0.1).mean(),
        **{f"dice_{c}": v for c, v in table.groupby("class_name").dice.mean().items()},
    }
    out_dir = Path("results") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    table["predicted_type"] = [CLASS_NAMES[i] for i in type_probs.argmax(axis=1)]
    right = table.predicted_type == table.class_name
    result["type_accuracy"] = right.mean()
    result.update({f"type_accuracy_{c}": v for c, v in right.groupby(table.class_name).mean().items()})
    # rows: true type, columns: predicted type
    confusion = pd.crosstab(table.class_name, table.predicted_type).reindex(index=CLASS_NAMES, columns=CLASS_NAMES, fill_value=0)
    confusion.to_csv(out_dir / f"{split}_confusion.csv", lineterminator="\n")
    plot_confusion(confusion, out_dir / f"{split}_confusion.png")
    result = {k: float(v) if isinstance(v, np.floating) else v for k, v in result.items()}
    (out_dir / f"{split}_metrics.json").write_text(json.dumps(result, indent=2) + "\n", newline="\n")
    table.to_csv(out_dir / f"{split}_predictions.csv", index=False, float_format="%.4f", lineterminator="\n")
    plot_dice_by_class(table, out_dir / f"{split}_dice.png")

    def picture(rows, file_name, title):
        i = rows.index.to_numpy()
        labels = [f"{r.file}\n{r.class_name}" for r in rows.itertuples()]
        plot_segmentation(images[i], masks[i], probs[i], labels, rows.dice.tolist(), title, out_dir / file_name)

    # random images, not the best ones: 2 per class, all from different patients
    random_rows = table.sample(frac=1, random_state=seed).drop_duplicates("pid").groupby("class_name").head(2)
    picture(random_rows.sort_values("class_name"), f"{split}_examples.png", "Randomly chosen images")
    worst = table.sort_values("dice").drop_duplicates("pid").head(4)
    picture(worst, f"{split}_worst.png", "Worst results (one image per patient)")

    print(f"{name} on {split}")
    for key, value in result.items():
        print(f"  {key:28s} {value:.4f}" if isinstance(value, float) else f"  {key:28s} {value}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/unet.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/unet.pt")
    parser.add_argument("--split", choices=["test", "val"], default="test")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = get_device()
    checkpoint = load_checkpoint(args.checkpoint, device)
    for key in ("model", "data"):
        if cfg[key] != checkpoint["config"][key]:
            raise SystemExit(f"Section '{key}' of {args.config} differs from the config the checkpoint was trained with")
    name = checkpoint["config"]["name"]
    set_seed(cfg["seed"])
    model = build_model(cfg).to(device)
    model.load_state_dict(checkpoint["model"])

    loader = make_segmentation_loader(cfg, args.split)
    probs, type_probs = predict_probs(model, loader, device)  # (N, 256, 256) and (N, 3)
    info = {"parameters": count_parameters(model), "best_epoch": checkpoint["epoch"], "val_dice": checkpoint["val_dice"]}
    save_report(name, info, loader.dataset, probs, type_probs, args.split, cfg["seed"])


if __name__ == "__main__":
    main()
