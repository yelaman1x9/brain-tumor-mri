"""Train one model.

python train.py --config configs/cnn.yaml           full training
python train.py --config configs/cnn.yaml --quick   short demo run on a part of the data
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from src.dataset import make_loader
from src.models import build_model, count_parameters
from src.plots import plot_history
from src.train_utils import get_device, load_config, run_epoch, save_checkpoint, set_seed

QUICK_EPOCHS, QUICK_TRAIN_IMAGES, QUICK_VAL_IMAGES = 2, 320, 160


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--quick", action="store_true", help="2 epochs on 320 images, saved as quick_<name>")
    parser.add_argument("--run-name", help="save under another name and keep the original results")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.run_name:
        cfg["name"] = args.run_name
    if args.quick:  # never overwrites the results of the full run
        cfg["name"] = f"quick_{cfg['name']}"
        cfg["train"]["epochs"] = QUICK_EPOCHS

    set_seed(cfg["seed"])
    device = get_device()
    print(f"Run: {cfg['name']} | device: {device}")

    train_loader = make_loader(cfg, "train", QUICK_TRAIN_IMAGES if args.quick else None)
    val_loader = make_loader(cfg, "val", QUICK_VAL_IMAGES if args.quick else None)
    print(f"Images: train {len(train_loader.dataset)}, val {len(val_loader.dataset)}")

    model = build_model(cfg).to(device)
    print(f"Trainable parameters: {count_parameters(model):,}")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])

    out_dir = Path("results") / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = Path("checkpoints") / f"{cfg['name']}.pt"

    history, best_f1, best_epoch = [], -1.0, 0
    for epoch in range(1, cfg["train"]["epochs"] + 1):
        start = time.time()
        train_metrics, _, _ = run_epoch(model, train_loader, device, optimizer)
        val_metrics, _, _ = run_epoch(model, val_loader, device)

        row = {"epoch": epoch}
        for part, metrics in [("train", train_metrics), ("val", val_metrics)]:
            row.update({f"{part}_{key}": metrics[key] for key in ("loss", "accuracy", "macro_f1")})
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False, float_format="%.5f", lineterminator="\n")

        improved = row["val_macro_f1"] > best_f1
        if improved:
            best_f1, best_epoch = row["val_macro_f1"], epoch
            save_checkpoint(checkpoint, model, cfg, epoch, best_f1)
        print(
            f"epoch {epoch:2d} | train loss {row['train_loss']:.4f} acc {row['train_accuracy']:.4f} "
            f"F1 {row['train_macro_f1']:.4f} | val loss {row['val_loss']:.4f} acc {row['val_accuracy']:.4f} "
            f"F1 {row['val_macro_f1']:.4f} | {time.time() - start:.1f}s{' *' if improved else ''}",
            flush=True,
        )
        if epoch - best_epoch >= cfg["train"]["patience"]:
            print(f"Early stopping: no improvement for {cfg['train']['patience']} epochs")
            break

    plot_history(pd.DataFrame(history), f"Training curves: {cfg['name']}", out_dir / "curves.png")
    print(f"Best val macro F1 {best_f1:.4f} at epoch {best_epoch}. Checkpoint: {checkpoint}, logs: {out_dir}")


if __name__ == "__main__":
    main()
