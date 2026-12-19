"""Train the U-Net to find the tumor pixel by pixel (or the baseline: configs/no_skip.yaml).

python train.py --config configs/unet.yaml           full training
python train.py --config configs/unet.yaml --quick   short demo run on a part of the data
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.models import build_model, count_parameters
from src.plots import plot_history, plot_progress
from src.segmentation import dice_iou, make_segmentation_loader, predict_probs, segmentation_loss
from src.train_utils import get_device, load_config, save_checkpoint, set_seed

QUICK_EPOCHS, QUICK_TRAIN_IMAGES, QUICK_VAL_IMAGES = 2, 320, 160


def run_segmentation_epoch(model, loader, device, optimizer=None) -> dict:
    """One pass over the data. Trains if an optimizer is given, otherwise only evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, scores = 0.0, []
    with torch.set_grad_enabled(training):
        for images, masks in loader:
            images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
            logits = model(images)  # (B, 1, 256, 256)
            loss = segmentation_loss(logits, masks)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(images)
            pred = (logits.detach() > 0).cpu().numpy()  # logit > 0 is the same as probability > 0.5
            scores += [dice_iou(p, t) for p, t in zip(pred, masks.cpu().numpy())]
    dice, iou = np.mean(scores, axis=0)
    return {"loss": total_loss / len(scores), "dice": dice, "iou": iou}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/unet.yaml")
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
    train_loader = make_segmentation_loader(cfg, "train", QUICK_TRAIN_IMAGES if args.quick else None)
    val_loader = make_segmentation_loader(cfg, "val", QUICK_VAL_IMAGES if args.quick else None)
    print(f"Images: train {len(train_loader.dataset)}, val {len(val_loader.dataset)}")

    model = build_model(cfg).to(device)
    print(f"Trainable parameters: {count_parameters(model):,}")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"])
    out_dir = Path("results") / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = Path("checkpoints") / f"{cfg['name']}.pt"

    # three fixed validation images (one per class) show how the prediction improves
    val_set = val_loader.dataset
    shown = val_set.df.sample(frac=1, random_state=cfg["seed"]).drop_duplicates("label").sort_values("label").index.tolist()
    shown_batch = torch.stack([val_set[i][0] for i in shown])
    progress = {}

    history, best_dice, best_epoch = [], -1.0, 0
    for epoch in range(1, cfg["train"]["epochs"] + 1):
        start = time.time()
        train_metrics = run_segmentation_epoch(model, train_loader, device, optimizer)
        val_metrics = run_segmentation_epoch(model, val_loader, device)
        progress[epoch] = predict_probs(model, [(shown_batch, None)], device)  # (3, 256, 256)

        row = {"epoch": epoch}
        for part, metrics in [("train", train_metrics), ("val", val_metrics)]:
            row.update({f"{part}_{key}": value for key, value in metrics.items()})
        history.append(row)
        pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False, float_format="%.5f", lineterminator="\n")

        improved = row["val_dice"] > best_dice
        if improved:
            best_dice, best_epoch = row["val_dice"], epoch
            save_checkpoint(checkpoint, model, cfg, epoch, val_dice=float(best_dice))
        print(
            f"epoch {epoch:2d} | train loss {row['train_loss']:.4f} Dice {row['train_dice']:.4f} | "
            f"val loss {row['val_loss']:.4f} Dice {row['val_dice']:.4f} IoU {row['val_iou']:.4f} | "
            f"{time.time() - start:.1f}s{' *' if improved else ''}",
            flush=True,
        )
        if epoch - best_epoch >= cfg["train"]["patience"]:
            print(f"Early stopping: no improvement for {cfg['train']['patience']} epochs")
            break

    plot_history(pd.DataFrame(history), out_dir / "curves.png")
    epochs = sorted({e for e in (1, 2, 4, 8, 16) if e < best_epoch} | {best_epoch})
    images, masks = val_set.images[shown, 0].numpy(), val_set.masks[shown, 0].numpy()
    plot_progress(images, masks, {e: progress[e] for e in epochs}, val_set.df.class_name[shown].tolist(), out_dir / "progress.png")
    print(f"Best val Dice {best_dice:.4f} at epoch {best_epoch}. Checkpoint: {checkpoint}, logs: {out_dir}")


if __name__ == "__main__":
    main()
