"""Train the U-Net (or the MLP baseline: configs/mlp.yaml) to find the tumor and name its type.

python train.py --config configs/unet.yaml           full training
python train.py --config configs/unet.yaml --more    second stage: continue with a smaller learning rate and more augmentation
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
from src.segmentation import dice_iou, make_segmentation_loader, predict_probs, total_loss
from src.train_utils import get_device, load_checkpoint, load_config, save_checkpoint, set_seed

QUICK_EPOCHS, QUICK_TRAIN_IMAGES, QUICK_VAL_IMAGES = 2, 320, 160


def run_epoch(model, loader, device, optimizer=None) -> dict:
    """One pass over the data. Trains if an optimizer is given, otherwise only evaluates."""
    training = optimizer is not None
    model.train(training)
    loss_sum, scores, right_types = 0.0, [], []
    with torch.set_grad_enabled(training):
        for batch in loader:
            images, masks, types = (t.to(device, non_blocking=True) for t in batch)
            logits, type_logits = model(images)  # (B, 1, 256, 256) and (B, 3)
            loss = total_loss(logits, type_logits, masks, types)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * len(images)
            pred = (logits.detach() > 0).cpu().numpy()  # logit > 0 is the same as probability > 0.5
            scores += [dice_iou(p, t) for p, t in zip(pred, masks.cpu().numpy())]
            right_types += (type_logits.argmax(dim=1) == types).tolist()
    dice, iou = np.mean(scores, axis=0)
    return {"loss": loss_sum / len(scores), "dice": dice, "iou": iou, "type_accuracy": np.mean(right_types)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/unet.yaml")
    parser.add_argument("--quick", action="store_true", help="2 epochs on 320 images, saved as quick_<name>")
    parser.add_argument("--more", action="store_true", help="second stage: continue from the best checkpoint")
    parser.add_argument("--run-name", help="save under another name and keep the original results")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.run_name:
        cfg["name"] = args.run_name
    if args.quick:  # never overwrites the results of the full run
        cfg["name"] = f"quick_{cfg['name']}"
        cfg["train"]["epochs"] = cfg["more"]["epochs"] = QUICK_EPOCHS

    stage = "more" if args.more else "train"  # section of the config
    set_seed(cfg["seed"])
    device = get_device()
    print(f"Run: {cfg['name']} | device: {device}")
    train_loader = make_segmentation_loader(cfg, "train", QUICK_TRAIN_IMAGES if args.quick else None, stage)
    val_loader = make_segmentation_loader(cfg, "val", QUICK_VAL_IMAGES if args.quick else None)
    print(f"Images: train {len(train_loader.dataset)}, val {len(val_loader.dataset)}")

    model = build_model(cfg).to(device)
    print(f"Trainable parameters: {count_parameters(model):,}")
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg[stage]["lr"])
    # large steps at the beginning, small steps at the end: the learning rate falls to 0 along a cosine curve
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg[stage]["epochs"])
    out_dir = Path("results") / cfg["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = Path("checkpoints") / f"{cfg['name']}.pt"

    # three fixed validation images (one per class) show how the prediction improves
    val_set = val_loader.dataset
    shown = val_set.df.sample(frac=1, random_state=cfg["seed"]).drop_duplicates("label").sort_values("label").index.tolist()
    shown_batch = torch.stack([val_set[i][0] for i in shown])
    progress = {}  # epoch -> predictions for these images; kept in a file so that --more can continue the picture
    progress_file = checkpoint.with_name(f"{cfg['name']}_progress.npz")

    history, best_dice, best_epoch = [], -1.0, 0
    if args.more:
        saved = load_checkpoint(checkpoint, device)
        model.load_state_dict(saved["model"])
        history = pd.read_csv(out_dir / "history.csv").to_dict("records")
        best_dice, best_epoch = saved["val_dice"], saved["epoch"]  # only a better network replaces the checkpoint
        if progress_file.exists():
            progress = {int(e): probs for e, probs in np.load(progress_file).items()}
        print(f"Continue after epoch {len(history)}, best val Dice so far {best_dice:.4f} at epoch {best_epoch}")
    first = len(history) + 1
    for epoch in range(first, first + cfg[stage]["epochs"]):
        start = time.time()
        train_metrics = run_epoch(model, train_loader, device, optimizer)
        scheduler.step()
        val_metrics = run_epoch(model, val_loader, device)
        progress[epoch] = predict_probs(model, [(shown_batch,)], device)[0]  # (3, 256, 256)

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
            f"val loss {row['val_loss']:.4f} Dice {row['val_dice']:.4f} IoU {row['val_iou']:.4f} type accuracy {row['val_type_accuracy']:.4f} | "
            f"{time.time() - start:.1f}s{' *' if improved else ''}",
            flush=True,
        )
        if not args.more and epoch - best_epoch >= cfg["train"]["patience"]:
            print(f"Early stopping: no improvement for {cfg['train']['patience']} epochs")
            break

    plot_history(pd.DataFrame(history), out_dir / "curves.png")
    epochs = [e for e in sorted({1, 2, 4, 8, 16, best_epoch}) if e <= best_epoch and e in progress]
    np.savez_compressed(progress_file, **{str(e): progress[e] for e in epochs})
    images, masks = val_set.images[shown, 0].numpy(), val_set.masks[shown, 0].numpy()
    plot_progress(images, masks, {e: progress[e] for e in epochs}, val_set.df.class_name[shown].tolist(), out_dir / "progress.png")
    print(f"Best val Dice {best_dice:.4f} at epoch {best_epoch}. Checkpoint: {checkpoint}, logs: {out_dir}")


if __name__ == "__main__":
    main()
