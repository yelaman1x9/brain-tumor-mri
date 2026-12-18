"""Evaluate a checkpoint: metrics, confusion matrix, error analysis, comparison table.

python evaluate.py --config configs/cnn.yaml --checkpoint checkpoints/cnn.pt

The test part is meant to be used once, with the checkpoint selected on validation.
Use --split val while experimenting.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from src.dataset import CLASS_NAMES, make_loader
from src.metrics import confused_pairs, get_confusion_matrix
from src.models import build_model, count_parameters
from src.plots import plot_confusion_matrix, plot_errors
from src.train_utils import get_device, load_checkpoint, load_config, run_epoch, set_seed


def update_summary(results_dir: Path) -> pd.DataFrame:
    """Rebuild summary.csv and summary.md from the test metrics of all full runs."""
    rows = [json.loads(p.read_text()) for p in results_dir.glob("*/test_metrics.json")]
    rows = [r for r in rows if not r["model"].startswith("quick_")]
    columns = ["model", "parameters", "best_epoch", "val_macro_f1", "accuracy", "macro_f1"]
    columns += [f"f1_{name}" for name in CLASS_NAMES]
    df = pd.DataFrame(rows)[columns].sort_values("macro_f1")
    df.to_csv(results_dir / "summary.csv", index=False, float_format="%.4f", lineterminator="\n")

    header = ["Model", "Parameters", "Best epoch", "Val macro F1", "Test accuracy", "**Test macro F1**"]
    header += [f"F1 {name}" for name in CLASS_NAMES]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in df.itertuples(index=False):
        scores = [f"{v:.4f}" for v in r[3:]]
        scores[2] = f"**{scores[2]}**"
        lines.append("| " + " | ".join([r.model, f"{r.parameters:,}", str(r.best_epoch), *scores]) + " |")
    (results_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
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
    model = build_model(cfg, load_pretrained=False).to(device)
    model.load_state_dict(checkpoint["model"])
    loader = make_loader(cfg, args.split)
    metrics, y_true, probs = run_epoch(model, loader, device)
    y_pred = probs.argmax(axis=1)

    out_dir = Path("results") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "model": name,
        "parameters": count_parameters(model),
        "best_epoch": checkpoint["epoch"],
        "val_macro_f1": checkpoint["val_macro_f1"],
        "images": len(y_true),
        **metrics,
    }
    (out_dir / f"{args.split}_metrics.json").write_text(json.dumps(result, indent=2) + "\n", newline="\n")

    cm = get_confusion_matrix(y_true, y_pred)
    title = f"{name}, {args.split} set (macro F1 {metrics['macro_f1']:.3f})"
    plot_confusion_matrix(cm, title, out_dir / f"{args.split}_confusion_matrix.png")
    pairs = confused_pairs(cm)
    pairs.to_csv(out_dir / f"{args.split}_confused_pairs.csv", index=False, lineterminator="\n")

    predictions = loader.dataset.df[["file", "pid"]].copy()
    predictions["true"] = [CLASS_NAMES[i] for i in y_true]
    predictions["predicted"] = [CLASS_NAMES[i] for i in y_pred]
    predictions["confidence"] = probs.max(axis=1)
    for i, class_name in enumerate(CLASS_NAMES):
        predictions[f"p_{class_name}"] = probs[:, i]
    predictions.to_csv(
        out_dir / f"{args.split}_predictions.csv", index=False, float_format="%.4f", lineterminator="\n"
    )
    errors = predictions[predictions.true != predictions.predicted]
    if len(errors):
        plot_errors(errors, cfg["data"]["image_dir"], f"{name}: {args.split} errors", out_dir / f"{args.split}_errors.png")

    print(f"{name} on {args.split}: {len(y_true)} images, checkpoint from epoch {checkpoint['epoch']}")
    for key, value in metrics.items():
        print(f"  {key:14s} {value:.4f}")
    print(f"Confusion matrix (rows = true, columns = predicted, order {CLASS_NAMES}):\n{cm}")
    print(f"Errors: {len(errors)}. Most confused pairs:\n{pairs.to_string(index=False)}")
    if args.split == "test" and not name.startswith("quick_"):
        print(f"\nComparison table (results/summary.csv):\n{update_summary(Path('results')).to_string(index=False)}")


if __name__ == "__main__":
    main()
