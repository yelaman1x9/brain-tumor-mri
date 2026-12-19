"""Compare the three methods on the same test images: Otsu threshold, MLP, U-Net.

python compare.py      (after otsu.py and evaluate.py for both networks)

Saves results/summary.csv and results/comparison.png.
"""
import json
from pathlib import Path

import pandas as pd

from otsu import predict as predict_otsu
from src.models import build_model
from src.plots import plot_comparison
from src.segmentation import make_segmentation_loader, predict_probs
from src.train_utils import get_device, load_checkpoint, load_config, set_seed


def main() -> None:
    rows = [json.loads(Path(f"results/{name}/test_metrics.json").read_text()) for name in ("otsu", "mlp", "unet")]
    columns = ["model", "parameters", "val_dice", "dice", "dice_median", "iou",
               "dice_meningioma", "dice_glioma", "dice_pituitary", "share_missed_dice_below_0.1"]
    summary = pd.DataFrame(rows)[columns]
    summary.to_csv("results/summary.csv", index=False, float_format="%.4f", lineterminator="\n")
    print(summary.T.to_string(header=False))

    cfg = load_config("configs/unet.yaml")
    set_seed(cfg["seed"])
    device = get_device()
    loader = make_segmentation_loader(cfg, "test")
    data = loader.dataset
    probs = {"Otsu": predict_otsu(data)}
    for name, title in (("mlp", "MLP"), ("unet", "U-Net")):
        checkpoint = load_checkpoint(f"checkpoints/{name}.pt", device)
        model = build_model(checkpoint["config"]).to(device)
        model.load_state_dict(checkpoint["model"])
        probs[title] = predict_probs(model, loader, device)

    # the same random images as in evaluate.py: 2 per class, all from different patients
    shown = data.df.sample(frac=1, random_state=cfg["seed"]).drop_duplicates("pid").groupby("class_name").head(2).sort_values("class_name")
    i = shown.index.to_numpy()
    labels = [f"{r.file}\n{r.class_name}" for r in shown.itertuples()]
    plot_comparison(data.images[i, 0].numpy(), data.masks[i, 0].numpy(), {k: p[i] for k, p in probs.items()}, labels,
                    "results/comparison.png")


if __name__ == "__main__":
    main()
