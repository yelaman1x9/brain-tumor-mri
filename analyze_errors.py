"""Where does the U-Net fail? Test Dice by tumor type and tumor size.

python analyze_errors.py      (after evaluate.py; reads the saved per-image results, no GPU needed)

The test images are sorted by the true tumor area and cut into three equal groups: small, medium, large.
Saves results/unet/test_by_size.csv and results/unet/test_by_size.png.
"""
import pandas as pd

from src.plots import plot_dice_by_size

SIZES = ["small", "medium", "large"]


def main() -> None:
    table = pd.read_csv("results/unet/test_predictions.csv")
    table["size"] = pd.qcut(table["true_area_%"], 3, labels=SIZES)
    table["missed"] = table.dice < 0.1

    rows = []
    for size in SIZES:
        group = table[table["size"] == size]
        for name, part in [("all", group), *group.groupby("class_name")]:
            rows.append({"size": size, "class_name": name, "images": len(part), "patients": part.pid.nunique(),
                         "min_area_%": part["true_area_%"].min(), "max_area_%": part["true_area_%"].max(),
                         "dice": part.dice.mean(), "missed": part.missed.sum()})
    result = pd.DataFrame(rows)
    result.to_csv("results/unet/test_by_size.csv", index=False, float_format="%.4f", lineterminator="\n")
    print(result.round(3).to_string(index=False))
    plot_dice_by_size(result, "results/unet/test_by_size.png")


if __name__ == "__main__":
    main()
