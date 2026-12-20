"""Draw the U-Net scheme used in the report and slides: results/unet/architecture.png

Usage: python scripts/draw_unet.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.plots import GRID, INK, MUTED, plt  # noqa: E402
from src.train_utils import load_config  # noqa: E402

DOWN, UP, SKIP, BOTTOM, TYPE = "#257de0", "#f47230", "#00a383", "#0e3d7e", "#8e2f9e"


def main() -> None:
    cfg = load_config("configs/unet.yaml")
    channels, size = cfg["model"]["channels"], cfg["data"]["image_size"]
    levels = len(channels)
    fig, ax = plt.subplots(figsize=(13, 6.6))
    ax.set(xlim=(0, 27.5), ylim=(-1.2, 11.8))
    ax.axis("off")

    def block(x, y, level, color):
        """Height shows the image size, the label shows size and number of channels."""
        w, h = 1.5, 1.75 - 0.27 * level
        ax.add_patch(plt.Rectangle((x - w / 2, y - h / 2), w, h, color=color, lw=0))
        ax.text(x, y, str(channels[level]), ha="center", va="center", color="white", fontsize=14, weight="bold")
        s = size // 2 ** level
        # the size is written on the outer side, away from the arrows
        if level == 0:
            ax.text(x, y + h / 2 + 0.12, f"{s}×{s}", ha="center", va="bottom", color=MUTED, fontsize=11)
        elif color == BOTTOM:
            ax.text(x, y - h / 2 - 0.12, f"{s}×{s}", ha="center", va="top", color=MUTED, fontsize=11)
        else:
            side = -1 if color == DOWN else 1
            ax.text(x + side * 0.9, y - h / 2, f"{s}×{s}", ha="right" if side < 0 else "left", va="bottom", color=MUTED, fontsize=11)

    def arrow(a, b, color, style="-"):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=color, lw=2.4, ls=style, shrinkA=0, shrinkB=0, mutation_scale=18))

    y = [10.2 - 2.35 * i for i in range(levels)]
    left = [5 + 1.95 * i for i in range(levels)]      # encoder columns, the last one is the bottom
    right = [2 * left[-1] - x for x in left]          # decoder mirrors the encoder
    for i in range(levels - 1):
        block(left[i], y[i], i, DOWN)
        block(right[i], y[i], i, UP)
        arrow((left[i] + 0.85, y[i] + 0.1), (right[i] - 0.85, y[i] + 0.1), SKIP, "--")
        arrow((left[i] + 0.8, y[i] - 0.75 + 0.1 * i), (left[i + 1] - 0.45, y[i + 1] + 0.95 - 0.12 * i), DOWN)
        arrow((right[i + 1] + 0.45, y[i + 1] + 0.95 - 0.12 * i), (right[i] - 0.8, y[i] - 0.75 + 0.1 * i), UP)
    block(left[-1], y[-1], levels - 1, BOTTOM)
    ax.text((left[0] + right[0]) / 2, y[0] + 0.35, "skip connection: copies fine details", ha="center", color=SKIP, fontsize=12.5, weight="bold")

    arrow((2.75, y[0]), (left[0] - 0.85, y[0]), INK)
    ax.text(1.4, y[0], f"MRI slice\n1 channel\n{size}×{size}", ha="center", va="center", fontsize=12.5, color=INK)
    arrow((right[0] + 0.85, y[0]), (right[0] + 2.2, y[0]), INK)
    ax.text(right[0] + 4.3, y[0], f"OUTPUT 1: MASK\ntumor probability\nof every pixel\n{size}×{size}", ha="center", va="center", fontsize=12.5, color=INK)

    ax.text(3.2, 4.6, "ENCODER\nimage gets smaller\nWHAT is in the image?", ha="center", va="center", fontsize=13, color=DOWN, weight="bold", linespacing=1.4)
    ax.text(2 * left[-1] - 3.2, 4.6, "DECODER\nsize is restored\nWHERE exactly is it?", ha="center", va="center", fontsize=13, color=UP, weight="bold", linespacing=1.4)
    # second output: the type head starts at the bottom of the U
    def numbers(x, value, caption):
        """Purple box: not an image any more, only a list of numbers."""
        ax.add_patch(plt.Rectangle((x - 0.75, y[-1] - 0.45), 1.5, 0.9, color=TYPE, lw=0))
        ax.text(x, y[-1], str(value), ha="center", va="center", color="white", fontsize=14, weight="bold")
        ax.text(x, y[-1] - 0.57, caption, ha="center", va="top", color=MUTED, fontsize=11)

    average, scores = left[-1] + 4.4, left[-1] + 7.7
    arrow((left[-1] + 0.85, y[-1]), (average - 0.85, y[-1]), TYPE)
    ax.text((left[-1] + average) / 2, y[-1] + 0.2, "average over\nthe image", ha="center", va="bottom", color=TYPE, fontsize=12, weight="bold")
    numbers(average, channels[-1], "numbers")
    arrow((average + 0.85, y[-1]), (scores - 0.85, y[-1]), TYPE)
    ax.text((average + scores) / 2, y[-1] + 0.2, "Linear", ha="center", va="bottom", color=TYPE, fontsize=12, weight="bold")
    numbers(scores, cfg["model"]["types"], "scores")
    arrow((scores + 0.85, y[-1]), (right[0] + 2.2, y[-1]), INK)
    ax.text(right[0] + 4.3, y[-1], "OUTPUT 2: TYPE\nmeningioma,\nglioma or\npituitary tumor", ha="center", va="center", fontsize=12.5, color=INK)

    ax.text(left[-1], -0.95, "Blue and orange boxes: number of channels, each box = two times (Conv 3×3, BatchNorm, ReLU).", ha="center", fontsize=11.5, color=MUTED)

    out = Path("results/unet/architecture.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, bbox_inches="tight", pad_inches=0.1)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
