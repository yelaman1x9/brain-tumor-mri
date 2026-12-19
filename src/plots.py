"""All figures saved to results/."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from src.dataset import CLASS_NAMES  # noqa: E402

TRAIN_COLOR, VAL_COLOR = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams["font.family"] = ["Times New Roman", "DejaVu Serif"]  # the second one is used if the first is missing


TRUE_COLOR, PRED_COLOR = "#00e0b0", "#ff7a2f"  # bright on a gray image; the predicted line is also dashed


def _show(ax, image, title=None):
    ax.imshow(image, cmap="gray", vmin=0, vmax=1)
    ax.set(xticks=[], yticks=[])
    ax.spines[:].set_visible(False)
    if title:
        ax.set_title(title, fontsize=11, color=INK)


def _heat(ax, image, heat, title=None):
    """Image with a heatmap on top: blue = 0, red = 1."""
    _show(ax, image, title)
    ax.imshow(heat, cmap="jet", alpha=0.45, vmin=0, vmax=1)


def _contours(ax, image, true=None, pred=None, title=None):
    _show(ax, image, title)
    if true is not None:
        ax.contour(true, levels=[0.5], colors=TRUE_COLOR, linewidths=1.8)
    if pred is not None and pred.any():
        ax.contour(pred, levels=[0.5], colors=PRED_COLOR, linewidths=1.8, linestyles="--")


def _contour_legend(fig, pred=True):
    from matplotlib.lines import Line2D

    lines = [Line2D([], [], color=TRUE_COLOR, lw=2.5, label="tumor drawn by doctors (dataset mask)")]
    if pred:
        lines.append(Line2D([], [], color=PRED_COLOR, lw=2.5, ls="--", label="tumor found by the method"))
    fig.legend(handles=lines, loc="lower center", ncols=2, frameon=False, fontsize=11)


def plot_history(history, path) -> None:
    best = history.loc[history.val_dice.idxmax()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, name in zip(axes, ["loss", "dice"], ["Loss (cross-entropy + 1 - Dice)", "Dice"]):
        ax.plot(history.epoch, history[f"train_{metric}"], color=TRAIN_COLOR, lw=2, label="train")
        ax.plot(history.epoch, history[f"val_{metric}"], color=VAL_COLOR, lw=2, label="validation")
        ax.axvline(best.epoch, color=MUTED, lw=1, ls=":", label=f"best epoch ({int(best.epoch)})")
        ax.set_title(name, color=INK)
        ax.set_xlabel("Epoch", color=MUTED)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(bottom=0)
    axes[1].set_ylim(0, 1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=3, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_progress(images, masks, probs_by_epoch: dict, labels, path) -> None:
    """How the prediction for the same validation images changes during training."""
    epochs = list(probs_by_epoch)
    fig, axes = plt.subplots(len(images), len(epochs) + 1, figsize=(2.1 * (len(epochs) + 1), 2.15 * len(images) + 0.7), squeeze=False)
    for r, (image, mask, label) in enumerate(zip(images, masks, labels)):
        _contours(axes[r, 0], image, true=mask, title="True tumor" if r == 0 else None)
        axes[r, 0].set_ylabel(label, fontsize=11, color=INK)
        for c, epoch in enumerate(epochs, start=1):
            last = " (best)" if epoch == epochs[-1] else ""
            _heat(axes[r, c], image, probs_by_epoch[epoch][r], f"Epoch {epoch}{last}" if r == 0 else None)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _zoom_box(area, min_side: int = 80) -> tuple[float, float, float]:
    """Square around all marked pixels: left, top, side."""
    ys, xs = np.nonzero(area)
    h, w = area.shape
    side = min(max(np.ptp(xs) + 25, np.ptp(ys) + 25, min_side), h)
    left = np.clip((xs.min() + xs.max()) / 2 - side / 2, 0, w - side)
    top = np.clip((ys.min() + ys.max()) / 2 - side / 2, 0, h - side)
    return left, top, side


def plot_segmentation(images, masks, probs, labels, dices, title, path) -> None:
    """One column per image: slice | true and predicted outline | the same outlines, enlarged."""
    n = len(images)
    fig, axes = plt.subplots(3, n, figsize=(2.3 * n + 0.4, 7.9), squeeze=False)
    for k in range(n):
        a, b, c = axes[:, k]
        pred = probs[k] > 0.5
        left, top, side = _zoom_box((masks[k] > 0.5) | pred)
        _show(a, images[k], labels[k])
        _contours(b, images[k], masks[k], pred, None)
        b.add_patch(plt.Rectangle((left, top), side, side, fill=False, ec="white", lw=1))
        _contours(c, images[k], masks[k], pred, None)
        c.text(0.04, 0.05, f"Dice {dices[k]:.2f}", transform=c.transAxes, color="white", fontsize=14,
               bbox=dict(facecolor="black", alpha=0.7, lw=0, pad=3))
        c.set_xlim(left, left + side)
        c.set_ylim(top + side, top)
    for ax, text in zip(axes[:, 0], ("MRI slice", "Outlines", "Zoom")):
        ax.set_ylabel(text, fontsize=13, color=INK)
    fig.suptitle(title, fontsize=14, color=INK)
    _contour_legend(fig)
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=0.3, h_pad=0.4)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_dice_by_class(table, path) -> None:
    """Every dot is one image; the line is the mean of the class."""
    import numpy as np

    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, name in enumerate(CLASS_NAMES):
        dice = table.dice[table.class_name == name].to_numpy()
        ax.scatter(i + rng.uniform(-0.22, 0.22, len(dice)), dice, s=16, color=TRAIN_COLOR, alpha=0.45, lw=0)
        ax.hlines(dice.mean(), i - 0.32, i + 0.32, color=INK, lw=2.2)
        ax.text(i + 0.34, dice.mean(), f"mean {dice.mean():.2f}", va="center", fontsize=11, color=INK)
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, fontsize=11)
    ax.set(xlim=(-0.5, 2.75), ylim=(-0.03, 1.03), ylabel="Dice (1 = perfect overlap)")
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_prediction(image, probs, true, path) -> None:
    """One image: slice | probability of every pixel | outline."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.4))
    _show(axes[0], image, "1. MRI slice")
    _heat(axes[1], image, probs, "2. Tumor probability of every pixel (red = sure)")
    _contours(axes[2], image, true, probs > 0.5, f"3. Outline, {(probs > 0.5).mean():.1%} of the image")
    if true is not None:
        _contour_legend(fig)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_comparison(images, masks, probs: dict, labels, path) -> None:
    """The same images seen by several methods. Top row: the slice with the true tumor."""
    n = len(images)
    fig, axes = plt.subplots(len(probs) + 1, n, figsize=(2.3 * n + 0.4, 2.3 * (len(probs) + 1) + 0.9), squeeze=False)
    for k in range(n):
        _contours(axes[0, k], images[k], masks[k], title=labels[k])
        for ax, p in zip(axes[1:, k], probs.values()):
            pred, true = p[k] > 0.5, masks[k] > 0.5
            _show(ax, images[k])
            ax.imshow(np.where(pred, 1.0, np.nan), cmap="autumn", vmin=0, vmax=2, alpha=0.75)  # orange = marked as tumor
            ax.contour(true, levels=[0.5], colors=TRUE_COLOR, linewidths=1.5)
            dice = 2 * (pred & true).sum() / (pred.sum() + true.sum())
            ax.text(0.04, 0.05, f"Dice {dice:.2f}", transform=ax.transAxes, color="white", fontsize=17,
                    bbox=dict(facecolor="black", alpha=0.7, lw=0, pad=3))
    for ax, text in zip(axes[:, 0], ["True tumor", *probs]):
        ax.set_ylabel(text, fontsize=18, color=INK)
    fig.text(0.5, 0.012, "Green line: tumor drawn by doctors. Orange: pixels that the method marks as tumor.", ha="center", fontsize=11)
    fig.tight_layout(rect=(0, 0.035, 1, 1), w_pad=0.3, h_pad=0.4)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_dice_by_size(result, path) -> None:
    """Average Dice for small, medium and large tumors, one bar per tumor type."""
    sizes = list(dict.fromkeys(result["size"]))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, (name, color) in enumerate(zip(CLASS_NAMES, ("#257de0", "#f47230", "#00a383"))):
        part = result[result.class_name == name].set_index("size").loc[sizes]
        x = np.arange(len(sizes)) + (k - 1) * 0.27
        ax.bar(x, part.dice, width=0.25, color=color, label=name)
        for xi, dice, n in zip(x, part.dice, part.images):
            ax.text(xi, dice + 0.015, f"{dice:.2f}", ha="center", fontsize=12, color=INK)
            ax.text(xi, 0.02, f"n={n}", ha="center", fontsize=10, color="white")
    total = result[result.class_name == "all"].set_index("size").loc[sizes]
    ax.set_xticks(range(len(sizes)), [f"{s}\n{r['min_area_%']:.1f} to {r['max_area_%']:.1f}% of the image" for s, r in total.iterrows()], fontsize=11)
    ax.set(ylim=(0, 1.05), ylabel="Average Dice")
    ax.tick_params(axis="x", length=0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(loc="upper center", ncols=3, frameon=False, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=150)
    plt.close(fig)
