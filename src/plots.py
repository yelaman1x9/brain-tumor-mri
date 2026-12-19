"""All figures saved to results/."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from src.dataset import CLASS_NAMES, read_image  # noqa: E402

TRAIN_COLOR, VAL_COLOR = "#257de0", "#f47230"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#257de0", "#0e3d7e"])


def plot_history(history, title: str, path) -> None:
    """Loss and macro F1 per epoch; the dotted line marks the saved checkpoint."""
    best = history.loc[history.val_macro_f1.idxmax()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, name in zip(axes, ["loss", "macro_f1"], ["Cross-entropy loss", "Macro F1"]):
        ax.plot(history.epoch, history[f"train_{metric}"], color=TRAIN_COLOR, lw=2, marker="o", ms=4, label="train")
        ax.plot(history.epoch, history[f"val_{metric}"], color=VAL_COLOR, lw=2, marker="o", ms=4, label="validation")
        ax.axvline(best.epoch, color=MUTED, lw=1, ls=":", label=f"best epoch ({int(best.epoch)})")
        ax.set_title(name, color=INK)
        ax.set_xlabel("Epoch", color=MUTED)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylim(0, 1.02)
    fig.suptitle(title, color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=3, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm, title: str, path) -> None:
    """Counts and row percentages; color = share of the true class."""
    share = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(5.2, 4.8))
    ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, f"{cm[i, j]}\n{share[i, j]:.1%}", ha="center", va="center",
                    color="white" if share[i, j] > 0.45 else INK)
    ax.set_xticks(range(len(cm)), CLASS_NAMES)
    ax.set_yticks(range(len(cm)), CLASS_NAMES)
    ax.set_xlabel("Predicted class", color=MUTED)
    ax.set_ylabel("True class", color=MUTED)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(title, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_errors(errors, image_dir, title: str, path, max_images: int = 9) -> None:
    """Misclassified images, taking the different error types in turn."""
    turn = errors.groupby(["true", "predicted"]).cumcount()
    chosen = errors.assign(turn=turn).sort_values("turn", kind="stable").head(max_images)
    columns = 3
    rows = -(-len(chosen) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3 * columns, 3.5 * rows), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, item in zip(axes.flat, chosen.itertuples()):
        ax.imshow(read_image(f"{image_dir}/{item.file}", 256), cmap="gray")
        ax.set_title(f"{item.file}\ntrue: {item.true}\npredicted: {item.predicted} ({item.confidence:.0%})", fontsize=9)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --- Figures that compare the models (used in results.ipynb and in the report) ---

MODEL_COLORS = {"mlp": "#257de0", "cnn": "#f47230", "resnet18": "#00b894"}
MODEL_TITLES = {"mlp": "MLP", "cnn": "CNN", "resnet18": "ResNet18"}


def plot_val_f1(histories: dict):
    """Validation macro F1 per epoch; a large dot marks the saved checkpoint."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for name, history in histories.items():
        best = history.loc[history.val_macro_f1.idxmax()]
        ax.plot(history.epoch, history.val_macro_f1, color=MODEL_COLORS[name], lw=2, label=MODEL_TITLES[name])
        ax.plot(best.epoch, best.val_macro_f1, "o", ms=9, color=MODEL_COLORS[name], mec="white", mew=1.5)
    ax.set(xlabel="Epoch", ylabel="Validation macro F1", ylim=(0, 1.02))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right", ncols=3)
    fig.tight_layout()
    return fig


def plot_f1_comparison(summary):
    """Test macro F1 and per-class F1 of every model."""
    columns = ["macro_f1"] + [f"f1_{name}" for name in CLASS_NAMES]
    fig, ax = plt.subplots(figsize=(8, 4))
    width = 0.27
    for i, row in enumerate(summary.itertuples()):
        x = [g + (i - 1) * width for g in range(len(columns))]
        bars = ax.bar(x, [getattr(row, c) for c in columns], width * 0.93,
                      color=MODEL_COLORS[row.model], label=MODEL_TITLES[row.model])
        ax.bar_label(bars, fmt="%.2f", fontsize=9, color=INK, padding=2)
    ax.set_xticks(range(len(columns)), ["macro F1"] + CLASS_NAMES)
    ax.set(ylabel="Test F1", ylim=(0, 1.08))
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncols=3, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def plot_confusion_matrices(matrices: dict):
    """Test confusion matrices side by side: counts, color = share of the true class."""
    fig, axes = plt.subplots(1, len(matrices), figsize=(4 * len(matrices), 4), sharey=True)
    for ax, (name, cm) in zip(axes, matrices.items()):
        share = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        for i in range(len(cm)):
            for j in range(len(cm)):
                ax.text(j, i, f"{cm[i, j]}\n{share[i, j]:.0%}", ha="center", va="center", fontsize=12,
                        color="white" if share[i, j] > 0.45 else INK)
        ax.set_xticks(range(len(cm)), CLASS_NAMES)
        ax.set_yticks(range(len(cm)), CLASS_NAMES)
        ax.set_xlabel("Predicted class", color=MUTED)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(MODEL_TITLES[name], color=INK)
    axes[0].set_ylabel("True class", color=MUTED)
    fig.tight_layout()
    return fig


# --- Segmentation (U-Net) ---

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
        lines.append(Line2D([], [], color=PRED_COLOR, lw=2.5, ls="--", label="tumor found by the U-Net"))
    fig.legend(handles=lines, loc="lower center", ncols=2, frameon=False, fontsize=11)


def plot_unet_history(history, path) -> None:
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


def plot_gradcam_vs_unet(images, masks, maps: dict, labels, path) -> None:
    """Columns: the true tumor, then the heatmap of every model. One row per image."""
    fig, axes = plt.subplots(len(maps) + 1, len(images), figsize=(2.1 * len(images), 2.2 * (len(maps) + 1) + 0.4))
    for c in range(len(images)):
        _contours(axes[0, c], images[c], true=masks[c], title=labels[c])
        for r, (name, heat) in enumerate(maps.items(), start=1):
            _heat(axes[r, c], images[c], heat[c])
            axes[r, 0].set_ylabel(name, fontsize=12, color=INK)
    axes[0, 0].set_ylabel("True tumor", fontsize=12, color=INK)
    fig.tight_layout(pad=0.4)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_demo(image, probs, true, class_text, path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.4))
    _show(axes[0], image, "1. MRI slice")
    _heat(axes[1], image, probs, "2. U-Net: where is the tumor? (red = sure)")
    _contours(axes[2], image, true, probs > 0.5, f"3. Answer: {class_text}")
    if true is not None:
        _contour_legend(fig)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=140)
    plt.close(fig)
