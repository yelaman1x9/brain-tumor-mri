"""All figures saved to results/."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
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
