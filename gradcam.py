"""Grad-CAM for the CNN and ResNet18 on a few test images.

For every image and model one picture with three parts is saved:
the MRI slice | Grad-CAM heatmap on top of it (red = high, blue = low) | the tumor mask from
the original .mat file.
The mask was never shown to the models: they were trained on class labels only.

python gradcam.py                          2 random test images per class
python gradcam.py --images 753.png 91.png  chosen test images

Needs data/raw/mat, data/processed and the checkpoints.
"""
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.dataset import CLASS_NAMES, build_transform, load_split, read_image
from src.models import build_model
from src.plots import MODEL_TITLES, plt
from src.train_utils import get_device, load_checkpoint


def target_layer(model: nn.Module, model_type: str) -> nn.Module:
    """The last convolutional feature maps: they still have a spatial position (H, W)."""
    if model_type == "cnn":
        return model.blocks[-1].relu  # (1, 256, 28, 28), before the last MaxPool
    if model_type == "resnet18":
        return model.net.layer4       # (1, 512, 7, 7)
    raise ValueError(f"Grad-CAM needs convolutional layers, the model is '{model_type}'")


def grad_cam(model: nn.Module, layer: nn.Module, x: torch.Tensor):
    """Return (heatmap (H, W) in [0, 1], class probabilities) for one image x: (1, C, H, W).

    The heatmap explains the predicted class.
    """
    saved = {}

    def keep_features(module, inputs, output):
        output.retain_grad()  # keep the gradient of this inner tensor after backward()
        saved["features"] = output

    hook = layer.register_forward_hook(keep_features)
    logits = model(x)                                   # (1, 3)
    hook.remove()
    model.zero_grad()
    logits[0, logits.argmax()].backward()               # gradient of the predicted class score

    features = saved["features"]                        # (1, K, h, w)
    weights = features.grad.mean(dim=(2, 3), keepdim=True)            # (1, K, 1, 1) importance of each channel
    cam = F.relu((weights * features).sum(dim=1, keepdim=True))       # (1, 1, h, w) only positive evidence
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]  # (H, W)
    cam = cam / cam.max().clamp(min=1e-8)
    return cam.detach().cpu().numpy(), logits.detach().softmax(dim=1)[0].cpu().numpy()


def read_mask(mat_path: Path) -> np.ndarray:
    with h5py.File(mat_path, "r") as f:
        return f["cjdata"]["tumorMask"][()].T  # transposed like the image in prepare_data.py


def save_picture(image, cam, mask, titles, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    extent = (0, 1, 1, 0)  # the same frame for all parts, although the mask has a higher resolution
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=9.5)
        ax.axis("off")
    axes[0].imshow(image, cmap="gray", extent=extent)
    axes[1].imshow(image, cmap="gray", extent=extent)
    axes[1].imshow(cam, cmap="jet", alpha=0.45, vmin=0, vmax=1, extent=extent)
    axes[2].imshow(mask, cmap="gray", vmin=0, vmax=1, extent=extent)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def select_images(test: pd.DataFrame, names, per_class: int, seed: int) -> pd.DataFrame:
    """Chosen images, or random ones: the same number per class, all from different patients."""
    if names:
        unknown = set(names) - set(test.file)
        if unknown:
            raise SystemExit(f"Not in the test set: {sorted(unknown)}")
        return test[test.file.isin(names)]
    one_per_patient = test.sample(frac=1, random_state=seed).drop_duplicates("pid")
    return one_per_patient.groupby("label").head(per_class).sort_values(["label", "file"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", nargs="+", default=["checkpoints/cnn.pt", "checkpoints/resnet18.pt"])
    parser.add_argument("--images", nargs="+", help="file names of test images, e.g. 753.png")
    parser.add_argument("--per-class", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mat-dir", type=Path, default=Path("data/raw/mat"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/gradcam"))
    args = parser.parse_args()
    device = get_device()

    for checkpoint_path in args.checkpoints:
        checkpoint = load_checkpoint(checkpoint_path, device)
        cfg = checkpoint["config"]
        model = build_model(cfg, load_pretrained=False).to(device).eval()
        model.load_state_dict(checkpoint["model"])
        layer = target_layer(model, cfg["model"]["type"])
        transform = build_transform(train=False, channels=cfg["data"]["channels"])
        out_dir = args.out_dir / cfg["name"]
        out_dir.mkdir(parents=True, exist_ok=True)

        for item in select_images(load_split(cfg["data"]["splits"], "test"), args.images, args.per_class, args.seed).itertuples():
            image = read_image(Path(cfg["data"]["image_dir"]) / item.file, cfg["data"]["image_size"])  # (H, W)
            x = transform(torch.from_numpy(image).unsqueeze(0)).unsqueeze(0).to(device)                # (1, C, H, W)
            cam, probs = grad_cam(model, layer, x)
            predicted = CLASS_NAMES[probs.argmax()]
            mask = read_mask(args.mat_dir / f"{Path(item.file).stem}.mat")

            titles = [
                f"{item.file}, true class: {item.class_name}",
                f"{MODEL_TITLES.get(cfg['name'], cfg['name'])} Grad-CAM, predicted: {predicted} ({probs.max():.0%})",
                "Tumor mask (not used in training)",
            ]
            path = out_dir / f"{Path(item.file).stem}_{item.class_name}.png"
            save_picture(image, cam, mask, titles, path)
            result = "correct" if predicted == item.class_name else "WRONG"
            print(f"{cfg['name']:9s} {item.file:9s} true {item.class_name:11s} predicted {predicted:11s} {probs.max():.4f} {result}  {path}")


if __name__ == "__main__":
    main()
