"""The same test images seen by two models: Grad-CAM of ResNet18 and the U-Net.

ResNet18 learned only class labels, so Grad-CAM shows roughly where it looked.
The U-Net learned from masks, so its output is a direct answer: where the tumor is.

python compare_gradcam_unet.py

Saves results/unet/gradcam_vs_unet.png (the images of results/gradcam) and
gradcam_vs_unet.json (numbers for the whole test set).
"""
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from gradcam import grad_cam, select_images, target_layer
from src.dataset import build_transform, load_split, read_image
from src.models import build_model
from src.plots import plot_gradcam_vs_unet
from src.segmentation import dice_iou, make_segmentation_loader, predict_probs
from src.train_utils import get_device, load_checkpoint


def load_model(path, device):
    checkpoint = load_checkpoint(path, device)
    model = build_model(checkpoint["config"], load_pretrained=False).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    return model, checkpoint["config"]


def main() -> None:
    device = get_device()
    resnet, resnet_cfg = load_model("checkpoints/resnet18.pt", device)
    unet, unet_cfg = load_model("checkpoints/unet.pt", device)

    loader = make_segmentation_loader(unet_cfg, "test")
    data = loader.dataset
    images, masks = data.images[:, 0].numpy(), data.masks[:, 0].numpy()
    maps = {"ResNet18 Grad-CAM": [], "U-Net": predict_probs(unet, loader, device)}

    layer = target_layer(resnet, resnet_cfg["model"]["type"])
    transform = build_transform(train=False, channels=3)
    for name in data.df.file:
        image = torch.from_numpy(read_image(Path(resnet_cfg["data"]["image_dir"]) / name, resnet_cfg["data"]["image_size"]))
        cam, _ = grad_cam(resnet, layer, transform(image.unsqueeze(0)).unsqueeze(0).to(device))
        maps["ResNet18 Grad-CAM"].append(cv2.resize(cam, images.shape[1:], interpolation=cv2.INTER_LINEAR))
    maps["ResNet18 Grad-CAM"] = np.stack(maps["ResNet18 Grad-CAM"])

    numbers = {}
    for name, heat in maps.items():
        peaks = [mask[np.unravel_index(h.argmax(), h.shape)] > 0 for h, mask in zip(heat, masks)]
        numbers[name] = {
            "hottest point inside the tumor": float(np.mean(peaks)),
            "Dice (map > 0.5)": float(np.mean([dice_iou(h > 0.5, m)[0] for h, m in zip(heat, masks)])),
        }
        print(name, {k: round(v, 4) for k, v in numbers[name].items()})

    out_dir = Path("results/unet")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gradcam_vs_unet.json").write_text(json.dumps(numbers, indent=2) + "\n", newline="\n")

    # the six images of results/gradcam: chosen at random, before the U-Net existed
    files = select_images(load_split(unet_cfg["data"]["splits"], "test"), None, per_class=2, seed=42).file
    i = [data.df.index[data.df.file == f][0] for f in files]
    labels = [f"{r.file}\n{r.class_name}" for r in data.df.loc[i].itertuples()]
    plot_gradcam_vs_unet(images[i], masks[i], {k: v[i] for k, v in maps.items()}, labels, out_dir / "gradcam_vs_unet.png")


if __name__ == "__main__":
    main()
