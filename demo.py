"""Full demo for one image: ResNet18 names the tumor type, the U-Net shows where it is.

python demo.py --image data/processed/images/243.png

Prints the answer and saves one picture to results/demo/. If the image belongs to
the dataset, the mask drawn by the authors is added for comparison.
"""
import argparse
from pathlib import Path

import torch

from compare_gradcam_unet import load_model
from src.dataset import CLASS_NAMES, build_transform, read_image
from src.plots import plot_demo
from src.segmentation import dice_iou, read_mask
from src.train_utils import get_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--classifier", default="checkpoints/resnet18.pt")
    parser.add_argument("--unet", default="checkpoints/unet.pt")
    parser.add_argument("--out-dir", type=Path, default=Path("results/demo"))
    args = parser.parse_args()
    device = get_device()

    outputs = []
    for path in (args.classifier, args.unet):
        model, cfg = load_model(path, device)
        image = read_image(args.image, cfg["data"]["image_size"])                                    # (H, W)
        x = build_transform(train=False, channels=cfg["data"]["channels"])(torch.from_numpy(image)[None])  # (C, H, W)
        with torch.no_grad():
            outputs.append(model(x[None].to(device)).cpu())
    class_probs = outputs[0].softmax(dim=1)[0]        # (3,)
    tumor_probs = outputs[1].sigmoid()[0, 0].numpy()  # (256, 256)
    pred = tumor_probs > 0.5

    name = CLASS_NAMES[int(class_probs.argmax())]
    print(f"Image: {args.image}")
    print(f"Tumor type (ResNet18): {name}, probability {class_probs.max():.1%}")
    print(f"Tumor area (U-Net): {pred.mean():.2%} of the image")

    # only for images of this dataset: same folder, neighbour folder "masks"
    mask_path = args.image.resolve().parent.parent / "masks" / args.image.name
    true = read_mask(mask_path, pred.shape[0]) if args.image.resolve().parent.name == "images" and mask_path.exists() else None
    if true is not None:
        print(f"Dice with the mask of the dataset authors: {dice_iou(pred, true)[0]:.3f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{args.image.stem}.png"
    plot_demo(image, tumor_probs, true, f"{name} ({class_probs.max():.1%})", out)  # image is the 256x256 U-Net input
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
