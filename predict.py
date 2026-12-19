"""Find the tumor on one image.

python predict.py --image data/processed/images/243.png

Saves a picture to results/demo/. If the image belongs to the dataset, the mask
drawn by doctors is added for comparison.
"""
import argparse
from pathlib import Path

import torch

from src.dataset import read_image
from src.models import build_model
from src.plots import plot_prediction
from src.segmentation import dice_iou, read_mask
from src.train_utils import get_device, load_checkpoint


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--checkpoint", default="checkpoints/unet.pt")
    parser.add_argument("--out-dir", type=Path, default=Path("results/demo"))
    args = parser.parse_args()
    device = get_device()

    checkpoint = load_checkpoint(args.checkpoint, device)
    model = build_model(checkpoint["config"]).to(device).eval()
    model.load_state_dict(checkpoint["model"])

    image = read_image(args.image, checkpoint["config"]["data"]["image_size"])  # (256, 256), values 0..1
    x = (torch.from_numpy(image)[None, None] - 0.5) / 0.5                        # (1, 1, 256, 256), values -1..1
    probs = model(x.to(device)).sigmoid()[0, 0].cpu().numpy()                    # (256, 256), probability of every pixel
    pred = probs > 0.5
    print(f"Image: {args.image}")
    print(f"Tumor area: {pred.mean():.2%} of the image" if pred.any() else "No tumor found")

    # only for images of this dataset: same folder, neighbour folder "masks"
    mask_path = args.image.resolve().parent.parent / "masks" / args.image.name
    true = read_mask(mask_path, len(pred)) if args.image.resolve().parent.name == "images" and mask_path.exists() else None
    if true is not None:
        print(f"Dice with the mask drawn by doctors: {dice_iou(pred, true)[0]:.3f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{args.image.stem}.png"
    plot_prediction(image, probs, true, out)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
