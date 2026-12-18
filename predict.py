"""Classify one image.

python predict.py --image data/processed/images/28.png --checkpoint checkpoints/resnet18.pt
"""
import argparse

import torch

from src.dataset import CLASS_NAMES, build_transform, read_image
from src.models import build_model
from src.train_utils import get_device, load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    device = get_device()
    checkpoint = load_checkpoint(args.checkpoint, device)
    cfg = checkpoint["config"]  # the checkpoint remembers how it was trained
    model = build_model(cfg, load_pretrained=False).to(device).eval()
    model.load_state_dict(checkpoint["model"])

    image = torch.from_numpy(read_image(args.image, cfg["data"]["image_size"])).unsqueeze(0)  # (1, H, W)
    x = build_transform(train=False, channels=cfg["data"]["channels"])(image)                 # (C, H, W)
    with torch.no_grad():
        probs = model(x.unsqueeze(0).to(device)).softmax(dim=1)[0].cpu()                      # (3,)

    print(f"Model: {cfg['name']}\nImage: {args.image}")
    print(f"Predicted class: {CLASS_NAMES[int(probs.argmax())]}")
    for name, p in zip(CLASS_NAMES, probs.tolist()):
        print(f"  {name:11s} {p:.4f}")


if __name__ == "__main__":
    main()
