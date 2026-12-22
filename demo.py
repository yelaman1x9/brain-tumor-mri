"""Live demo in the browser: one MRI slice, two networks side by side.

python demo.py            then open http://127.0.0.1:8000 (opens by itself), stop with Ctrl+C

The images come from the test set, so the networks never saw these patients during training.
The button "Your image" opens any other picture. It stays in memory and is not saved.
"""
import argparse
import base64
import json
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import torch

from src.dataset import CLASS_NAMES, load_split, prepare_image, read_image
from src.models import build_model
from src.segmentation import dice_iou, read_mask
from src.train_utils import get_device, load_checkpoint

IMAGES, MASKS = Path("data/processed/images"), Path("data/processed/masks")
SIZE, SHOWN = 256, 512                           # network input size, size on the screen
MAX_UPLOAD = 30 * 1024 * 1024                    # bytes
THRESHOLD = 0.5                                  # a pixel is tumor if its probability is above this
GREEN, ORANGE = (120, 220, 60), (40, 140, 255)   # OpenCV colors are BGR


def load_network(path: str, device) -> torch.nn.Module:
    checkpoint = load_checkpoint(path, device)
    model = build_model(checkpoint["config"]).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    return model


@torch.no_grad()
def predict(model, image: np.ndarray, device) -> tuple:
    x = (torch.from_numpy(image)[None, None] - 0.5) / 0.5      # (1, 1, 256, 256), values -1..1
    logits, type_logits = model(x.to(device))                  # (1, 1, 256, 256) and (1, 3)
    types = type_logits.softmax(dim=1)[0].tolist()
    return logits.sigmoid()[0, 0].cpu().numpy(), types         # probability of every pixel, probability of every type


def open_upload(data: bytes) -> np.ndarray:
    """Decode a picture sent by the page. Black borders make it square, so that the head is not stretched."""
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED) if data else None
    if image is None:
        raise ValueError("Cannot read this file. Please choose a PNG or JPG picture.")
    h, w = image.shape[:2]
    side = max(h, w)
    top, left = (side - h) // 2, (side - w) // 2
    image = cv2.copyMakeBorder(image, top, side - h - top, left, side - w - left, cv2.BORDER_CONSTANT, value=0)
    return prepare_image(image, SIZE)


def draw(image: np.ndarray, marked: np.ndarray | None = None, true: np.ndarray | None = None) -> str:
    """Gray slice + orange pixels marked by the method + green line around the true tumor, as a PNG for the page."""
    big = cv2.resize(image, (SHOWN, SHOWN), interpolation=cv2.INTER_CUBIC).clip(0, 1) * 255
    picture = cv2.cvtColor(big.astype(np.uint8), cv2.COLOR_GRAY2BGR)

    def enlarge(mask):
        return cv2.resize(mask.astype(np.uint8), (SHOWN, SHOWN), interpolation=cv2.INTER_NEAREST)

    if marked is not None:
        area = enlarge(marked) > 0
        picture[area] = (0.45 * picture[area] + 0.55 * np.array(ORANGE)).astype(np.uint8)
        edges, _ = cv2.findContours(enlarge(marked), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(picture, edges, -1, ORANGE, 1, cv2.LINE_AA)
    if true is not None:
        lines, _ = cv2.findContours(enlarge(true), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(picture, lines, -1, GREEN, 2, cv2.LINE_AA)
    return "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", picture)[1]).decode()


def answer(image: np.ndarray, true: np.ndarray | None, probs: dict, show_true: bool) -> list[dict]:
    """Pictures and scores for one image. A pixel is tumor if its probability is above 0.5.

    true is the mask drawn by doctors. An uploaded picture has no such mask, so it gets no Dice.
    """
    line = true if show_true else None
    panels = [{"name": "MRI slice", "picture": draw(image, true=line), "dice": None, "types": None}]
    for name, (p, types) in probs.items():
        marked = p > THRESHOLD
        panels.append({"name": name, "picture": draw(image, marked, line), "dice": None if true is None else round(dice_iou(marked, true)[0], 2),
                       "types": [{"name": n, "p": v} for n, v in zip(CLASS_NAMES, types)]})
    return panels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    args = parser.parse_args()
    device = get_device()
    networks = {"MLP": load_network("checkpoints/mlp.pt", device), "U-Net": load_network("checkpoints/unet.pt", device)}
    test = load_split("splits.csv", "test")
    page = Path("demo.html").read_bytes()

    @lru_cache(maxsize=50)  # the networks run once per image; switching the true outline on and off does not run them again
    def probabilities(file: str) -> dict:
        image = read_image(IMAGES / file, SIZE)
        return {name: predict(model, image, device) for name, model in networks.items()}

    upload = {}  # the last uploaded picture and the answers of the networks

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            size = int(self.headers.get("Content-Length", 0))
            if self.path != "/upload" or size > MAX_UPLOAD:
                self.close_connection = True
                return self.send_error(413 if self.path == "/upload" else 404)
            try:
                image = open_upload(self.rfile.read(size))
            except (ValueError, cv2.error):
                return self.send_error(400)
            upload.update(image=image, probs={name: predict(model, image, device) for name, model in networks.items()})
            self.reply(b"{}", "application/json")

        def do_GET(self):
            url = urlparse(self.path)
            if url.path == "/":
                return self.reply(page, "text/html; charset=utf-8")
            if url.path == "/list":
                data = [{"file": r.file, "type": r.class_name} for r in test.itertuples()]
                return self.reply(json.dumps(data).encode(), "application/json")
            if url.path == "/predict":
                q = {k: v[0] for k, v in parse_qs(url.query).items()}
                show_true = q.get("true", "1") == "1"
                file = q.get("file")
                panels = None
                if file in set(test.file):
                    panels = answer(read_image(IMAGES / file, SIZE), read_mask(MASKS / file, SIZE), probabilities(file), show_true)
                elif "upload" in q and upload:
                    panels = answer(upload["image"], None, upload["probs"], False)
                if panels:
                    return self.reply(json.dumps({"panels": panels}).encode(), "application/json")
            self.send_error(404)

        def reply(self, body: bytes, kind: str):
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    server = HTTPServer(("127.0.0.1", args.port), Handler)  # only this computer can open the page
    address = f"http://127.0.0.1:{args.port}"
    print(f"Demo: {address}   (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped")


if __name__ == "__main__":
    main()
