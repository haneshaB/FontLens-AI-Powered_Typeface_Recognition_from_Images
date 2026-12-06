"""Predict the typeface in an image of text.

Usage:
    python -m src.predict path/to/image.png            # your own crop of a text line
    python -m src.predict --demo "Hello World" --font Lora   # renders text, then predicts
"""
import argparse

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from . import config as C
from .model import build_model


def load_model():
    ckpt = torch.load(C.CHECKPOINT, map_location="cpu")
    model = build_model(ckpt.get("model", "small"), len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["classes"]


def preprocess(img: Image.Image) -> torch.Tensor:
    """Grayscale, letterbox to the model's aspect ratio, resize, normalise."""
    img = img.convert("L")
    target_ratio = C.IMG_W / C.IMG_H
    w, h = img.size
    fill = int(np.median(np.asarray(img)))  # pad with background colour
    if w / h < target_ratio:
        new_w = int(h * target_ratio)
        img = ImageOps.pad(img, (new_w, h), color=fill)
    else:
        new_h = int(w / target_ratio)
        img = ImageOps.pad(img, (w, new_h), color=fill)
    img = img.resize((C.IMG_W, C.IMG_H), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0)[None, None]
    return (x - 0.5) / 0.5


def predict(img: Image.Image, top_k=3):
    model, classes = load_model()
    with torch.no_grad():
        p = torch.softmax(model(preprocess(img)), 1)[0]
    vals, idx = p.topk(top_k)
    return [(classes[i], float(v)) for v, i in zip(vals, idx)]


def render_demo(text, font_name):
    font = ImageFont.truetype(str(C.FONT_DIR / f"{font_name}.ttf"), 48)
    l, t, r, b = font.getbbox(text)
    img = Image.new("L", (r - l + 40, b - t + 40), 255)
    ImageDraw.Draw(img).text((20 - l, 20 - t), text, font=font, fill=0)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", nargs="?")
    ap.add_argument("--demo", help="text to render for a quick demo")
    ap.add_argument("--font", default="Lora", help="font to render the demo text in")
    ap.add_argument("--top_k", type=int, default=3)
    a = ap.parse_args()

    if a.demo:
        img = render_demo(a.demo, a.font)
        print(f'Rendered "{a.demo}" in {a.font}')
    elif a.image:
        img = Image.open(a.image)
    else:
        ap.error("give an image path or --demo TEXT")

    for rank, (name, prob) in enumerate(predict(img, a.top_k), 1):
        print(f"  {rank}. {name:14s} {prob:6.1%}")


if __name__ == "__main__":
    main()
