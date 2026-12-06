"""Synthetic dataset generator.

Renders random words/phrases in each font, then applies "real-world" degradations
(rotation, blur, noise, JPEG artifacts, uneven backgrounds, varying contrast) so the
model learns typeface shape rather than rendering details. This mirrors the approach
used in the DeepFont paper (Wang et al., 2015), which trained largely on synthetic text images.

Usage:
    python -m src.generate_data            # full dataset (~155k images, a few minutes)
    python -m src.generate_data --quick    # tiny dataset for a smoke test
"""
import os

# Each worker process only needs one math thread. Without this, every process
# (spawned fresh on Windows) reserves OpenBLAS buffers for all CPU threads and RAM runs out.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import io
import json
import multiprocessing as mp
import random
import string
import time

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import config as C

WORDS = (
    "design create studio photo vector layer brush canvas pixel render typeface kerning "
    "baseline glyph serif sans bold italic poster flyer brand logo color gradient shadow "
    "illustrate sketch garden river ocean document creative mountain motion frame "
    "studio market launch summer festival coffee travel music digital future vision "
    "hello world quick brown fox jumps over lazy dog sphinx quartz judge vow "
    "amazing weekend special offer limited edition grand opening welcome home "
    "chapter story novel journal report annual summary invoice menu recipe "
    "harbor forest silver golden velvet thunder whisper lantern compass orbit"
).split()


def random_text(rng):
    mode = rng.random()
    if mode < 0.6:
        words = rng.sample(WORDS, k=rng.randint(1, 3))
        text = " ".join(words)
    elif mode < 0.85:
        text = "".join(rng.choices(string.ascii_letters, k=rng.randint(4, 10)))
    else:
        text = "".join(rng.choices(string.ascii_letters + string.digits + "&?!$", k=rng.randint(4, 9)))
    r = rng.random()
    if r < 0.2:
        text = text.upper()
    elif r < 0.35:
        text = text.title()
    return text


def background(rng, w, h):
    base = rng.randint(170, 255)
    arr = np.full((h, w), base, dtype=np.float32)
    if rng.random() < 0.5:  # linear gradient
        g = np.linspace(0, rng.uniform(-60, 60), w)[None, :]
        arr += g
    return arr


def render_sample(font_path, rng, np_rng):
    canvas_w, canvas_h = C.IMG_W * 2, C.IMG_H * 2
    size = rng.randint(34, 62)
    font = ImageFont.truetype(str(font_path), size)
    text = random_text(rng)

    # Fit text width to canvas by shrinking if needed
    while True:
        bbox = font.getbbox(text)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if tw <= canvas_w * 0.95 or size <= 18:
            break
        size -= 4
        font = ImageFont.truetype(str(font_path), size)

    bg = background(rng, canvas_w, canvas_h)
    text_layer = Image.new("L", (canvas_w, canvas_h), 0)
    draw = ImageDraw.Draw(text_layer)
    x = rng.randint(0, max(0, canvas_w - tw)) - bbox[0]
    y = (canvas_h - th) // 2 - bbox[1] + rng.randint(-8, 8)
    draw.text((x, y), text, font=font, fill=255)

    if rng.random() < 0.5:
        text_layer = text_layer.rotate(rng.uniform(-4, 4), resample=Image.BILINEAR)

    ink = rng.randint(0, 90)
    alpha = np.asarray(text_layer, dtype=np.float32) / 255.0
    img = bg * (1 - alpha) + ink * alpha

    if rng.random() < 0.15:  # inverted (light text on dark)
        img = 255 - img

    img = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    img = img.resize((C.IMG_W, C.IMG_H), Image.BILINEAR)

    if rng.random() < 0.4:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))

    arr = np.asarray(img, dtype=np.float32)
    if rng.random() < 0.5:
        arr += np_rng.normal(0, rng.uniform(2, 10), arr.shape)
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    if rng.random() < 0.4:  # JPEG compression artifacts
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=rng.randint(30, 85))
        img = Image.open(io.BytesIO(buf.getvalue())).convert("L")

    return np.asarray(img, dtype=np.uint8)


def _render_chunk(args):
    """Worker: render `n` images of one font with its own seed (so runs are reproducible)."""
    font_path, label, n, seed = args
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    X = np.stack([render_sample(font_path, rng, np_rng) for _ in range(n)])
    return X, np.full(n, label, dtype=np.int64)


def build_split(files, n_per_class, base_seed, workers, chunk=500):
    jobs = []
    for label, f in enumerate(files):
        done = 0
        while done < n_per_class:
            n = min(chunk, n_per_class - done)
            jobs.append((str(f), label, n, base_seed * 1_000_003 + label * 10_007 + done))
            done += n
    # Fill one pre-allocated array as chunks arrive (keeps peak RAM ~= dataset size)
    total = n_per_class * len(files)
    X = np.empty((total, C.IMG_H, C.IMG_W), dtype=np.uint8)
    y = np.empty(total, dtype=np.int64)
    offsets, pos = [], 0
    for j in jobs:
        offsets.append(pos)
        pos += j[2]

    def store(i, part):
        n = len(part[1])
        X[offsets[i]:offsets[i] + n], y[offsets[i]:offsets[i] + n] = part
        print(f"\r    {i + 1}/{len(jobs)} chunks", end="", flush=True)

    if workers > 1:
        with mp.Pool(workers) as pool:
            for i, part in enumerate(pool.imap(_render_chunk, jobs)):
                store(i, part)
    else:
        for i, j in enumerate(jobs):
            store(i, _render_chunk(j))
    print()
    return X, y


def main():
    ap = argparse.ArgumentParser(description="Generate the synthetic font dataset")
    ap.add_argument("--n_train", type=int, default=C.N_TRAIN, help="train images per font")
    ap.add_argument("--n_val", type=int, default=C.N_VAL)
    ap.add_argument("--n_test", type=int, default=C.N_TEST)
    ap.add_argument("--workers", type=int, default=min(8, max(1, (os.cpu_count() or 2) - 1)),
                    help="parallel CPU processes (default: up to 8)")
    ap.add_argument("--quick", action="store_true", help="tiny dataset for a smoke test")
    a = ap.parse_args()
    if a.quick:
        a.n_train, a.n_val, a.n_test = C.QUICK["n_train"], C.QUICK["n_val"], C.QUICK["n_test"]

    names, files = C.font_classes()
    print(f"Found {len(names)} font classes: {', '.join(names)}")
    print(f"Using {a.workers} CPU worker(s)")
    C.DATA_DIR.mkdir(exist_ok=True)
    for split, n, seed in [("train", a.n_train, 1), ("val", a.n_val, 2), ("test", a.n_test, 3)]:
        t0 = time.time()
        X, y = build_split(files, n, seed, a.workers)
        # Uncompressed .npy so training can load ~1.5 GB quickly
        np.save(C.DATA_DIR / f"{split}_X.npy", X)
        np.save(C.DATA_DIR / f"{split}_y.npy", y)
        print(f"  {split:5s}: {X.shape[0]:,} images ({X.nbytes/1e9:.2f} GB) in {time.time()-t0:.0f}s")
    (C.DATA_DIR / "classes.json").write_text(json.dumps(names))

    # Preview grid for the README: 3 samples per font
    rng, np_rng = random.Random(0), np.random.default_rng(0)
    rows = [np.concatenate([render_sample(f, rng, np_rng) for _ in range(3)], axis=1) for f in files]
    (C.ROOT / "assets").mkdir(exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(C.ROOT / "assets" / "sample_grid.png")
    print("Saved preview -> assets/sample_grid.png")


if __name__ == "__main__":
    main()