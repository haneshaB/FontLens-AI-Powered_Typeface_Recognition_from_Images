"""Train FontLens.

The whole dataset is kept as uint8 on the GPU and augmented there, so training is
not held back by CPU data loading (which matters on Windows laptops).

Usage:
    python -m src.train                    # full run with defaults from config.py
    python -m src.train --epochs 60        # override anything
    python -m src.train --model small      # baseline CNN
    python -m src.train --quick            # smoke test (CPU is fine)
"""
import argparse
import json
import math
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C
from .model import build_model, count_params


# ---------------------------------------------------------------- data
def load_split(split, device):
    X = torch.from_numpy(np.load(C.DATA_DIR / f"{split}_X.npy"))
    y = torch.from_numpy(np.load(C.DATA_DIR / f"{split}_y.npy"))
    return X.to(device), y.to(device)


def load_classes():
    return json.loads((C.DATA_DIR / "classes.json").read_text())


def to_input(xb_uint8):
    """uint8 (B,H,W) -> float (B,1,H,W) scaled to [-1, 1]."""
    return xb_uint8.unsqueeze(1).float().div_(255.0)


def normalize(x):
    return (x - 0.5) / 0.5


def gpu_augment(x):
    """Random geometric + photometric augmentation on a batch in [0,1], shape (B,1,H,W)."""
    B, dev = x.shape[0], x.device
    # geometric: scale, small rotation, slight shear, translation (one affine per image)
    s = torch.empty(B, device=dev).uniform_(0.85, 1.12)
    a = torch.empty(B, device=dev).uniform_(-3, 3) * math.pi / 180
    sh = torch.empty(B, device=dev).uniform_(-0.04, 0.04)   # in pixels: ~±2 degrees of slant
    tx = torch.empty(B, device=dev).uniform_(-0.12, 0.12)
    ty = torch.empty(B, device=dev).uniform_(-0.10, 0.10)
    # affine_grid works in normalised coords (x and y both in [-1, 1]); the image is
    # 3x wider than tall, so rotation/shear terms are rescaled by the aspect ratio r
    # to keep them true angles in pixel space (otherwise text gets slanted like italics).
    r = x.shape[2] / x.shape[3]
    cos, sin = torch.cos(a) / s, torch.sin(a) / s
    theta = torch.stack([
        torch.stack([cos, (-sin + sh) * r, tx], 1),
        torch.stack([sin / r, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)

    # photometric: contrast / brightness / noise / occasional inversion
    c = torch.empty(B, 1, 1, 1, device=dev).uniform_(0.7, 1.3)
    b = torch.empty(B, 1, 1, 1, device=dev).uniform_(-0.1, 0.1)
    x = (x - 0.5) * c + 0.5 + b
    x = x + torch.randn_like(x) * torch.empty(B, 1, 1, 1, device=dev).uniform_(0, 0.04)
    inv = (torch.rand(B, 1, 1, 1, device=dev) < 0.1).float()
    x = x * (1 - inv) + (1 - x) * inv

    # cutout: hide a small random patch in ~25% of images (forces use of several letters)
    H, W = x.shape[2:]
    m = torch.rand(B, device=dev) < 0.25
    if m.any():
        cx = torch.randint(0, W, (B,), device=dev)
        cy = torch.randint(0, H, (B,), device=dev)
        xs = torch.arange(W, device=dev)[None, None, :]
        ys = torch.arange(H, device=dev)[None, :, None]
        box = ((xs - cx[:, None, None]).abs() < W // 12) & ((ys - cy[:, None, None]).abs() < H // 4)
        fill = x.mean(dim=(1, 2, 3), keepdim=True)
        x = torch.where((box & m[:, None, None]).unsqueeze(1), fill, x)
    return x.clamp_(0, 1)


# ---------------------------------------------------------------- loops
def amp_settings(device):
    if device.type != "cuda":
        return False, None
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return True, dtype


@torch.no_grad()
def predict_all(model, X, device, batch=1024):
    """Softmax probabilities for a uint8 tensor of images."""
    model.eval()
    use_amp, dtype = amp_settings(device)
    out = []
    for i in range(0, len(X), batch):
        xb = normalize(to_input(X[i:i + batch]))
        if device.type == "cuda":
            xb = xb.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=dtype, enabled=use_amp):
            out.append(torch.softmax(model(xb).float(), 1))
    return torch.cat(out)


def train_one_epoch(model, X, y, opt, sched, scaler, loss_fn, batch_size, device):
    model.train()
    use_amp, dtype = amp_settings(device)
    perm = torch.randperm(len(y), device=device)
    n_batches = len(y) // batch_size          # drop last partial batch (stable BatchNorm)
    loss_sum, correct, seen = 0.0, 0, 0
    for i in range(n_batches):
        idx = perm[i * batch_size:(i + 1) * batch_size]
        xb = normalize(gpu_augment(to_input(X[idx])))
        yb = y[idx]
        if device.type == "cuda":
            xb = xb.contiguous(memory_format=torch.channels_last)
        with torch.autocast(device.type, dtype=dtype, enabled=use_amp):
            logits = model(xb)
            loss = loss_fn(logits.float(), yb)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        loss_sum += loss.item() * len(yb)
        correct += (logits.argmax(1) == yb).sum().item()
        seen += len(yb)
    return loss_sum / seen, correct / seen


# ---------------------------------------------------------------- main
def plot_history(history, path):
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="val")
    ax[0].set_title("Loss")
    ax[1].plot(ep, [h["train_acc"] for h in history], label="train (augmented)")
    ax[1].plot(ep, [h["val_acc"] for h in history], label="val")
    ax[1].set_title("Top-1 accuracy")
    ax[2].plot(ep, [h["lr"] for h in history])
    ax[2].set_title("Learning rate")
    for a in ax:
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
    ax[0].legend(); ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Train FontLens")
    ap.add_argument("--model", default=C.MODEL, choices=["resnet", "small"])
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--batch_size", type=int, default=C.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=C.LR)
    ap.add_argument("--weight_decay", type=float, default=C.WEIGHT_DECAY)
    ap.add_argument("--patience", type=int, default=12, help="early-stopping patience (epochs)")
    ap.add_argument("--cpu", action="store_true", help="force CPU even if a GPU is available")
    ap.add_argument("--quick", action="store_true", help="tiny smoke-test run")
    a = ap.parse_args()
    if a.quick:
        a.epochs, a.batch_size = C.QUICK["epochs"], C.QUICK["batch_size"]

    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"Device: {torch.cuda.get_device_name(0)} | AMP dtype: {amp_settings(device)[1]}")
    else:
        print("Device: CPU (no CUDA GPU found; this will be slow for the full run)")

    classes = load_classes()
    Xtr, ytr = load_split("train", device)
    Xva, yva = load_split("val", device)

    model = build_model(a.model, len(classes)).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    print(f"Model: {a.model} ({count_params(model):,} params) | classes: {len(classes)} | "
          f"train: {len(ytr):,} | val: {len(yva):,} | epochs: {a.epochs} | batch: {a.batch_size}")

    loss_fn = nn.CrossEntropyLoss(label_smoothing=C.LABEL_SMOOTHING)
    decay = [p for n, p in model.named_parameters() if p.ndim > 1]
    no_decay = [p for n, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=a.lr)
    steps = a.epochs * (len(ytr) // a.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
    use_amp, dtype = amp_settings(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and dtype == torch.float16))

    C.RESULTS_DIR.mkdir(exist_ok=True)
    history, best, bad_epochs = [], 0.0, 0
    t_start = time.time()
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        lr_now = opt.param_groups[0]["lr"]
        tr_loss, tr_acc = train_one_epoch(model, Xtr, ytr, opt, sched, scaler, loss_fn,
                                          a.batch_size, device)
        probs = predict_all(model, Xva, device)
        va_loss = F.nll_loss(torch.log(probs + 1e-9), yva).item()
        va_acc = (probs.argmax(1) == yva).float().mean().item()
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc, lr=lr_now))
        dt = time.time() - t0
        flag = ""
        if va_acc > best:
            best, bad_epochs = va_acc, 0
            torch.save({"state_dict": model.state_dict(), "classes": classes, "model": a.model,
                        "epoch": epoch, "val_acc": va_acc}, C.CHECKPOINT)
            flag = "  * saved"
        else:
            bad_epochs += 1
        print(f"Epoch {epoch:3d}/{a.epochs} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
              f"val loss {va_loss:.3f} acc {va_acc:.4f} | {dt:.0f}s "
              f"({len(ytr) / dt:,.0f} img/s){flag}")
        (C.RESULTS_DIR / "history.json").write_text(json.dumps(history, indent=2))
        plot_history(history, C.RESULTS_DIR / "training_curves.png")
        if bad_epochs >= a.patience:
            print(f"Early stopping: no val improvement for {a.patience} epochs.")
            break

    mins = (time.time() - t_start) / 60
    print(f"\nDone in {mins:.1f} min. Best val accuracy: {best:.4f} -> "
          f"{C.CHECKPOINT.relative_to(C.ROOT)}")
    print("Next: python -m src.evaluate")


if __name__ == "__main__":
    main()
