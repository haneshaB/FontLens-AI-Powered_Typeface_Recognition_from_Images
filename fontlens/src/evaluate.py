"""Evaluate the best checkpoint on the held-out test set.

Writes to results/: metrics.json, classification_report.txt, confusion_matrix.png,
misclassified_examples.png, and updates the Results section of README.md.

Usage:
    python -m src.evaluate
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from . import config as C
from .model import build_model, count_params
from .train import load_split, predict_all

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def top_confusions(cm, classes, k=6):
    pairs = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j], classes[i], classes[j]))
    return sorted(pairs, reverse=True)[:k]


def save_misclassified(X, y, pred, probs, classes, path, n=12):
    wrong = (pred != y).nonzero()[0][:n]
    if len(wrong) == 0:
        return
    cols = 3
    rows = int(np.ceil(len(wrong) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(12, 1.6 * rows))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axes).ravel(), wrong):
        ax.imshow(X[i], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"true: {classes[y[i]]}  |  pred: {classes[pred[i]]} ({probs[i].max():.0%})",
                     fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def update_readme(block):
    text = C.README.read_text(encoding="utf-8")
    if START in text and END in text:
        pre, rest = text.split(START, 1)
        _, post = rest.split(END, 1)
        C.README.write_text(f"{pre}{START}\n{block}\n{END}{post}", encoding="utf-8")
        print("Updated the Results section in README.md")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(C.CHECKPOINT, map_location=device)
    classes = ckpt["classes"]
    model = build_model(ckpt["model"], len(classes)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)

    X, y = load_split("test", device)
    probs = predict_all(model, X, device).cpu()
    y = y.cpu().numpy()
    pred = probs.argmax(1).numpy()

    top1 = float((pred == y).mean())
    top3 = float((probs.topk(3, 1).indices.numpy() == y[:, None]).any(1).mean())
    macro_f1 = float(f1_score(y, pred, average="macro"))
    report = classification_report(y, pred, target_names=classes, digits=3, zero_division=0)
    print(f"Test images: {len(y):,}\nTop-1 accuracy: {top1:.4f}\nTop-3 accuracy: {top3:.4f}\n"
          f"Macro F1: {macro_f1:.4f}\n")
    print(report)

    C.RESULTS_DIR.mkdir(exist_ok=True)
    metrics = dict(model=ckpt["model"], params=count_params(model), classes=len(classes),
                   test_images=int(len(y)), best_epoch=ckpt.get("epoch"),
                   top1_accuracy=round(top1, 4), top3_accuracy=round(top3, 4),
                   macro_f1=round(macro_f1, 4))
    (C.RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (C.RESULTS_DIR / "classification_report.txt").write_text(report)

    cm = confusion_matrix(y, pred, normalize="true")
    n = len(classes)
    fig, ax = plt.subplots(figsize=(0.55 * n + 3, 0.5 * n + 2.5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), classes, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(n), classes, fontsize=8)
    for i in range(n):
        for j in range(n):
            if cm[i, j] >= 0.02:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix (test top-1 = {top1:.1%})")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(C.RESULTS_DIR / "confusion_matrix.png", dpi=120)
    plt.close(fig)

    save_misclassified(X.cpu().numpy(), y, pred, probs.numpy(), classes,
                       C.RESULTS_DIR / "misclassified_examples.png")

    # per-class recall, sorted, for the README
    recall = np.diag(cm)
    order = np.argsort(recall)
    easiest = ", ".join(f"{classes[i]} ({recall[i]:.1%})" for i in order[::-1][:4])
    hardest = ", ".join(f"{classes[i]} ({recall[i]:.1%})" for i in order[:4])
    conf = "\n".join(f"| {t} | {p} | {v:.1%} |" for v, t, p in top_confusions(cm, classes))

    block = f"""Held-out test set: **{len(y):,} images** ({len(y)//n} per font), generated with a different random seed and never seen in training.

| Metric | Score |
|---|---|
| **Top-1 accuracy** | **{top1:.1%}** (random guess = {1/n:.1%}) |
| **Top-3 accuracy** | **{top3:.1%}** |
| Macro F1 | {macro_f1:.3f} |
| Model | `{ckpt['model']}`, {count_params(model):,} parameters, best epoch {ckpt.get('epoch')} |

- **Easiest fonts:** {easiest}
- **Hardest fonts:** {hardest}

**Most common confusions** (share of that font's test images):

| True font | Predicted as | Rate |
|---|---|---|
{conf}

![training curves](results/training_curves.png)
![confusion matrix](results/confusion_matrix.png)
![misclassified examples](results/misclassified_examples.png)"""
    update_readme(block)
    print("Saved results/metrics.json, classification_report.txt, confusion_matrix.png, "
          "misclassified_examples.png")


if __name__ == "__main__":
    main()
