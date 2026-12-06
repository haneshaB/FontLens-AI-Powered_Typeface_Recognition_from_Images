"""Central configuration for FontLens.

Defaults are sized for a single consumer GPU (tested target: RTX 5070, 8-12 GB VRAM).
Every value can be overridden from the command line of each script, and the
`--quick` flag gives a tiny run for checking the pipeline on a CPU.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FONT_DIR = ROOT / "fonts"
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CHECKPOINT = RESULTS_DIR / "fontlens_best.pt"
README = ROOT / "README.md"

# Image size fed to the network (grayscale, height x width)
IMG_H, IMG_W = 64, 192

# Samples generated per font class (full run: 21 fonts x 7,400 = ~155k images)
N_TRAIN, N_VAL, N_TEST = 6000, 600, 800

# Training (full run)
MODEL = "resnet"          # "resnet" (FontResNet, ~8M params) or "small" (FontNet, ~0.5M)
EPOCHS = 40
BATCH_SIZE = 256
LR = 3e-3
WEIGHT_DECAY = 5e-4
LABEL_SMOOTHING = 0.1
SEED = 42

# --quick preset for a CPU smoke test
QUICK = dict(n_train=60, n_val=20, n_test=20, epochs=2, batch_size=64)


def font_classes():
    """Every .ttf/.otf in fonts/ is one class, sorted for a stable label order."""
    files = sorted(list(FONT_DIR.glob("*.ttf")) + list(FONT_DIR.glob("*.otf")))
    return [f.stem for f in files], files
