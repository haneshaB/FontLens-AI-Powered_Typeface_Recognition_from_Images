"""Model definitions.

- FontResNet: ResNet-style CNN (~8M params), the main model, meant for GPU training.
- FontNet:    compact plain CNN (~0.5M params), a baseline that trains on a CPU.
"""
import torch
import torch.nn as nn


# ---------------------------------------------------------------- FontResNet
class BasicBlock(nn.Module):
    """Two 3x3 convs with a residual (skip) connection, as in ResNet-18/34."""

    def __init__(self, c_in, c_out, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Identity()
        if stride != 1 or c_in != c_out:
            self.shortcut = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class FontResNet(nn.Module):
    """ResNet for 64x192 grayscale text images.

    stem (stride 2)      64x192 -> 32x96
    stage1  64 ch        32x96
    stage2 128 ch  /2 -> 16x48
    stage3 256 ch  /2 ->  8x24
    stage4 384 ch  /2 ->  4x12
    global avg pool -> dropout -> linear
    """

    def __init__(self, n_classes, widths=(64, 128, 256, 384), depths=(2, 2, 2, 2), dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, widths[0], 3, 1, 1, bias=False), nn.BatchNorm2d(widths[0]),
            nn.ReLU(inplace=True),
        )
        layers, c_in = [], widths[0]
        for i, (w, d) in enumerate(zip(widths, depths)):
            for j in range(d):
                stride = 2 if (j == 0 and i > 0) else 1
                layers.append(BasicBlock(c_in, w, stride))
                c_in = w
        self.stages = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, n_classes))

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        # zero-init last BN in each block: each residual block starts as identity
        for m in self.modules():
            if isinstance(m, BasicBlock):
                nn.init.zeros_(m.bn2.weight)

    def forward(self, x):
        return self.head(self.pool(self.stages(self.stem(x))))


# ---------------------------------------------------------------- FontNet (baseline)
def conv_block(c_in, c_out, double=True):
    layers = [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
              nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
    if double:
        layers += [nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
                   nn.BatchNorm2d(c_out), nn.ReLU(inplace=True)]
    layers.append(nn.MaxPool2d(2))
    return nn.Sequential(*layers)


class FontNet(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(1, 24, double=False), conv_block(24, 48, double=False),
            conv_block(48, 96), conv_block(96, 160))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(160, n_classes))

    def forward(self, x):
        return self.head(self.pool(self.features(x)))


# ---------------------------------------------------------------- helpers
def build_model(name, n_classes):
    if name == "resnet":
        return FontResNet(n_classes)
    if name == "small":
        return FontNet(n_classes)
    raise ValueError(f"unknown model '{name}' (use 'resnet' or 'small')")


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    for name in ("resnet", "small"):
        m = build_model(name, 21)
        print(f"{name:6s} out={tuple(m(torch.zeros(2, 1, 64, 192)).shape)} params={count_params(m):,}")
