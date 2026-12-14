"""Two small, from-scratch segmentation networks with the same input/output.

Model A: convolutional U-Net, inspired by Ronneberger et al. (2015).
Model B: residual U-Net with attention-gated skip connections, inspired by
He et al. (2016) and Oktay et al. (2018). These are compact adaptations, not
claims to reproduce the published architectures or their reported accuracy.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
        )

    def forward(self, x):
        return self.net(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = (
            nn.Identity() if in_channels == out_channels
            else nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, bias=False),
                               nn.BatchNorm2d(out_channels))
        )

    def forward(self, x):
        return F.relu(self.net(x) + self.shortcut(x))


class AttentionGate(nn.Module):
    def __init__(self, gate_channels: int, skip_channels: int):
        super().__init__()
        intermediate = max(skip_channels // 2, 4)
        self.gate = nn.Conv2d(gate_channels, intermediate, 1)
        self.skip = nn.Conv2d(skip_channels, intermediate, 1)
        self.weight = nn.Conv2d(intermediate, 1, 1)

    def forward(self, gate, skip):
        alpha = torch.sigmoid(self.weight(F.relu(self.gate(gate) + self.skip(skip))))
        return skip * alpha


class CompactUNet(nn.Module):
    def __init__(self, base_channels: int = 12, residual_attention: bool = False):
        super().__init__()
        block = ResidualBlock if residual_attention else DoubleConv
        widths = [base_channels * 2**i for i in range(4)]
        self.enc1 = block(3, widths[0])
        self.enc2 = block(widths[0], widths[1])
        self.enc3 = block(widths[1], widths[2])
        self.bottleneck = block(widths[2], widths[3])
        self.pool = nn.MaxPool2d(2)
        self.dec3 = block(widths[3] + widths[2], widths[2])
        self.dec2 = block(widths[2] + widths[1], widths[1])
        self.dec1 = block(widths[1] + widths[0], widths[0])
        self.att3 = AttentionGate(widths[3], widths[2]) if residual_attention else None
        self.att2 = AttentionGate(widths[2], widths[1]) if residual_attention else None
        self.att1 = AttentionGate(widths[1], widths[0]) if residual_attention else None
        self.head = nn.Conv2d(widths[0], 1, 1)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    @staticmethod
    def _up(x, skip):
        return F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, image):
        e1 = self.enc1(image)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        u3 = self._up(b, e3)
        s3 = self.att3(u3, e3) if self.att3 is not None else e3
        d3 = self.dec3(torch.cat((u3, s3), dim=1))
        u2 = self._up(d3, e2)
        s2 = self.att2(u2, e2) if self.att2 is not None else e2
        d2 = self.dec2(torch.cat((u2, s2), dim=1))
        u1 = self._up(d2, e1)
        s1 = self.att1(u1, e1) if self.att1 is not None else e1
        return self.head(self.dec1(torch.cat((u1, s1), dim=1)))


MODEL_NAMES = {
    "model_a": "Compact U-Net",
    "model_b": "Residual Attention U-Net",
}


def build_model(model_id: str, base_channels: int = 12) -> nn.Module:
    if model_id not in MODEL_NAMES:
        raise ValueError(f"Unknown model {model_id!r}. Choose {tuple(MODEL_NAMES)}.")
    return CompactUNet(base_channels, residual_attention=model_id == "model_b")


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
