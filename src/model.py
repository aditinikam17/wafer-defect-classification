"""A small CNN for 64x64 wafer maps.

Wafer maps are simple pictures with only 3 "colors" (no die / good / fail),
so a compact network (~0.6M parameters) is plenty. Huge networks built for
photos tend to memorize instead of learning here.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import CLASSES


def one_hot(x: torch.Tensor) -> torch.Tensor:
    """(B, H, W) of 0/1/2  ->  (B, 3, H, W) of 0.0/1.0.
    One channel each for 'no die', 'good', 'fail', so the network never has to
    guess whether 2 means 'twice as good' (it doesn't; the values are categories)."""
    return F.one_hot(x.long(), num_classes=3).permute(0, 3, 1, 2).float()


def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    """Two 3x3 'magnifying glass' layers, each followed by normalization and ReLU."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


class WaferCNN(nn.Module):
    def __init__(self, n_classes: int = len(CLASSES), width: int = 32, dropout: float = 0.3):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            conv_block(3, w), nn.MaxPool2d(2),          # 64 -> 32: dots and edges
            conv_block(w, 2 * w), nn.MaxPool2d(2),      # 32 -> 16: curves, small clumps
            conv_block(2 * w, 4 * w), nn.MaxPool2d(2),  # 16 -> 8 : rings, lines
            conv_block(4 * w, 4 * w),                   # 8x8 map of high-level clues (Grad-CAM looks here)
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(4 * w, n_classes)

    @property
    def gradcam_layer(self) -> nn.Module:
        return self.features[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:  # raw maps (B, H, W) -> one-hot channels
            x = one_hot(x)
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
