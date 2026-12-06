"""Tiny reference model used only by examples and tests."""
from __future__ import annotations
import torch
import torch.nn as nn


class TinyEarlyFusionCD(nn.Module):
    """Small binary segmentation model for smoke tests and examples."""

    def __init__(self, channels_per_date: int = 3, width: int = 16) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2 * channels_per_date, width, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, width, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(width, 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
