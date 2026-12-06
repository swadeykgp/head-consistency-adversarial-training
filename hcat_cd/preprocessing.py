"""Small preprocessing utilities for change-detection pipelines."""
from __future__ import annotations

from typing import Tuple
import torch


def whole_date_standardize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Standardize each sample/date over all channels and pixels.

    Input shape is ``[B,C,H,W]``. This mirrors the whole-date normalization
    convention used in the motivating multispectral experiments, but it is
    optional: callers can supply any preprocessing appropriate to their data.
    """
    if x.ndim != 4:
        raise ValueError(f"Expected [B,C,H,W], got {tuple(x.shape)}")
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    std = x.std(dim=(1, 2, 3), keepdim=True).clamp_min(eps)
    return (x - mean) / std


def standardize_pair(t1: torch.Tensor, t2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    return whole_date_standardize(t1), whole_date_standardize(t2)
