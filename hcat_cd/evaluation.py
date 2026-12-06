"""Evaluation helpers centered on decision consistency."""
from __future__ import annotations

from typing import Dict
import torch


def clean_to_shift_flip_rate(clean_logits: torch.Tensor, shifted_logits: torch.Tensor) -> float:
    """Fraction of pixels whose predicted class changes under the shift."""
    if clean_logits.shape != shifted_logits.shape:
        raise ValueError("clean_logits and shifted_logits must have the same shape")
    if clean_logits.ndim != 4 or clean_logits.shape[1] != 2:
        raise ValueError("Expected binary logits with shape [B,2,H,W]")
    with torch.no_grad():
        clean = clean_logits.argmax(dim=1)
        shifted = shifted_logits.argmax(dim=1)
        return float((clean != shifted).float().mean())


def binary_confusion(target: torch.Tensor, prediction: torch.Tensor) -> Dict[str, int]:
    """Pixel-level binary confusion counts for integer masks."""
    target = target.to(torch.int64)
    prediction = prediction.to(torch.int64)
    return {
        "tp": int(((target == 1) & (prediction == 1)).sum()),
        "tn": int(((target == 0) & (prediction == 0)).sum()),
        "fp": int(((target == 0) & (prediction == 1)).sum()),
        "fn": int(((target == 1) & (prediction == 0)).sum()),
    }


def f1_from_confusion(counts: Dict[str, int], eps: float = 1e-12) -> float:
    tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
    return float((2 * tp) / max(2 * tp + fp + fn, eps))
