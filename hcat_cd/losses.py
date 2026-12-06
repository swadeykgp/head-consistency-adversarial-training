"""Decision-margin objectives used by HCAT.

The public API is intentionally model-agnostic: callers provide clean and shifted
binary segmentation logits with shape ``[B, 2, H, W]``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class HCATStats:
    """Diagnostics returned together with the HCAT loss."""

    loss: float
    flip_rate: float
    active_fraction: float
    mean_margin: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "hcat_loss": self.loss,
            "flip_rate": self.flip_rate,
            "active_fraction": self.active_fraction,
            "mean_shifted_margin": self.mean_margin,
        }


def _validate_binary_logits(name: str, logits: torch.Tensor) -> None:
    if logits.ndim != 4:
        raise ValueError(f"{name} must have shape [B,2,H,W], got {tuple(logits.shape)}")
    if logits.shape[1] != 2:
        raise ValueError(
            f"HCAT currently targets binary change detection and expects two logits; "
            f"{name} has {logits.shape[1]} channels."
        )


def hcat_margin_loss(
    clean_logits: torch.Tensor,
    shifted_logits: torch.Tensor,
    tau: float = 0.1,
) -> Tuple[torch.Tensor, HCATStats]:
    """Compute Head-Consistency Adversarial Training loss.

    The clean prediction is detached and used as the reference class. The shifted
    output is penalized when the margin of that same class falls below ``tau``.

    Parameters
    ----------
    clean_logits:
        Clean binary segmentation logits with shape ``[B,2,H,W]``.
    shifted_logits:
        Logits for a perturbed version of the same input pair.
    tau:
        Desired positive decision margin under the shift.

    Returns
    -------
    loss, stats
        Differentiable scalar hinge loss and detached diagnostics.
    """
    _validate_binary_logits("clean_logits", clean_logits)
    _validate_binary_logits("shifted_logits", shifted_logits)
    if clean_logits.shape != shifted_logits.shape:
        raise ValueError(
            "clean_logits and shifted_logits must have identical shapes; got "
            f"{tuple(clean_logits.shape)} and {tuple(shifted_logits.shape)}"
        )
    if tau <= 0:
        raise ValueError("tau must be positive")

    clean_class = clean_logits.detach().argmax(dim=1)
    other_class = 1 - clean_class

    selected = torch.gather(
        shifted_logits, 1, clean_class.unsqueeze(1)
    ).squeeze(1)
    alternative = torch.gather(
        shifted_logits, 1, other_class.unsqueeze(1)
    ).squeeze(1)
    margin = selected - alternative

    loss = F.relu(float(tau) - margin).mean()

    with torch.no_grad():
        shifted_class = shifted_logits.argmax(dim=1)
        flip_rate = (shifted_class != clean_class).float().mean()
        active_fraction = (margin < float(tau)).float().mean()
        stats = HCATStats(
            loss=float(loss.detach()),
            flip_rate=float(flip_rate),
            active_fraction=float(active_fraction),
            mean_margin=float(margin.mean()),
        )

    return loss, stats


def flip_rate_upper_bound(hcat_loss: torch.Tensor | float, tau: float = 0.1) -> float:
    """Return the sample-level upper bound ``R_flip <= L_HCAT / tau``.

    This is an empirical bound over the sampled perturbations used to compute the
    loss, not a formal robustness certificate over unseen perturbations.
    """
    if tau <= 0:
        raise ValueError("tau must be positive")
    value = float(hcat_loss.detach()) if torch.is_tensor(hcat_loss) else float(hcat_loss)
    return value / float(tau)
