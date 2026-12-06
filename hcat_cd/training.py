"""High-level training helpers for integrating HCAT with a CD model."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import torch
import torch.nn as nn

from .losses import hcat_margin_loss

ForwardFn = Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor]


def two_input_forward(model: nn.Module, t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
    """Call a model whose forward signature is ``model(t1, t2)``."""
    return model(t1, t2)


def early_fusion_forward(model: nn.Module, t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
    """Concatenate dates along channels and call ``model(cat([t1,t2], dim=1))``."""
    return model(torch.cat([t1, t2], dim=1))


@dataclass(frozen=True)
class HCATConfig:
    lambda_hcat: float = 0.35
    tau: float = 0.10

    def __post_init__(self) -> None:
        if self.lambda_hcat < 0:
            raise ValueError("lambda_hcat must be non-negative")
        if self.tau <= 0:
            raise ValueError("tau must be positive")


class HCATObjective:
    """Compose supervised change-detection loss with HCAT consistency.

    This class performs no optimization itself; it returns a differentiable
    total loss so it can drop into an existing PyTorch training loop.
    """

    def __init__(
        self,
        supervised_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        config: HCATConfig = HCATConfig(),
        forward_fn: ForwardFn = two_input_forward,
    ) -> None:
        self.supervised_loss = supervised_loss
        self.config = config
        self.forward_fn = forward_fn

    def __call__(
        self,
        model: nn.Module,
        clean_pair: Tuple[torch.Tensor, torch.Tensor],
        shifted_pair: Tuple[torch.Tensor, torch.Tensor],
        target: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        clean_t1, clean_t2 = clean_pair
        shifted_t1, shifted_t2 = shifted_pair

        clean_logits = self.forward_fn(model, clean_t1, clean_t2)
        shifted_logits = self.forward_fn(model, shifted_t1, shifted_t2)

        supervised = self.supervised_loss(clean_logits, target)
        consistency, stats = hcat_margin_loss(
            clean_logits,
            shifted_logits,
            tau=self.config.tau,
        )
        total = supervised + self.config.lambda_hcat * consistency

        logs = {
            "loss": float(total.detach()),
            "supervised_loss": float(supervised.detach()),
            **stats.as_dict(),
        }
        return total, logs


def physical_augmentation_loss(
    model: nn.Module,
    clean_pair: Tuple[torch.Tensor, torch.Tensor],
    shifted_pair: Tuple[torch.Tensor, torch.Tensor],
    target: torch.Tensor,
    supervised_loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    clean_weight: float = 0.5,
    forward_fn: ForwardFn = two_input_forward,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Matched direct-augmentation baseline used for controlled comparisons."""
    if not 0.0 <= clean_weight <= 1.0:
        raise ValueError("clean_weight must lie in [0,1]")
    clean_logits = forward_fn(model, *clean_pair)
    shifted_logits = forward_fn(model, *shifted_pair)
    clean_loss = supervised_loss(clean_logits, target)
    shifted_loss = supervised_loss(shifted_logits, target)
    total = clean_weight * clean_loss + (1.0 - clean_weight) * shifted_loss
    return total, {
        "loss": float(total.detach()),
        "clean_supervised_loss": float(clean_loss.detach()),
        "shifted_supervised_loss": float(shifted_loss.detach()),
    }
