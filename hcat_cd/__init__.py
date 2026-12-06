"""HCAT: Head-Consistency Adversarial Training for robust change detection."""

from .losses import HCATStats, hcat_margin_loss, flip_rate_upper_bound
from .preprocessing import whole_date_standardize, standardize_pair
from .evaluation import clean_to_shift_flip_rate
from .perturbations import (
    ShiftSeverity,
    ShiftSpec,
    StructuredPairPerturber,
    SEVERITIES,
    ordinary_regime,
    activated_regime,
    extrapolated_regime,
    composite_regime,
)
from .training import HCATConfig, HCATObjective, physical_augmentation_loss, early_fusion_forward, two_input_forward

__all__ = [
    "HCATStats",
    "hcat_margin_loss",
    "flip_rate_upper_bound",
    "ShiftSeverity",
    "ShiftSpec",
    "StructuredPairPerturber",
    "SEVERITIES",
    "ordinary_regime",
    "activated_regime",
    "extrapolated_regime",
    "composite_regime",
    "HCATConfig",
    "HCATObjective",
    "physical_augmentation_loss",
    "whole_date_standardize",
    "standardize_pair",
    "clean_to_shift_flip_rate",
    "early_fusion_forward",
    "two_input_forward",
]

__version__ = "1.0.0"
