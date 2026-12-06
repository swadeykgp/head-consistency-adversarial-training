"""Structured acquisition shifts for bitemporal change detection.

All transforms operate on raw or reflectance-like tensors in ``[0,1]`` with
shape ``[B,C,H,W]``. Apply dataset-specific normalization *after* perturbation.
The two dates are perturbed independently by default.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple
import math

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class ShiftSeverity:
    drift: float
    illumination: float
    gain: float
    offset: float
    blur_sigma: float


SEVERITIES: Dict[str, ShiftSeverity] = {
    "mild": ShiftSeverity(0.010, 0.05, 0.020, 0.005, 0.50),
    "moderate": ShiftSeverity(0.025, 0.10, 0.040, 0.010, 0.80),
    "stress": ShiftSeverity(0.050, 0.18, 0.080, 0.020, 1.20),
}


@dataclass(frozen=True)
class ShiftSpec:
    """One structured acquisition shift."""

    corruption: str
    severity: str = "stress"
    multiplier: float = 1.0

    def __post_init__(self) -> None:
        if self.corruption not in {"drift", "illumination", "calibration", "blur"}:
            raise ValueError(f"Unknown corruption: {self.corruption}")
        if self.severity not in SEVERITIES:
            raise ValueError(f"Unknown severity: {self.severity}")
        if self.multiplier < 0:
            raise ValueError("multiplier must be non-negative")


def ordinary_regime() -> Dict[str, Tuple[ShiftSpec, ...]]:
    """Mild and moderate single-family conditions."""
    return {
        f"{c}_{s}": (ShiftSpec(c, s, 1.0),)
        for s in ("mild", "moderate")
        for c in ("drift", "illumination", "calibration", "blur")
    }


def activated_regime() -> Dict[str, Tuple[ShiftSpec, ...]]:
    """Development-calibrated operating points used by the HCAT study."""
    multipliers = {
        "drift": 1.50,
        "illumination": 2.50,
        "calibration": 2.50,
        "blur": 2.50,
    }
    return {
        f"{c}_activated": (ShiftSpec(c, "stress", m),)
        for c, m in multipliers.items()
    }


def extrapolated_regime(factor: float = 1.25) -> Dict[str, Tuple[ShiftSpec, ...]]:
    """Stronger versions of the activated operating points."""
    if factor <= 0:
        raise ValueError("factor must be positive")
    base = {k.replace("_activated", ""): v[0] for k, v in activated_regime().items()}
    return {
        f"{c}_extrapolated": (ShiftSpec(c, "stress", spec.multiplier * factor),)
        for c, spec in base.items()
    }


def composite_regime() -> Dict[str, Tuple[ShiftSpec, ...]]:
    """Two compound conditions: radiometric and optical."""
    a = {k.replace("_activated", ""): v[0] for k, v in activated_regime().items()}
    return {
        "composite_radiometric": (a["drift"], a["calibration"]),
        "composite_optical": (a["illumination"], a["blur"]),
    }


def _make_generator(device: torch.device, seed: int) -> torch.Generator:
    return torch.Generator(device=device).manual_seed(int(seed))


def _smooth_field(
    batch: int,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
    generator: torch.Generator,
    nonnegative: bool,
    coarse_size: int,
) -> torch.Tensor:
    if nonnegative:
        coarse = torch.rand(
            (batch, 1, coarse_size, coarse_size),
            device=device,
            dtype=dtype,
            generator=generator,
        )
    else:
        coarse = 2.0 * torch.rand(
            (batch, 1, coarse_size, coarse_size),
            device=device,
            dtype=dtype,
            generator=generator,
        ) - 1.0

    field = F.interpolate(
        coarse,
        size=(height, width),
        mode="bicubic",
        align_corners=False,
    )
    if nonnegative:
        mn = field.amin(dim=(-2, -1), keepdim=True)
        mx = field.amax(dim=(-2, -1), keepdim=True)
        return (field - mn) / (mx - mn).clamp_min(1e-6)
    scale = field.abs().amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
    return field / scale


def _gaussian_kernel1d(sigma: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if sigma <= 0:
        return torch.ones(1, device=device, dtype=dtype)
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    kernel = torch.exp(-(coords.square()) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def _gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return x
    kernel1d = _gaussian_kernel1d(sigma, x.device, x.dtype)
    kernel2d = torch.outer(kernel1d, kernel1d)
    kernel2d = kernel2d[None, None].repeat(x.shape[1], 1, 1, 1)
    radius = kernel1d.numel() // 2
    padded = F.pad(x, (radius, radius, radius, radius), mode="replicate")
    return F.conv2d(padded, kernel2d, groups=x.shape[1])


class StructuredPairPerturber:
    """Apply structured shifts to a pair of images.

    Parameters
    ----------
    coarse_size:
        Resolution of the random field before bicubic interpolation. The paper
        implementation used low-resolution smooth fields; 8 is the public
        default.
    clip:
        Clip outputs to ``[0,1]``.
    """

    def __init__(self, coarse_size: int = 8, clip: bool = True) -> None:
        if coarse_size < 2:
            raise ValueError("coarse_size must be >= 2")
        self.coarse_size = int(coarse_size)
        self.clip = bool(clip)

    @staticmethod
    def _validate(x: torch.Tensor, name: str) -> None:
        if x.ndim != 4:
            raise ValueError(f"{name} must have shape [B,C,H,W], got {tuple(x.shape)}")
        if not x.is_floating_point():
            raise TypeError(f"{name} must be floating point")

    def apply_single(
        self,
        x: torch.Tensor,
        spec: ShiftSpec,
        *,
        seed: int = 0,
    ) -> torch.Tensor:
        self._validate(x, "x")
        sev = SEVERITIES[spec.severity]
        g = _make_generator(x.device, seed)
        b, c, h, w = x.shape
        y = x.clone()

        if spec.corruption == "drift":
            field = _smooth_field(
                b, h, w, x.device, x.dtype, g, False, self.coarse_size
            )
            channel_scale = 0.7 + 0.3 * torch.rand(
                (b, c, 1, 1), device=x.device, dtype=x.dtype, generator=g
            )
            y = y + sev.drift * spec.multiplier * field * channel_scale

        elif spec.corruption == "illumination":
            field = _smooth_field(
                b, h, w, x.device, x.dtype, g, True, self.coarse_size
            )
            y = y * (1.0 - sev.illumination * spec.multiplier * field)

        elif spec.corruption == "calibration":
            gain = sev.gain * spec.multiplier
            offset = sev.offset * spec.multiplier
            gains = (1.0 - gain) + 2.0 * gain * torch.rand(
                (b, c, 1, 1), device=x.device, dtype=x.dtype, generator=g
            )
            offsets = -offset + 2.0 * offset * torch.rand(
                (b, c, 1, 1), device=x.device, dtype=x.dtype, generator=g
            )
            y = gains * y + offsets

        elif spec.corruption == "blur":
            y = _gaussian_blur(y, sev.blur_sigma * spec.multiplier)

        if self.clip:
            y = y.clamp(0.0, 1.0)
        return y

    def apply_pair(
        self,
        t1: torch.Tensor,
        t2: torch.Tensor,
        specs: Sequence[ShiftSpec] | ShiftSpec,
        *,
        seed: int = 0,
        independent_dates: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply one or more shifts to both dates.

        ``specs`` are applied sequentially. With ``independent_dates=True`` the
        two dates receive independent random fields / calibration draws, while
        using deterministic seeds for repeatable experiments.
        """
        self._validate(t1, "t1")
        self._validate(t2, "t2")
        if t1.shape != t2.shape:
            raise ValueError(f"t1 and t2 must have the same shape, got {t1.shape} vs {t2.shape}")
        if isinstance(specs, ShiftSpec):
            specs = (specs,)
        out1, out2 = t1, t2
        for i, spec in enumerate(specs):
            s1 = int(seed) + 1009 * i + 17
            s2 = int(seed) + 1009 * i + (53 if independent_dates else 17)
            out1 = self.apply_single(out1, spec, seed=s1)
            out2 = self.apply_single(out2, spec, seed=s2)
        return out1, out2
