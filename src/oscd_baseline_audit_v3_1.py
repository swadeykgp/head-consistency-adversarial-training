# -*- coding: utf-8 -*-
"""
Established OSCD models: clean, acquisition-shift, and CropRot audit v3.1
=========================================================================

Purpose
-------
This is the mandatory "Gate 1" audit before robustness fine-tuning.

It loads the three established pretrained checkpoints:

    1. verificationfriendly_EncDec_LiRPA.pth.tar
    2. verificationfriendly_attunet_finetune.pth.tar
    3. FALCONetMHA_LiRPA.pth.tar

and evaluates them without modifying their weights under:

    * clean OSCD;
    * ordinary, activated, extrapolated, and composed acquisition shifts;
    * all six valid CropRot pairs as a preliminary external semantic-shift
      probe.

The historical OSCD evaluation mechanics are preserved:

    * all 13 Sentinel-2 bands per date;
    * original band order and spatial upsampling;
    * whole-date standardisation: (I - mean(I)) / std(I);
    * non-overlapping 128 x 128 padded patch inference;
    * full-scene logit reconstruction followed by argmax;
    * pooled-pixel legacy metrics.

For transparency, scene-macro metrics are saved in addition to the historical
pooled-pixel metrics. The latter are the direct reproduction target.

Important perturbation rule
---------------------------
Acquisition shifts are applied in raw reflectance-like space BEFORE the
historical whole-date standardisation. This avoids applying reflectance-scale
amplitudes directly to already-standardised tensors.

This script performs no training, adaptation, threshold selection, or
checkpoint selection.
"""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
import warnings
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, zoom
from skimage import io
from tqdm.auto import tqdm


# =============================================================================
# 0. Configuration
# =============================================================================

@dataclass
class Config:
    # Explicit overrides may be set when auto-detection is unsuitable.
    oscd_root_override: Optional[str] = None
    croprot_root_override: Optional[str] = None

    # Expected default locations.
    oscd_root_candidates: Tuple[str, ...] = (
        "./OSCD",
        "/content/OSCD",
        "/content/drive/MyDrive/CD_Verify/OSCD",
        "/content/drive/MyDrive/datasets/OSCD",
    )
    croprot_root_candidates: Tuple[str, ...] = (
        "./crop_rotation",
        "/content/crop_rotation",
        "/content/drive/MyDrive/CD_Verify/crop_rotation",
    )
    croprot_zip_candidates: Tuple[str, ...] = (
        "./crop_rotation.zip",
        "/content/crop_rotation.zip",
        "/content/drive/MyDrive/CD_Verify/crop_rotation.zip",
    )
    croprot_extract_root: str = "/content/croprot_established_audit_v3_1"

    output_parent: str = (
        "/content/drive/MyDrive/CD_Verify/"
        "SPAICE_ESTABLISHED_BASELINE_AUDIT_V3_1"
    )

    # Checkpoint search begins in the current working directory.
    checkpoint_search_dirs: Tuple[str, ...] = (
        ".",
        "/content",
        "/content/drive/MyDrive/CD_Verify",
    )

    patch_size: int = 128
    inference_patch_batch: int = 8
    seed: int = 2489
    use_amp: bool = True
    deterministic_torch: bool = True

    # A failed clean gate stops shifted evaluation by default.
    clean_gate_min_f1: float = 0.50
    stop_if_clean_gate_fails: bool = True

    run_oscd: bool = True
    run_croprot: bool = True
    save_prediction_masks: bool = True
    save_qualitative_panels: bool = True

    # Previous development-calibrated multipliers relative to the reference
    # stress settings. These are frozen before this audit.
    activated_drift_scale: float = 1.50
    activated_illumination_scale: float = 2.50
    activated_calibration_scale: float = 2.50
    activated_blur_scale: float = 2.50
    extrapolation_multiplier: float = 1.25

    model_names: Tuple[str, ...] = (
        "encdec",
        "attunet",
        "falconet",
    )


CFG = Config()

DISPLAY_NAME = {
    "encdec": "EncDec-LiRPA",
    "attunet": "AttU-Net",
    "falconet": "FALCONet-MHA",
}

CHECKPOINT_ALIASES: Dict[str, Tuple[str, ...]] = {
    "encdec": (
        "verificationfriendly_EncDec_LiRPA.pth.tar",
        "verificationfriendly_FresUNet.pth.tar",
        "final_net.pth.tar",
    ),
    "attunet": (
        "verificationfriendly_attunet_finetune.pth.tar",
        "verificatiofriendly_attunet_finetune.pth.tar",
    ),
    "falconet": (
        "FALCONetMHA_LiRPA.pth.tar",
        "FALCONetMHA_Balance.pth.tar",
    ),
}

# Exact historical band order.
BAND_ORDER = (
    "B04", "B03", "B02", "B08",
    "B05", "B06", "B07", "B8A",
    "B11", "B12", "B01", "B09", "B10",
)
BAND_SCALE = {
    "B04": 1, "B03": 1, "B02": 1, "B08": 1,
    "B05": 2, "B06": 2, "B07": 2, "B8A": 2,
    "B11": 2, "B12": 2,
    "B01": 6, "B09": 6, "B10": 6,
}

SEVERITY_TABLE: Dict[str, Dict[str, float]] = {
    "mild": {
        "drift": 0.010,
        "illumination": 0.05,
        "gain": 0.020,
        "offset": 0.005,
        "blur_sigma": 0.50,
    },
    "moderate": {
        "drift": 0.025,
        "illumination": 0.10,
        "gain": 0.040,
        "offset": 0.010,
        "blur_sigma": 0.80,
    },
    "stress": {
        "drift": 0.050,
        "illumination": 0.18,
        "gain": 0.080,
        "offset": 0.020,
        "blur_sigma": 1.20,
    },
}

ShiftRecipe = Tuple[Tuple[str, str, float], ...]


# =============================================================================
# 1. General utilities
# =============================================================================

def mount_drive() -> None:
    try:
        from google.colab import drive  # type: ignore
        drive.mount("/content/drive")
    except Exception as exc:
        print(f"[Drive] mount skipped: {exc}")


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    try:
        torch.use_deterministic_algorithms(
            deterministic,
            warn_only=True,
        )
    except Exception:
        pass


def stable_seed(*parts: object) -> int:
    text = "|".join(str(part) for part in parts)
    return int(
        hashlib.sha256(text.encode("utf-8")).hexdigest()[:8],
        16,
    )


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.device):
        return str(value)
    raise TypeError(f"Cannot serialise {type(value)}")


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, default=json_default),
        encoding="utf-8",
    )


def torch_load(path: Path, device: torch.device):
    try:
        return torch.load(
            path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        return torch.load(path, map_location=device)


def create_output_dirs(cfg: Config) -> Dict[str, Path]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = (
        Path(cfg.output_parent)
        / f"established_baseline_audit_{stamp}"
    )
    dirs = {
        "root": root,
        "results": root / "results",
        "predictions": root / "prediction_masks",
        "figures": root / "figures",
        "source": root / "source",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)

    source_target = (
        dirs["source"]
        / "oscd_established_models_baseline_audit_v3_1_executed.py"
    )
    try:
        if "__file__" in globals() and Path(__file__).exists():
            shutil.copy2(Path(__file__), source_target)
        else:
            history = globals().get("In", [])
            matches = [
                str(cell)
                for cell in history
                if isinstance(cell, str)
                and (
                    "Established OSCD models: clean, acquisition-shift, "
                    "and CropRot audit v3.1"
                ) in cell
            ]
            if matches:
                source_target.write_text(
                    matches[-1],
                    encoding="utf-8",
                )
    except Exception as exc:
        source_target.write_text(
            f"# Source snapshot unavailable: {exc}\n",
            encoding="utf-8",
        )
    return dirs


# =============================================================================
# 2. Exact model definitions from the verifier-friendly source
# =============================================================================

class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, padding=1,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=3, padding=1,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, stride=2, padding=1,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=3, padding=1,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class Up(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, padding=1,
            ),
        )
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        if x1.shape[-2:] != x2.shape[-2:]:
            diff_y = x2.size(2) - x1.size(2)
            diff_x = x2.size(3) - x1.size(3)
            x1 = F.pad(
                x1,
                [
                    diff_x // 2,
                    diff_x - diff_x // 2,
                    diff_y // 2,
                    diff_y - diff_y // 2,
                ],
            )
        return self.conv(torch.cat([x2, x1], dim=1))


class OutConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
        )

    def forward(self, x):
        return self.conv(x)


class EncDec_LiRPA(nn.Module):
    def __init__(self, in_channels: int = 26, out_channels: int = 2):
        super().__init__()
        self.inc = DoubleConv(in_channels, 8)
        self.down1 = Down(8, 16)
        self.down2 = Down(16, 32)
        self.down3 = Down(32, 64)
        self.down4 = Down(64, 128)
        self.up1 = Up(128, 64)
        self.up2 = Up(64, 32)
        self.up3 = Up(32, 16)
        self.up4 = Up(16, 8)
        self.outc = OutConv(8, out_channels)

    def forward(self, x1, x2):
        x = torch.cat((x1, x2), dim=1)
        e1 = self.inc(x)
        e2 = self.down1(e1)
        e3 = self.down2(e2)
        e4 = self.down3(e3)
        e5 = self.down4(e4)
        z = self.up1(e5, e4)
        z = self.up2(z, e3)
        z = self.up3(z, e2)
        z = self.up4(z, e1)
        return self.outc(z)


class ConvAttention(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        kernel_size: int = 3,
        reduction_ratio: int = 8,
    ):
        super().__init__()
        reduced_dim = hidden_dim // reduction_ratio
        if reduced_dim < 1:
            raise ValueError(
                "ConvAttention reduced dimension became zero: "
                f"hidden_dim={hidden_dim}, reduction={reduction_ratio}"
            )
        self.depthwise_conv = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size,
            padding=kernel_size // 2,
            groups=hidden_dim,
            bias=False,
        )
        self.q_proj = nn.Conv1d(
            hidden_dim, reduced_dim, 1, bias=False,
        )
        self.k_proj = nn.Conv1d(
            hidden_dim, reduced_dim, 1, bias=False,
        )
        self.v_proj = nn.Conv1d(
            hidden_dim, hidden_dim, 1, bias=False,
        )
        self.score_proj = nn.Conv1d(
            reduced_dim, hidden_dim, 1, bias=False,
        )
        self.out_proj = nn.Conv1d(
            hidden_dim, hidden_dim, 1, bias=False,
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        x_dw = self.depthwise_conv(x)
        q = self.q_proj(x_dw)
        k = self.k_proj(x_dw)
        v = self.v_proj(x_dw)
        attention = self.score_proj(q * k).sigmoid()
        output = self.out_proj(attention * v)
        output = output + x
        return output.transpose(1, 2)


class MultiHeadConvAttention(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 2,
        kernel_size: int = 3,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"{hidden_dim=} must be divisible by {num_heads=}"
            )
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.heads = nn.ModuleList(
            [
                ConvAttention(self.head_dim, kernel_size)
                for _ in range(num_heads)
            ]
        )
        self.out_proj = nn.Linear(
            hidden_dim,
            hidden_dim,
            bias=False,
        )

    def forward(self, x):
        batch, tokens, embed_dim = x.shape
        expected = self.num_heads * self.head_dim
        if embed_dim != expected:
            raise ValueError(
                f"Expected embedding dimension {expected}, got {embed_dim}"
            )
        x = x.view(
            batch, tokens, self.num_heads, self.head_dim
        )
        x = x.permute(2, 0, 1, 3)
        x = torch.stack(
            [
                head(x[index])
                for index, head in enumerate(self.heads)
            ],
            dim=0,
        )
        x = x.permute(1, 2, 0, 3).reshape(
            batch, tokens, embed_dim
        )
        return self.out_proj(x)


class FALCONetMHA_LiRPA(nn.Module):
    def __init__(
        self,
        in_channels: int = 26,
        out_channels: int = 2,
        dropout: float = 0.1,
        reduction: int = 8,
        attention: bool = True,
        num_heads: int = 4,
    ):
        super().__init__()
        self.dropout = dropout
        self.reduction = reduction
        self.attention = attention

        current = 8
        self.inc = DoubleConv(in_channels, current)
        self.down1 = Down(current, current * 2)
        current *= 2

        self.down2 = Down(current, current * 2)
        current *= 2
        if attention:
            self.token_mixer_2 = MultiHeadConvAttention(
                current, num_heads=num_heads
            )

        self.down3 = Down(current, current * 2)
        current *= 2
        if attention:
            self.token_mixer_3 = MultiHeadConvAttention(
                current, num_heads=num_heads
            )

        self.down4 = Down(current, current * 2)
        current *= 2
        if attention:
            self.token_mixer_4 = MultiHeadConvAttention(
                current, num_heads=num_heads
            )

        self.up1 = Up(current, current // 2)
        current //= 2
        self.up2 = Up(current, current // 2)
        current //= 2
        self.up3 = Up(current, current // 2)
        current //= 2
        self.up4 = Up(current, current // 2)
        current //= 2
        self.outc = OutConv(current, out_channels)

    @staticmethod
    def _mix_spatial(x, mixer):
        batch, channels, height, width = x.shape
        tokens = x.view(
            batch, channels, height * width
        ).transpose(1, 2)
        tokens = mixer(tokens)
        return tokens.transpose(1, 2).view(
            batch, channels, height, width
        )

    def forward(self, x1, x2):
        x = torch.cat((x1, x2), dim=1)
        e1 = self.inc(x)
        e2 = self.down1(e1)
        e3 = self.down2(e2)
        if self.attention:
            e3 = self._mix_spatial(e3, self.token_mixer_2)
        e4 = self.down3(e3)
        if self.attention:
            e4 = self._mix_spatial(e4, self.token_mixer_3)
        e5 = self.down4(e4)
        if self.attention:
            e5 = self._mix_spatial(e5, self.token_mixer_4)
        z = self.up1(e5, e4)
        z = self.up2(z, e3)
        z = self.up3(z, e2)
        z = self.up4(z, e1)
        return self.outc(z)


class conv_block(nn.Module):
    def __init__(self, ch_in: int, ch_out: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(
                ch_in, ch_out,
                kernel_size=3, stride=1, padding=1, bias=True,
            ),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                ch_out, ch_out,
                kernel_size=3, stride=1, padding=1, bias=True,
            ),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class up_conv(nn.Module):
    def __init__(self, ch_in: int, ch_out: int):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(
                ch_in, ch_out,
                kernel_size=3, stride=1, padding=1, bias=True,
            ),
            nn.BatchNorm2d(ch_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.up(x)


class Attention_block(nn.Module):
    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.W_g = nn.Sequential(
            nn.Conv2d(
                F_g, F_int,
                kernel_size=1, stride=1, padding=0, bias=True,
            ),
            nn.BatchNorm2d(F_int),
        )
        self.W_x = nn.Sequential(
            nn.Conv2d(
                F_l, F_int,
                kernel_size=1, stride=1, padding=0, bias=True,
            ),
            nn.BatchNorm2d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(
                F_int, 1,
                kernel_size=1, stride=1, padding=0, bias=True,
            ),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        psi = self.relu(self.W_g(g) + self.W_x(x))
        psi = self.psi(psi)
        return x * psi


class AttU_Net(nn.Module):
    def __init__(self, img_ch: int = 26, output_ch: int = 2):
        super().__init__()
        self.Maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.Conv1 = conv_block(img_ch, 64)
        self.Conv2 = conv_block(64, 128)
        self.Conv3 = conv_block(128, 256)
        self.Conv4 = conv_block(256, 512)
        self.Conv5 = conv_block(512, 1024)

        self.Up5 = up_conv(1024, 512)
        self.Att5 = Attention_block(512, 512, 256)
        self.Up_conv5 = conv_block(1024, 512)

        self.Up4 = up_conv(512, 256)
        self.Att4 = Attention_block(256, 256, 128)
        self.Up_conv4 = conv_block(512, 256)

        self.Up3 = up_conv(256, 128)
        self.Att3 = Attention_block(128, 128, 64)
        self.Up_conv3 = conv_block(256, 128)

        self.Up2 = up_conv(128, 64)
        self.Att2 = Attention_block(64, 64, 32)
        self.Up_conv2 = conv_block(128, 64)

        self.Conv_1x1 = nn.Conv2d(
            64, output_ch,
            kernel_size=1, stride=1, padding=0,
        )
        self.sm = nn.Identity()

    def forward(self, x1, x2):
        x = torch.cat((x1, x2), dim=1)

        e1 = self.Conv1(x)
        e2 = self.Conv2(self.Maxpool(e1))
        e3 = self.Conv3(self.Maxpool(e2))
        e4 = self.Conv4(self.Maxpool(e3))
        e5 = self.Conv5(self.Maxpool(e4))

        d5 = self.Up5(e5)
        e4 = self.Att5(g=d5, x=e4)
        d5 = self.Up_conv5(torch.cat((e4, d5), dim=1))

        d4 = self.Up4(d5)
        e3 = self.Att4(g=d4, x=e3)
        d4 = self.Up_conv4(torch.cat((e3, d4), dim=1))

        d3 = self.Up3(d4)
        e2 = self.Att3(g=d3, x=e2)
        d3 = self.Up_conv3(torch.cat((e2, d3), dim=1))

        d2 = self.Up2(d3)
        e1 = self.Att2(g=d2, x=e1)
        d2 = self.Up_conv2(torch.cat((e1, d2), dim=1))

        return self.sm(self.Conv_1x1(d2))


def build_model(model_name: str) -> nn.Module:
    if model_name == "encdec":
        return EncDec_LiRPA(26, 2)
    if model_name == "attunet":
        return AttU_Net(26, 2)
    if model_name == "falconet":
        return FALCONetMHA_LiRPA(
            26, 2,
            dropout=0.1,
            reduction=8,
            attention=True,
            num_heads=4,
        )
    raise ValueError(f"Unknown model: {model_name}")


# =============================================================================
# 3. Strict checkpoint discovery and loading
# =============================================================================

def checkpoint_search_roots(cfg: Config) -> List[Path]:
    roots = []
    for value in cfg.checkpoint_search_dirs:
        path = Path(value)
        if path.exists():
            roots.append(path)
    return roots


def find_checkpoint(model_name: str, cfg: Config) -> Path:
    aliases = CHECKPOINT_ALIASES[model_name]
    roots = checkpoint_search_roots(cfg)

    # First try direct children, which is the stated expected layout.
    for root in roots:
        for alias in aliases:
            candidate = root / alias
            if candidate.exists():
                return candidate

    # Then perform a bounded recursive search in the supplied roots.
    matches = []
    for root in roots:
        for alias in aliases:
            try:
                matches.extend(root.glob(f"**/{alias}"))
            except Exception:
                continue
    unique = sorted(
        {path.resolve() for path in matches},
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not unique:
        raise FileNotFoundError(
            f"No checkpoint found for {model_name}. "
            f"Expected one of {aliases} under {roots}."
        )
    if len(unique) > 1:
        print(
            f"[checkpoint] multiple candidates for {model_name}; "
            f"using newest: {unique[0]}"
        )
        for path in unique:
            print("   ", path)
    return unique[0]


def extract_state_dict(payload) -> Mapping[str, torch.Tensor]:
    if isinstance(payload, Mapping):
        tensor_values = [
            value
            for value in payload.values()
            if torch.is_tensor(value)
        ]
        if tensor_values and len(tensor_values) == len(payload):
            return payload  # plain state_dict

        for key in (
            "state_dict",
            "model_state",
            "model_state_dict",
            "model",
            "net",
        ):
            candidate = payload.get(key)
            if isinstance(candidate, Mapping):
                return candidate
    raise TypeError(
        "Checkpoint does not contain a recognisable state dictionary."
    )


def strip_common_prefixes(
    state_dict: Mapping[str, torch.Tensor],
) -> Dict[str, torch.Tensor]:
    prefixes = ("module.", "model.", "net.")
    result = dict(state_dict)
    changed = True
    while changed and result:
        changed = False
        for prefix in prefixes:
            if all(key.startswith(prefix) for key in result):
                result = {
                    key[len(prefix):]: value
                    for key, value in result.items()
                }
                changed = True
    return result


def load_model_strict(
    model_name: str,
    checkpoint: Path,
    device: torch.device,
) -> Tuple[nn.Module, Dict[str, object]]:
    model = build_model(model_name)
    payload = torch_load(checkpoint, device)
    state_dict = strip_common_prefixes(
        extract_state_dict(payload)
    )

    model_keys = set(model.state_dict())
    checkpoint_keys = set(state_dict)
    missing = sorted(model_keys - checkpoint_keys)
    unexpected = sorted(checkpoint_keys - model_keys)
    shape_mismatches = []
    for key in sorted(model_keys & checkpoint_keys):
        expected = tuple(model.state_dict()[key].shape)
        received = tuple(state_dict[key].shape)
        if expected != received:
            shape_mismatches.append(
                {
                    "key": key,
                    "expected": expected,
                    "received": received,
                }
            )

    if missing or unexpected or shape_mismatches:
        diagnostic = {
            "model": model_name,
            "checkpoint": str(checkpoint),
            "missing_keys": missing,
            "unexpected_keys": unexpected,
            "shape_mismatches": shape_mismatches,
        }
        raise RuntimeError(
            "Strict checkpoint audit failed:\n"
            + json.dumps(
                diagnostic,
                indent=2,
                default=json_default,
            )
        )

    model.load_state_dict(state_dict, strict=True)
    model = model.to(device).eval()
    audit = {
        "model": model_name,
        "display_name": DISPLAY_NAME[model_name],
        "checkpoint": str(checkpoint),
        "strict_load": True,
        "parameters": int(
            sum(parameter.numel() for parameter in model.parameters())
        ),
        "trainable_parameters": int(
            sum(
                parameter.numel()
                for parameter in model.parameters()
                if parameter.requires_grad
            )
        ),
        "checkpoint_top_level_type": type(payload).__name__,
        "checkpoint_tensor_count": len(state_dict),
    }
    return model, audit


# =============================================================================
# 4. Dataset resolution and historical Sentinel-2 loading
# =============================================================================

def parse_scene_list(path: Path) -> List[str]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []

    tokens = [
        token.strip().strip("'\"")
        for token in re.split(r"[\n,\r]+", text)
        if token.strip()
    ]
    # pandas-generated files occasionally include an unnamed index marker.
    tokens = [
        token
        for token in tokens
        if not token.lower().startswith("unnamed:")
    ]
    return list(dict.fromkeys(tokens))


def is_oscd_root(path: Path) -> bool:
    return (
        path.exists()
        and (path / "train.txt").exists()
        and (path / "test.txt").exists()
    )


def resolve_oscd_root(cfg: Config) -> Path:
    if cfg.oscd_root_override:
        root = Path(cfg.oscd_root_override)
        if not is_oscd_root(root):
            raise FileNotFoundError(
                f"Invalid OSCD root override: {root}"
            )
        return root

    for value in cfg.oscd_root_candidates:
        root = Path(value)
        if is_oscd_root(root):
            return root
    raise FileNotFoundError(
        "Could not locate OSCD. Set CFG.oscd_root_override. "
        f"Checked: {cfg.oscd_root_candidates}"
    )


def contains_croprot_lists(path: Path) -> bool:
    return (
        (path / "all.txt").exists()
        or (
            (path / "train.txt").exists()
            and (path / "test.txt").exists()
        )
    )


def resolve_croprot_root(cfg: Config) -> Path:
    if cfg.croprot_root_override:
        root = Path(cfg.croprot_root_override)
        if not contains_croprot_lists(root):
            raise FileNotFoundError(
                f"Invalid CropRot root override: {root}"
            )
        return root

    for value in cfg.croprot_root_candidates:
        root = Path(value)
        if contains_croprot_lists(root):
            return root
        nested = root / "crop_rotation"
        if contains_croprot_lists(nested):
            return nested

    zip_path = None
    for value in cfg.croprot_zip_candidates:
        candidate = Path(value)
        if candidate.exists():
            zip_path = candidate
            break
    if zip_path is None:
        raise FileNotFoundError(
            "Could not locate CropRot directory or ZIP. "
            "Set CFG.croprot_root_override."
        )

    extract = Path(cfg.croprot_extract_root)
    marker = extract / ".complete"
    if not marker.exists():
        if extract.exists():
            shutil.rmtree(extract)
        extract.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as archive:
            bad = archive.testzip()
            if bad is not None:
                raise RuntimeError(f"Bad CropRot ZIP member: {bad}")
            archive.extractall(extract)
        marker.write_text("complete\n", encoding="utf-8")

    if contains_croprot_lists(extract):
        return extract
    nested = extract / "crop_rotation"
    if contains_croprot_lists(nested):
        return nested
    raise RuntimeError(
        f"Extracted CropRot ZIP has no dataset lists under {extract}"
    )


def resolve_scene_names(
    root: Path,
    dataset: str,
) -> List[str]:
    if dataset == "oscd":
        scenes = parse_scene_list(root / "test.txt")
    elif dataset == "croprot":
        all_path = root / "all.txt"
        if all_path.exists():
            scenes = parse_scene_list(all_path)
        else:
            scenes = list(
                dict.fromkeys(
                    parse_scene_list(root / "train.txt")
                    + parse_scene_list(root / "test.txt")
                )
            )
        scenes = [
            scene
            for scene in scenes
            if "occitanie" not in scene.lower()
        ]
        if len(scenes) != 6:
            raise RuntimeError(
                f"Expected six valid CropRot pairs, found {len(scenes)}: "
                f"{scenes}"
            )
    else:
        raise ValueError(dataset)

    missing = [
        scene
        for scene in scenes
        if not (root / scene).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing {dataset} scene directories: {missing}"
        )
    return scenes


def adjust_shape(array: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    array = array[:shape[0], :shape[1]]
    pad_h = max(0, shape[0] - array.shape[0])
    pad_w = max(0, shape[1] - array.shape[1])
    return np.pad(
        array,
        ((0, pad_h), (0, pad_w)),
        mode="edge",
    )


def find_band_file(folder: Path, band: str) -> Path:
    candidates = sorted(
        [
            path
            for path in folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in {".tif", ".tiff"}
            and re.search(
                rf"{re.escape(band)}(?:\.tif|\.tiff)$",
                path.name,
                flags=re.IGNORECASE,
            )
        ]
    )
    if not candidates:
        # More permissive fallback for names with a suffix after the band.
        candidates = sorted(
            [
                path
                for path in folder.iterdir()
                if path.is_file()
                and path.suffix.lower() in {".tif", ".tiff"}
                and band.lower() in path.stem.lower()
            ]
        )
    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected exactly one {band} file in {folder}, "
            f"found {len(candidates)}: {candidates}"
        )
    return candidates[0]


def read_all_bands_raw(folder: Path) -> np.ndarray:
    reference = np.asarray(
        io.imread(find_band_file(folder, "B04"))
    )
    shape = reference.shape[:2]

    bands = []
    for band in BAND_ORDER:
        array = np.asarray(
            io.imread(find_band_file(folder, band))
        ).astype(np.float32)
        factor = BAND_SCALE[band]
        if factor != 1:
            array = zoom(array, factor, order=3)
        array = adjust_shape(array, shape)
        bands.append(array)
    return np.stack(bands, axis=2).astype(np.float32)


def read_scene_raw(
    scene_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    t1 = read_all_bands_raw(scene_dir / "imgs_1")
    t2 = read_all_bands_raw(scene_dir / "imgs_2")
    mask = np.asarray(
        io.imread(scene_dir / "cm" / "cm.png", as_gray=True)
    ) != 0

    # Match the historical handling of a smaller second date.
    if t2.shape[:2] != t1.shape[:2]:
        pad_h = t1.shape[0] - t2.shape[0]
        pad_w = t1.shape[1] - t2.shape[1]
        if pad_h < 0 or pad_w < 0:
            t2 = t2[:t1.shape[0], :t1.shape[1]]
            pad_h = max(0, t1.shape[0] - t2.shape[0])
            pad_w = max(0, t1.shape[1] - t2.shape[1])
        t2 = np.pad(
            t2,
            ((0, pad_h), (0, pad_w), (0, 0)),
            mode="edge",
        )

    h = min(t1.shape[0], t2.shape[0], mask.shape[0])
    w = min(t1.shape[1], t2.shape[1], mask.shape[1])
    return (
        t1[:h, :w],
        t2[:h, :w],
        mask[:h, :w].astype(np.uint8),
    )


def whole_date_standardise(array: np.ndarray) -> np.ndarray:
    array = array.astype(np.float32)
    mean = float(array.mean())
    std = float(array.std())
    if not np.isfinite(std) or std < 1e-8:
        raise RuntimeError(
            f"Cannot standardise date: mean={mean}, std={std}"
        )
    return ((array - mean) / std).astype(np.float32)


def raw_to_reflectance_like(array: np.ndarray) -> np.ndarray:
    # Linear scaling does not alter the subsequent clean standardisation.
    maximum = float(np.nanmax(array))
    if maximum > 2.0:
        return array.astype(np.float32) / 10000.0
    return array.astype(np.float32)


# =============================================================================
# 5. Acquisition-shift recipes in pre-normalisation space
# =============================================================================

def challenge_scale(cfg: Config, corruption: str) -> float:
    return float(
        getattr(cfg, f"activated_{corruption}_scale")
    )


def ordinary_conditions() -> List[Tuple[str, str, ShiftRecipe]]:
    rows = []
    for severity in ("mild", "moderate"):
        for corruption in (
            "drift", "illumination", "calibration", "blur"
        ):
            rows.append(
                (
                    f"{corruption}_{severity}",
                    "ordinary",
                    ((corruption, severity, 1.0),),
                )
            )
    return rows


def activated_conditions(cfg: Config) -> List[Tuple[str, str, ShiftRecipe]]:
    return [
        (
            f"{corruption}_activated",
            "activated",
            (
                (
                    corruption,
                    "stress",
                    challenge_scale(cfg, corruption),
                ),
            ),
        )
        for corruption in (
            "drift", "illumination", "calibration", "blur"
        )
    ]


def extrapolated_conditions(
    cfg: Config,
) -> List[Tuple[str, str, ShiftRecipe]]:
    return [
        (
            f"{corruption}_extrapolated",
            "extrapolated",
            (
                (
                    corruption,
                    "stress",
                    challenge_scale(cfg, corruption)
                    * cfg.extrapolation_multiplier,
                ),
            ),
        )
        for corruption in (
            "drift", "illumination", "calibration", "blur"
        )
    ]


def composite_conditions(cfg: Config) -> List[Tuple[str, str, ShiftRecipe]]:
    return [
        (
            "composite_radiometric",
            "composite",
            (
                (
                    "drift",
                    "stress",
                    challenge_scale(cfg, "drift"),
                ),
                (
                    "calibration",
                    "stress",
                    challenge_scale(cfg, "calibration"),
                ),
            ),
        ),
        (
            "composite_optical",
            "composite",
            (
                (
                    "illumination",
                    "stress",
                    challenge_scale(cfg, "illumination"),
                ),
                (
                    "blur",
                    "stress",
                    challenge_scale(cfg, "blur"),
                ),
            ),
        ),
    ]


def full_oscd_condition_matrix(
    cfg: Config,
) -> List[Tuple[str, str, ShiftRecipe]]:
    return (
        [("clean", "clean", ())]
        + ordinary_conditions()
        + activated_conditions(cfg)
        + extrapolated_conditions(cfg)
        + composite_conditions(cfg)
    )


def resize_field(
    coarse: np.ndarray,
    height: int,
    width: int,
) -> np.ndarray:
    factors = (
        1.0,
        height / coarse.shape[1],
        width / coarse.shape[2],
    )
    field = zoom(
        coarse,
        factors,
        order=3,
    )
    return field[:, :height, :width]


def apply_single_shift(
    image: np.ndarray,
    corruption: str,
    severity: str,
    multiplier: float,
    rng: np.random.Generator,
) -> np.ndarray:
    parameters = SEVERITY_TABLE[severity]
    x = image.astype(np.float32).copy()
    height, width, channels = x.shape

    if corruption == "drift":
        coarse = rng.uniform(
            -1.0,
            1.0,
            size=(1, 8, 8),
        ).astype(np.float32)
        field = resize_field(coarse, height, width)[0]
        field /= max(float(np.max(np.abs(field))), 1e-6)
        channel_scale = rng.uniform(
            0.7,
            1.0,
            size=(1, 1, channels),
        ).astype(np.float32)
        x = (
            x
            + parameters["drift"]
            * float(multiplier)
            * field[..., None]
            * channel_scale
        )

    elif corruption == "illumination":
        coarse = rng.uniform(
            0.0,
            1.0,
            size=(1, 8, 8),
        ).astype(np.float32)
        field = resize_field(coarse, height, width)[0]
        field -= float(field.min())
        field /= max(float(field.max()), 1e-6)
        x = x * (
            1.0
            - parameters["illumination"]
            * float(multiplier)
            * field[..., None]
        )

    elif corruption == "calibration":
        gain = (
            parameters["gain"]
            * float(multiplier)
        )
        offset = (
            parameters["offset"]
            * float(multiplier)
        )
        gains = rng.uniform(
            1.0 - gain,
            1.0 + gain,
            size=(1, 1, channels),
        ).astype(np.float32)
        offsets = rng.uniform(
            -offset,
            offset,
            size=(1, 1, channels),
        ).astype(np.float32)
        x = gains * x + offsets

    elif corruption == "blur":
        sigma = (
            parameters["blur_sigma"]
            * float(multiplier)
        )
        x = gaussian_filter(
            x,
            sigma=(sigma, sigma, 0.0),
            mode="nearest",
        ).astype(np.float32)

    else:
        raise ValueError(f"Unknown corruption: {corruption}")

    return np.clip(x, 0.0, 1.0).astype(np.float32)


def apply_recipe_to_pair(
    t1_raw: np.ndarray,
    t2_raw: np.ndarray,
    recipe: ShiftRecipe,
    dataset: str,
    scene: str,
    condition: str,
    cfg: Config,
) -> Tuple[np.ndarray, np.ndarray]:
    if not recipe:
        return (
            whole_date_standardise(t1_raw),
            whole_date_standardise(t2_raw),
        )

    t1 = raw_to_reflectance_like(t1_raw)
    t2 = raw_to_reflectance_like(t2_raw)

    for step, (corruption, severity, multiplier) in enumerate(recipe):
        rng_t1 = np.random.default_rng(
            stable_seed(
                cfg.seed, dataset, scene, condition,
                step, "t1", corruption, severity, multiplier,
            )
        )
        rng_t2 = np.random.default_rng(
            stable_seed(
                cfg.seed, dataset, scene, condition,
                step, "t2", corruption, severity, multiplier,
            )
        )
        t1 = apply_single_shift(
            t1, corruption, severity, multiplier, rng_t1
        )
        t2 = apply_single_shift(
            t2, corruption, severity, multiplier, rng_t2
        )

    return (
        whole_date_standardise(t1),
        whole_date_standardise(t2),
    )


# =============================================================================
# 6. Historical padded 128-patch inference and metrics
# =============================================================================

def pad_chw_to_multiple(
    tensor: torch.Tensor,
    multiple: int,
) -> Tuple[torch.Tensor, int, int]:
    if tensor.ndim != 3:
        raise ValueError(
            f"Expected [C,H,W], got {tuple(tensor.shape)}"
        )
    _, height, width = tensor.shape
    pad_h = (multiple - height % multiple) % multiple
    pad_w = (multiple - width % multiple) % multiple
    padded = F.pad(
        tensor,
        (0, pad_w, 0, pad_h),
        mode="constant",
        value=0.0,
    )
    return padded, height, width


def extract_nonoverlap_patches(
    tensor: torch.Tensor,
    patch_size: int,
) -> Tuple[torch.Tensor, int, int]:
    channels, height, width = tensor.shape
    if height % patch_size or width % patch_size:
        raise ValueError(
            "Tensor must be padded to a patch-size multiple."
        )
    patches = (
        tensor.unsqueeze(0)
        .unfold(2, patch_size, patch_size)
        .unfold(3, patch_size, patch_size)
    )
    rows = height // patch_size
    cols = width // patch_size
    patches = (
        patches.permute(0, 2, 3, 1, 4, 5)
        .contiguous()
        .view(rows * cols, channels, patch_size, patch_size)
    )
    return patches, rows, cols


def reconstruct_logits(
    patches: torch.Tensor,
    rows: int,
    cols: int,
    patch_size: int,
) -> torch.Tensor:
    if patches.shape[0] != rows * cols:
        raise ValueError(
            f"Expected {rows * cols} patches, got {patches.shape[0]}"
        )
    channels = patches.shape[1]
    output = (
        patches.view(
            rows, cols, channels, patch_size, patch_size
        )
        .permute(2, 0, 3, 1, 4)
        .contiguous()
        .view(
            channels,
            rows * patch_size,
            cols * patch_size,
        )
    )
    return output


@torch.no_grad()
def predict_scene(
    model: nn.Module,
    t1_hwc: np.ndarray,
    t2_hwc: np.ndarray,
    cfg: Config,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    t1 = torch.from_numpy(
        t1_hwc.transpose(2, 0, 1)
    ).float()
    t2 = torch.from_numpy(
        t2_hwc.transpose(2, 0, 1)
    ).float()

    t1, original_h, original_w = pad_chw_to_multiple(
        t1, cfg.patch_size
    )
    t2, h2, w2 = pad_chw_to_multiple(
        t2, cfg.patch_size
    )
    if (h2, w2) != (original_h, original_w):
        raise RuntimeError("Temporal dimensions differ after loading.")

    p1, rows, cols = extract_nonoverlap_patches(
        t1, cfg.patch_size
    )
    p2, rows2, cols2 = extract_nonoverlap_patches(
        t2, cfg.patch_size
    )
    if (rows2, cols2) != (rows, cols):
        raise RuntimeError("Temporal patch grids differ.")

    output_chunks = []
    amp_enabled = bool(
        cfg.use_amp and device.type == "cuda"
    )
    for start in range(
        0, len(p1), cfg.inference_patch_batch
    ):
        end = min(
            start + cfg.inference_patch_batch,
            len(p1),
        )
        batch1 = p1[start:end].to(
            device,
            non_blocking=True,
        )
        batch2 = p2[start:end].to(
            device,
            non_blocking=True,
        )
        if device.type == "cuda":
            with torch.amp.autocast(
                device_type="cuda",
                enabled=amp_enabled,
            ):
                logits = model(batch1, batch2)
        else:
            logits = model(batch1, batch2)
        output_chunks.append(
            logits.float().cpu()
        )

    patch_logits = torch.cat(
        output_chunks,
        dim=0,
    )
    full_logits = reconstruct_logits(
        patch_logits,
        rows,
        cols,
        cfg.patch_size,
    )[:, :original_h, :original_w]
    prediction = full_logits.argmax(
        dim=0
    ).numpy().astype(np.uint8)
    probability = torch.softmax(
        full_logits,
        dim=0,
    )[1].numpy().astype(np.float32)
    return probability, prediction


def confusion_counts(
    target: np.ndarray,
    prediction: np.ndarray,
) -> Tuple[int, int, int, int]:
    target = target.astype(bool)
    prediction = prediction.astype(bool)
    tp = int(np.logical_and(target, prediction).sum())
    tn = int(
        np.logical_and(~target, ~prediction).sum()
    )
    fp = int(
        np.logical_and(~target, prediction).sum()
    )
    fn = int(
        np.logical_and(target, ~prediction).sum()
    )
    return tp, tn, fp, fn


def metrics_from_counts(
    tp: int,
    tn: int,
    fp: int,
    fn: int,
) -> Dict[str, float]:
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    f1 = (
        2.0 * precision * recall
        / max(precision + recall, 1e-12)
    )
    iou = tp / max(tp + fp + fn, 1)
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / max(total, 1)
    balanced = 0.5 * (recall + specificity)
    expected = (
        (tp + fp) * (tp + fn)
        + (tn + fp) * (tn + fn)
    ) / max(total * total, 1)
    kappa = (
        (accuracy - expected)
        / max(1.0 - expected, 1e-12)
    )
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "kappa": float(kappa),
        "iou": float(iou),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced),
        "specificity": float(specificity),
    }


def save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(
        mask.astype(np.uint8) * 255
    ).save(path)


# =============================================================================
# 7. Dataset/model evaluation
# =============================================================================

def evaluate_condition(
    model_name: str,
    model: nn.Module,
    dataset: str,
    root: Path,
    scenes: Sequence[str],
    condition: str,
    regime: str,
    recipe: ShiftRecipe,
    cfg: Config,
    dirs: Mapping[str, Path],
    device: torch.device,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    rows = []
    pooled_tp = pooled_tn = pooled_fp = pooled_fn = 0

    iterator = tqdm(
        scenes,
        desc=(
            f"{DISPLAY_NAME[model_name]} | "
            f"{dataset} | {condition}"
        ),
    )
    for scene in iterator:
        t1_raw, t2_raw, mask = read_scene_raw(
            root / scene
        )
        t1, t2 = apply_recipe_to_pair(
            t1_raw,
            t2_raw,
            recipe,
            dataset,
            scene,
            condition,
            cfg,
        )
        probability, prediction = predict_scene(
            model,
            t1,
            t2,
            cfg,
            device,
        )
        tp, tn, fp, fn = confusion_counts(
            mask,
            prediction,
        )
        metrics = metrics_from_counts(
            tp, tn, fp, fn
        )
        rows.append(
            {
                "model": model_name,
                "display_name": DISPLAY_NAME[model_name],
                "dataset": dataset,
                "scene": scene,
                "condition": condition,
                "regime": regime,
                "tp": tp,
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "true_change_fraction": float(mask.mean()),
                "pred_change_fraction": float(prediction.mean()),
                **metrics,
            }
        )
        pooled_tp += tp
        pooled_tn += tn
        pooled_fp += fp
        pooled_fn += fn

        if cfg.save_prediction_masks and (
            condition == "clean"
            or condition in {
                "composite_radiometric",
                "composite_optical",
            }
        ):
            save_mask(
                prediction,
                dirs["predictions"]
                / dataset
                / model_name
                / condition
                / f"{scene}_prediction.png",
            )
            ground_truth_path = (
                dirs["predictions"]
                / dataset
                / "ground_truth"
                / f"{scene}_ground_truth.png"
            )
            if not ground_truth_path.exists():
                save_mask(mask, ground_truth_path)

    scene_df = pd.DataFrame(rows)
    pooled_metrics = metrics_from_counts(
        pooled_tp,
        pooled_tn,
        pooled_fp,
        pooled_fn,
    )
    summary = {
        "model": model_name,
        "display_name": DISPLAY_NAME[model_name],
        "dataset": dataset,
        "condition": condition,
        "regime": regime,
        "n_scenes": len(scene_df),
        # Historical pooled-pixel result.
        **{
            f"pooled_{key}": value
            for key, value in pooled_metrics.items()
        },
        "pooled_tp": pooled_tp,
        "pooled_tn": pooled_tn,
        "pooled_fp": pooled_fp,
        "pooled_fn": pooled_fn,
        # Additional scene-macro report.
        **{
            f"macro_{metric}": float(
                scene_df[metric].mean()
            )
            for metric in (
                "precision",
                "recall",
                "f1",
                "kappa",
                "iou",
                "balanced_accuracy",
            )
        },
    }
    return scene_df, summary


def evaluate_dataset(
    model_name: str,
    model: nn.Module,
    dataset: str,
    root: Path,
    scenes: Sequence[str],
    conditions: Sequence[
        Tuple[str, str, ShiftRecipe]
    ],
    cfg: Config,
    dirs: Mapping[str, Path],
    device: torch.device,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    scene_frames = []
    summaries = []
    for condition, regime, recipe in conditions:
        scene_df, summary = evaluate_condition(
            model_name,
            model,
            dataset,
            root,
            scenes,
            condition,
            regime,
            recipe,
            cfg,
            dirs,
            device,
        )
        scene_frames.append(scene_df)
        summaries.append(summary)
    return (
        pd.concat(scene_frames, ignore_index=True),
        pd.DataFrame(summaries),
    )


def clean_gate(
    summary_df: pd.DataFrame,
    model_name: str,
    cfg: Config,
) -> Dict[str, object]:
    row = summary_df[
        (summary_df["dataset"] == "oscd")
        & (summary_df["condition"] == "clean")
        & (summary_df["model"] == model_name)
    ]
    if len(row) != 1:
        raise RuntimeError(
            f"Cannot resolve unique clean row for {model_name}"
        )
    pooled_f1 = float(
        row.iloc[0]["pooled_f1"]
    )
    passed = pooled_f1 >= cfg.clean_gate_min_f1
    result = {
        "model": model_name,
        "display_name": DISPLAY_NAME[model_name],
        "pooled_clean_f1": pooled_f1,
        "required_minimum": cfg.clean_gate_min_f1,
        "passed": passed,
    }
    print(
        f"[clean gate] {DISPLAY_NAME[model_name]}: "
        f"pooled F1={pooled_f1:.6f} | "
        f"minimum={cfg.clean_gate_min_f1:.3f} | "
        f"{'PASS' if passed else 'FAIL'}"
    )
    return result


# =============================================================================
# 8. Aggregation and figures
# =============================================================================

def aggregate_regimes(
    scene_df: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    metrics = (
        "precision",
        "recall",
        "f1",
        "kappa",
        "iou",
        "balanced_accuracy",
    )
    for (
        model,
        display_name,
        dataset,
        regime,
    ), group in scene_df.groupby(
        [
            "model",
            "display_name",
            "dataset",
            "regime",
        ],
        sort=False,
    ):
        row = {
            "model": model,
            "display_name": display_name,
            "dataset": dataset,
            "regime": regime,
            "n_scene_conditions": len(group),
        }
        for metric in metrics:
            row[f"macro_{metric}"] = float(
                group[metric].mean()
            )
        # Pooled confusion over every scene-condition row.
        tp = int(group["tp"].sum())
        tn = int(group["tn"].sum())
        fp = int(group["fp"].sum())
        fn = int(group["fn"].sum())
        pooled = metrics_from_counts(
            tp, tn, fp, fn
        )
        row.update(
            {
                f"pooled_{key}": value
                for key, value in pooled.items()
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def build_paper_ready_tables(
    condition_summary: pd.DataFrame,
    regime_summary: pd.DataFrame,
    dirs: Mapping[str, Path],
) -> None:
    # One row per architecture using historical pooled metrics.
    rows = []
    for model in CFG.model_names:
        clean = condition_summary[
            (condition_summary["model"] == model)
            & (condition_summary["dataset"] == "oscd")
            & (condition_summary["condition"] == "clean")
        ].iloc[0]

        activated = regime_summary[
            (regime_summary["model"] == model)
            & (regime_summary["dataset"] == "oscd")
            & (regime_summary["regime"] == "activated")
        ].iloc[0]

        crop = condition_summary[
            (condition_summary["model"] == model)
            & (condition_summary["dataset"] == "croprot")
            & (condition_summary["condition"] == "clean")
        ]
        if crop.empty:
            crop_values = {
                "crop_P": np.nan,
                "crop_R": np.nan,
                "crop_F1": np.nan,
                "crop_K": np.nan,
            }
        else:
            crop = crop.iloc[0]
            crop_values = {
                "crop_P": crop["pooled_precision"],
                "crop_R": crop["pooled_recall"],
                "crop_F1": crop["pooled_f1"],
                "crop_K": crop["pooled_kappa"],
            }

        rows.append(
            {
                "model": model,
                "display_name": DISPLAY_NAME[model],
                "clean_P": clean["pooled_precision"],
                "clean_R": clean["pooled_recall"],
                "clean_F1": clean["pooled_f1"],
                "clean_K": clean["pooled_kappa"],
                "activated_P": activated["pooled_precision"],
                "activated_R": activated["pooled_recall"],
                "activated_F1": activated["pooled_f1"],
                "activated_K": activated["pooled_kappa"],
                **crop_values,
            }
        )

    main = pd.DataFrame(rows)
    main.to_csv(
        dirs["results"]
        / "established_vanilla_main_table_values_pooled.csv",
        index=False,
    )

    latex_rows = []
    for _, row in main.iterrows():
        latex_rows.append(
            (
                f"{row['display_name']} "
                f"& {row['clean_P']:.3f} "
                f"& {row['clean_R']:.3f} "
                f"& {row['clean_F1']:.3f} "
                f"& {row['clean_K']:.3f} "
                f"& {row['activated_P']:.3f} "
                f"& {row['activated_R']:.3f} "
                f"& {row['activated_F1']:.3f} "
                f"& {row['activated_K']:.3f} "
                f"& {row['crop_P']:.3f} "
                f"& {row['crop_R']:.3f} "
                f"& {row['crop_F1']:.3f} "
                f"& {row['crop_K']:.3f} \\\\"
            )
        )
    (
        dirs["results"]
        / "established_vanilla_main_table_latex_rows.txt"
    ).write_text(
        "\n".join(latex_rows) + "\n",
        encoding="utf-8",
    )

    severity_rows = []
    for model in CFG.model_names:
        subset = regime_summary[
            (regime_summary["model"] == model)
            & (regime_summary["dataset"] == "oscd")
        ].set_index("regime")
        severity_rows.append(
            {
                "model": model,
                "display_name": DISPLAY_NAME[model],
                "clean": subset.loc["clean", "pooled_f1"],
                "ordinary": subset.loc["ordinary", "pooled_f1"],
                "activated": subset.loc["activated", "pooled_f1"],
                "extrapolated": subset.loc[
                    "extrapolated", "pooled_f1"
                ],
                "composite": subset.loc[
                    "composite", "pooled_f1"
                ],
            }
        )
    severity = pd.DataFrame(severity_rows)
    severity.to_csv(
        dirs["results"]
        / "established_vanilla_severity_progression_pooled.csv",
        index=False,
    )


def save_severity_figure(
    regime_summary: pd.DataFrame,
    dirs: Mapping[str, Path],
) -> None:
    regimes = (
        "clean",
        "ordinary",
        "activated",
        "extrapolated",
        "composite",
    )
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    x = np.arange(len(regimes))
    for model in CFG.model_names:
        subset = regime_summary[
            (regime_summary["model"] == model)
            & (regime_summary["dataset"] == "oscd")
        ].set_index("regime")
        ax.plot(
            x,
            [
                subset.loc[regime, "pooled_f1"]
                for regime in regimes
            ],
            marker="o",
            label=DISPLAY_NAME[model],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            "Clean",
            "Ordinary",
            "Activated",
            "Extrapolated",
            "Composite",
        ]
    )
    ax.set_ylabel("Legacy pooled change F1")
    ax.set_title(
        "Established OSCD models under acquisition shifts"
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        dirs["figures"]
        / "established_vanilla_severity_progression.png",
        dpi=180,
    )
    plt.close(fig)


# =============================================================================
# 9. Main
# =============================================================================

def run_established_baseline_audit(
    cfg: Config = CFG,
) -> Path:
    mount_drive()
    set_seed(
        cfg.seed,
        cfg.deterministic_torch,
    )
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    dirs = create_output_dirs(cfg)

    print("=" * 100)
    print("ESTABLISHED OSCD MODEL BASELINE AUDIT V3.1")
    print("Device:", device)
    print("Output:", dirs["root"])
    print("No model weights will be modified.")
    print("=" * 100)

    oscd_root = (
        resolve_oscd_root(cfg)
        if cfg.run_oscd
        else None
    )
    croprot_root = (
        resolve_croprot_root(cfg)
        if cfg.run_croprot
        else None
    )
    oscd_scenes = (
        resolve_scene_names(
            oscd_root, "oscd"
        )
        if oscd_root is not None
        else []
    )
    croprot_scenes = (
        resolve_scene_names(
            croprot_root, "croprot"
        )
        if croprot_root is not None
        else []
    )

    print("OSCD root:", oscd_root)
    print("OSCD test scenes:", oscd_scenes)
    print("CropRot root:", croprot_root)
    print("CropRot pairs:", croprot_scenes)

    model_audits = []
    clean_gate_rows = []
    all_scene_frames = []
    all_summary_frames = []

    for model_name in cfg.model_names:
        print("\n" + "=" * 88)
        print("MODEL:", DISPLAY_NAME[model_name])
        checkpoint = find_checkpoint(
            model_name,
            cfg,
        )
        print("Checkpoint:", checkpoint)
        model, audit = load_model_strict(
            model_name,
            checkpoint,
            device,
        )
        model_audits.append(audit)
        print(
            f"Strict load passed | "
            f"parameters={audit['parameters']:,}"
        )

        if cfg.run_oscd:
            # Clean first, as a hard reproduction gate.
            clean_scene, clean_summary = evaluate_dataset(
                model_name,
                model,
                "oscd",
                oscd_root,
                oscd_scenes,
                [("clean", "clean", ())],
                cfg,
                dirs,
                device,
            )
            all_scene_frames.append(clean_scene)
            all_summary_frames.append(clean_summary)

            current_summary = pd.concat(
                all_summary_frames,
                ignore_index=True,
            )
            gate = clean_gate(
                current_summary,
                model_name,
                cfg,
            )
            clean_gate_rows.append(gate)
            if (
                not gate["passed"]
                and cfg.stop_if_clean_gate_fails
            ):
                raise RuntimeError(
                    "Clean reproduction gate failed for "
                    f"{DISPLAY_NAME[model_name]}. "
                    "Shifted evaluation was stopped to avoid "
                    "building results on an incorrect loader or checkpoint."
                )

            shifted_conditions = full_oscd_condition_matrix(
                cfg
            )[1:]
            shifted_scene, shifted_summary = evaluate_dataset(
                model_name,
                model,
                "oscd",
                oscd_root,
                oscd_scenes,
                shifted_conditions,
                cfg,
                dirs,
                device,
            )
            all_scene_frames.append(
                shifted_scene
            )
            all_summary_frames.append(
                shifted_summary
            )

        if cfg.run_croprot:
            crop_scene, crop_summary = evaluate_dataset(
                model_name,
                model,
                "croprot",
                croprot_root,
                croprot_scenes,
                [("clean", "semantic_ood", ())],
                cfg,
                dirs,
                device,
            )
            all_scene_frames.append(crop_scene)
            all_summary_frames.append(crop_summary)

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    scene_df = pd.concat(
        all_scene_frames,
        ignore_index=True,
    )
    condition_summary = pd.concat(
        all_summary_frames,
        ignore_index=True,
    )
    regime_summary = aggregate_regimes(
        scene_df
    )

    scene_df.to_csv(
        dirs["results"]
        / "all_per_scene_metrics.csv",
        index=False,
    )
    condition_summary.to_csv(
        dirs["results"]
        / "condition_summary_pooled_and_macro.csv",
        index=False,
    )
    regime_summary.to_csv(
        dirs["results"]
        / "regime_summary_pooled_and_macro.csv",
        index=False,
    )
    pd.DataFrame(model_audits).to_csv(
        dirs["results"]
        / "strict_checkpoint_audit.csv",
        index=False,
    )
    pd.DataFrame(clean_gate_rows).to_csv(
        dirs["results"]
        / "clean_reproduction_gate.csv",
        index=False,
    )

    if cfg.run_oscd:
        build_paper_ready_tables(
            condition_summary,
            regime_summary,
            dirs,
        )
        save_severity_figure(
            regime_summary,
            dirs,
        )

    save_json(
        {
            "revision": (
                "v3.1_established_pretrained_baseline_audit"
            ),
            "config": asdict(cfg),
            "device": str(device),
            "oscd_root": str(oscd_root),
            "oscd_test_scenes": oscd_scenes,
            "croprot_root": str(croprot_root),
            "croprot_pairs": croprot_scenes,
            "model_checkpoints": {
                row["model"]: row["checkpoint"]
                for row in model_audits
            },
            "no_training": True,
            "no_adaptation": True,
            "no_threshold_selection": True,
            "historical_evaluation_preserved": [
                "13 bands per date",
                "whole-date standardisation",
                "128x128 non-overlapping padded patches",
                "full-scene logit reconstruction",
                "pooled-pixel metrics",
            ],
            "additional_reporting": (
                "scene-macro metrics are saved alongside legacy pooled metrics"
            ),
            "perturbation_order": (
                "raw reflectance-like transformation, then historical "
                "whole-date standardisation"
            ),
            "interpretation_boundary": (
                "CropRot is a preliminary six-pair external semantic-shift "
                "probe and cannot support strong generalisation claims."
            ),
        },
        dirs["root"]
        / "established_baseline_audit_protocol.json",
    )

    save_json(
        {
            "output_folder": str(dirs["root"]),
            "clean_gate": str(
                dirs["results"]
                / "clean_reproduction_gate.csv"
            ),
            "checkpoint_audit": str(
                dirs["results"]
                / "strict_checkpoint_audit.csv"
            ),
            "per_scene_metrics": str(
                dirs["results"]
                / "all_per_scene_metrics.csv"
            ),
            "condition_summary": str(
                dirs["results"]
                / "condition_summary_pooled_and_macro.csv"
            ),
            "regime_summary": str(
                dirs["results"]
                / "regime_summary_pooled_and_macro.csv"
            ),
            "paper_table_values": str(
                dirs["results"]
                / "established_vanilla_main_table_values_pooled.csv"
            ),
            "latex_rows": str(
                dirs["results"]
                / "established_vanilla_main_table_latex_rows.txt"
            ),
            "severity_values": str(
                dirs["results"]
                / "established_vanilla_severity_progression_pooled.csv"
            ),
        },
        dirs["root"]
        / "completed_established_baseline_audit.json",
    )

    print("\n" + "=" * 100)
    print("ESTABLISHED BASELINE AUDIT COMPLETE")
    print("Output:", dirs["root"])
    print("\nClean reproduction gate:")
    print(
        pd.DataFrame(clean_gate_rows).to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )
    print("\nPaper-ready vanilla values:")
    table_path = (
        dirs["results"]
        / "established_vanilla_main_table_values_pooled.csv"
    )
    if table_path.exists():
        print(
            pd.read_csv(table_path).to_string(
                index=False,
                float_format=lambda value: f"{value:.6f}",
            )
        )
    print(
        "\nPlease inspect the clean gate before using any shifted result."
    )
    print("=" * 100)
    return dirs["root"]


# =============================================================================
# 10. Lightweight synthetic smoke test
# =============================================================================

def _smoke_test() -> None:
    set_seed(7)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Construction and forward compatibility for all three architectures.
    x1 = torch.randn(
        1, 13, 128, 128,
        device=device,
    )
    x2 = torch.randn(
        1, 13, 128, 128,
        device=device,
    )
    expected = {
        "encdec": (1, 2, 128, 128),
        "attunet": (1, 2, 128, 128),
        "falconet": (1, 2, 128, 128),
    }
    parameter_counts = {}
    for model_name in CFG.model_names:
        model = build_model(
            model_name
        ).to(device).eval()
        with torch.no_grad():
            output = model(x1, x2)
        assert tuple(output.shape) == expected[model_name]
        parameter_counts[model_name] = sum(
            parameter.numel()
            for parameter in model.parameters()
        )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Pre-normalisation perturbation and patch reconstruction.
    rng = np.random.default_rng(5)
    raw1 = rng.uniform(
        0.0, 10000.0,
        size=(259, 387, 13),
    ).astype(np.float32)
    raw2 = rng.uniform(
        0.0, 10000.0,
        size=(259, 387, 13),
    ).astype(np.float32)
    t1, t2 = apply_recipe_to_pair(
        raw1,
        raw2,
        (
            ("drift", "stress", 1.5),
            ("calibration", "stress", 2.5),
        ),
        "synthetic",
        "scene",
        "composite_radiometric",
        CFG,
    )
    assert t1.shape == raw1.shape
    assert t2.shape == raw2.shape
    assert np.isfinite(t1).all()
    assert np.isfinite(t2).all()

    tensor = torch.from_numpy(
        t1.transpose(2, 0, 1)
    )
    padded, h, w = pad_chw_to_multiple(
        tensor,
        CFG.patch_size,
    )
    patches, rows, cols = extract_nonoverlap_patches(
        padded,
        CFG.patch_size,
    )
    fake_logits = torch.randn(
        len(patches),
        2,
        CFG.patch_size,
        CFG.patch_size,
    )
    reconstructed = reconstruct_logits(
        fake_logits,
        rows,
        cols,
        CFG.patch_size,
    )
    assert reconstructed.shape[-2:] == padded.shape[-2:]
    assert reconstructed[:, :h, :w].shape == (
        2, h, w
    )

    print(
        "[smoke] OK | "
        f"parameters={parameter_counts} | "
        f"raw={raw1.shape} | "
        f"patches={len(patches)} | "
        f"grid={rows}x{cols}"
    )


if __name__ == "__main__":
    run_established_baseline_audit()
