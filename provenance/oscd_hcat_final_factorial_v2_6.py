# -*- coding: utf-8 -*-
"""
OSCD HCAT Final Factorial Trial v2.6
====================================

Camera-ready damage-control experiment built on the recovered v2.4 dense
architecture and faithful clean-decision HCAT objective.

The notebook performs one transparent, development-only search for a
challenging acquisition-shift regime and then freezes it before official-test
evaluation. It never searches the official test set for a favourable result.

Factorial branches
------------------
standard : supervised(clean)
physaug  : 0.5 supervised(clean) + 0.5 supervised(shifted)
hcat     : supervised(clean) + lambda consistency(clean decision, shifted)
hybrid   : PhysAug objective + lambda consistency(clean decision, shifted)

The principal novelty question is therefore isolated:
    Does faithful head consistency add anything beyond direct supervised
    exposure to the exact same acquisition shifts?

Protocol
--------
1. Reuse the latest v2.4 ten-epoch shared clean checkpoint and exact scene
   split, avoiding another costly clean warm-start.
2. On development scenes only, calibrate one strength per corruption so the
   clean model experiences a target clean-to-shift pixel-decision flip rate.
3. Train all four branches from the same checkpoint, patch order, geometric
   augmentations, and physical-shift random sequence.
4. Do not permit checkpoint selection before the shift curriculum is fully
   active.
5. On development scenes only, scan a predeclared challenge grid and freeze
   one showcase condition where HCAT or Hybrid has the largest advantage over
   PhysAug. The complete grid is saved, including unfavourable conditions.
6. Evaluate all official OSCD test scenes under clean, ordinary mild/moderate
   shifts, calibrated challenges, extrapolated challenges, composed shifts,
   and the frozen dev-selected showcase.
7. Report every condition, paired scene bootstrap intervals, training cost,
   consistency activation, and qualitative masks.

The dev-selected showcase may be used only if clearly labelled as
development-selected. Clean and the complete fixed condition matrix remain
the primary evidence.
"""

from __future__ import annotations

import copy
import gc
import importlib.util
import json
import math
import os
import platform
import random
import re
import shutil
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


# =============================================================================
# 0. User settings
# =============================================================================

V24_PARENT_DIR = (
    "/content/drive/MyDrive/CD_Verify/SPAICE_HCAT_DENSE_V2_4_FAITHFUL"
)

# Normally leave both as None. The notebook auto-detects the latest completed
# v2.4 run and its importable source snapshot.
V24_RUN_DIR_OVERRIDE: Optional[str] = None
V24_SOURCE_OVERRIDE: Optional[str] = None


@dataclass
class Config:
    # ------------------------ paths ------------------------
    oscd_root: str = "/content/drive/MyDrive/CD_Verify/OSCD"
    output_root: str = (
        "/content/drive/MyDrive/CD_Verify/"
        "SPAICE_HCAT_FINAL_FACTORIAL_V2_6"
    )
    run_name: str = "oscd_hcat_final_factorial_v2_6"

    # -------------------- experiment scope -----------------
    seed: int = 2489
    methods: Tuple[str, ...] = (
        "standard",
        "physaug",
        "hcat",
        "hybrid",
    )
    quick_start: bool = True

    # Reused v2.4 clean checkpoint; these are branch epochs.
    branch_epochs_quick: int = 18
    branch_epochs_full: int = 24
    dev_selection_every_quick: int = 2
    dev_selection_every_full: int = 1
    selection_start_epoch_quick: int = 6
    selection_start_epoch_full: int = 8
    minimum_branch_epochs_before_stopping_quick: int = 18
    minimum_branch_epochs_before_stopping_full: int = 24
    early_stopping_patience_quick: int = 20
    early_stopping_patience_full: int = 24

    # ---------------------- dense data ----------------------
    patch_size: int = 128
    train_positive_patches_per_scene_quick: int = 120
    train_background_patches_per_scene_quick: int = 120
    train_positive_patches_per_scene_full: int = 180
    train_background_patches_per_scene_full: int = 180
    min_positive_pixels: int = 16
    background_max_positive_pixels: int = 0
    random_flip_rotate: bool = True

    # Kept for compatibility with the v2.4 data utilities.
    dev_fraction_from_official_train: float = 0.28
    split_mode: str = "official"
    random_train_fraction: float = 0.60

    # -------------------- full-scene inference --------------
    inference_stride_quick: int = 96
    inference_stride_full: int = 64
    inference_batch_size: int = 8
    use_hann_stitching: bool = True

    # ----------------------- model --------------------------
    model_base: int = 8
    dropout: float = 0.0

    # ---------------------- optimisation --------------------
    train_batch_size: int = 8
    num_workers: int = 0
    branch_learning_rate: float = 7.5e-5
    weight_decay: float = 5e-4
    gradient_clip_norm: float = 5.0
    use_amp: bool = True
    dice_weight: float = 0.20
    max_change_class_weight: float = 20.0

    # ---------------------- objectives ----------------------
    physaug_clean_weight: float = 0.50
    hcat_lambda: float = 0.35
    hybrid_lambda: float = 0.35
    hcat_tau: float = 0.10
    perturbation_ramp_fraction: float = 0.25

    # ---------------- dev-only activation calibration -------
    activation_candidate_scales: Tuple[float, ...] = (
        0.75,
        1.00,
        1.25,
        1.50,
        2.00,
        2.50,
    )
    activation_target_flip_rate: float = 0.08
    activation_min_f1_retention: float = 0.55

    # These four values are overwritten by development-only calibration.
    challenge_scale_drift: float = 1.0
    challenge_scale_illumination: float = 1.0
    challenge_scale_calibration: float = 1.0
    challenge_scale_blur: float = 1.0

    extrapolation_multiplier: float = 1.25

    # ---------------- robust checkpoint selection -----------
    selection_clean_weight: float = 0.25
    selection_activated_weight: float = 0.50
    selection_composite_weight: float = 0.25

    # ---------------------- evaluation ----------------------
    corruption_types: Tuple[str, ...] = (
        "drift",
        "illumination",
        "calibration",
        "blur",
    )
    ordinary_evaluation_severities: Tuple[str, ...] = (
        "mild",
        "moderate",
    )
    showcase_multiplier_grid: Tuple[float, ...] = (
        1.00,
        1.25,
        1.50,
    )
    composite_multiplier_grid: Tuple[float, ...] = (
        1.00,
        1.25,
    )
    showcase_min_standard_f1_drop: float = 0.02
    showcase_min_proposed_f1: float = 0.15

    bootstrap_repeats: int = 3000
    save_prediction_masks: bool = True
    save_probability_maps: bool = False
    deterministic_torch: bool = True

    @property
    def branch_epochs(self) -> int:
        return (
            self.branch_epochs_quick
            if self.quick_start
            else self.branch_epochs_full
        )

    @property
    def dev_selection_every(self) -> int:
        return (
            self.dev_selection_every_quick
            if self.quick_start
            else self.dev_selection_every_full
        )

    @property
    def selection_start_epoch(self) -> int:
        return (
            self.selection_start_epoch_quick
            if self.quick_start
            else self.selection_start_epoch_full
        )

    @property
    def minimum_branch_epochs_before_stopping(self) -> int:
        return (
            self.minimum_branch_epochs_before_stopping_quick
            if self.quick_start
            else self.minimum_branch_epochs_before_stopping_full
        )

    @property
    def early_stopping_patience(self) -> int:
        return (
            self.early_stopping_patience_quick
            if self.quick_start
            else self.early_stopping_patience_full
        )

    @property
    def train_positive_patches_per_scene(self) -> int:
        return (
            self.train_positive_patches_per_scene_quick
            if self.quick_start
            else self.train_positive_patches_per_scene_full
        )

    @property
    def train_background_patches_per_scene(self) -> int:
        return (
            self.train_background_patches_per_scene_quick
            if self.quick_start
            else self.train_background_patches_per_scene_full
        )

    @property
    def inference_stride(self) -> int:
        return (
            self.inference_stride_quick
            if self.quick_start
            else self.inference_stride_full
        )

    def challenge_scale(self, corruption: str) -> float:
        return float(getattr(self, f"challenge_scale_{corruption}"))

    def set_challenge_scale(
        self,
        corruption: str,
        value: float,
    ) -> None:
        setattr(self, f"challenge_scale_{corruption}", float(value))


CFG = Config()

# A shift recipe is a sequence of:
#   (corruption family, base severity in the v2.4 table, multiplier)
ShiftRecipe = Tuple[Tuple[str, str, float], ...]


# =============================================================================
# 1. Drive, v2.4 source, run and output handling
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
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=json_default)


def torch_load(path: Path, device: torch.device):
    try:
        return torch.load(
            path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        return torch.load(path, map_location=device)


def resolve_v24_run() -> Path:
    if V24_RUN_DIR_OVERRIDE is not None:
        p = Path(V24_RUN_DIR_OVERRIDE)
        if not p.exists():
            raise FileNotFoundError(
                f"V24_RUN_DIR_OVERRIDE does not exist: {p}"
            )
        return p

    parent = Path(V24_PARENT_DIR)
    if not parent.exists():
        raise FileNotFoundError(
            f"v2.4 parent directory does not exist: {parent}"
        )

    candidates: List[Path] = []
    for p in parent.iterdir():
        if not p.is_dir():
            continue
        required = (
            p / "checkpoints" / "shared_clean_warm_start_best.pt",
            p / "scene_split.json",
            p / "source",
        )
        if all(x.exists() for x in required):
            candidates.append(p)

    if not candidates:
        raise FileNotFoundError(
            f"No completed v2.4 run found under {parent}."
        )

    candidates.sort(
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    print("[auto-detect] v2.4 source run:", candidates[0])
    return candidates[0]


def resolve_v24_source(run_dir: Path) -> Path:
    if V24_SOURCE_OVERRIDE is not None:
        p = Path(V24_SOURCE_OVERRIDE)
        if not p.exists():
            raise FileNotFoundError(
                f"V24_SOURCE_OVERRIDE does not exist: {p}"
            )
        return p

    patterns = (
        "*v2_4*executed*.py",
        "*v2_4*.py",
        "*.py",
    )
    for pattern in patterns:
        matches = sorted((run_dir / "source").glob(pattern))
        if matches:
            return matches[0]

    raise FileNotFoundError(
        f"No v2.4 source file found in {run_dir / 'source'}"
    )


def prepare_importable_source(source_path: Path) -> Path:
    raw = source_path.read_text(encoding="utf-8")
    try:
        compile(raw, str(source_path), "exec")
        return source_path
    except SyntaxError as direct_error:
        marker = "from __future__ import annotations"
        positions = [
            m.start()
            for m in re.finditer(re.escape(marker), raw)
        ]
        for start in reversed(positions):
            candidate = raw[start:]
            try:
                compile(candidate, str(source_path), "exec")
            except SyntaxError:
                continue
            clean_path = Path(
                "/tmp/oscd_hcat_dense_v2_4_importable.py"
            )
            clean_path.write_text(
                "# Sanitized from Colab history.\n" + candidate,
                encoding="utf-8",
            )
            print("[source repair] importing:", clean_path)
            return clean_path
        raise direct_error


def import_v24(source_path: Path):
    importable = prepare_importable_source(source_path)
    name = "oscd_hcat_dense_v2_4_for_final_trial"
    spec = importlib.util.spec_from_file_location(
        name,
        importable,
    )
    if spec is None or spec.loader is None:
        raise ImportError(
            f"Could not import v2.4 source: {importable}"
        )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def create_run_dirs(cfg: Config) -> Dict[str, Path]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode = "quick" if cfg.quick_start else "full"
    root = (
        Path(cfg.output_root)
        / f"{cfg.run_name}_{mode}_{stamp}"
    )
    dirs = {
        "root": root,
        "checkpoints": root / "checkpoints",
        "results": root / "results",
        "figures": root / "figures",
        "masks": root / "prediction_masks",
        "source": root / "source",
        "records": root / "records",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def save_current_source(dirs: Mapping[str, Path]) -> None:
    target = (
        dirs["source"]
        / "oscd_hcat_final_factorial_v2_6_executed.py"
    )
    try:
        if "__file__" in globals() and Path(__file__).exists():
            shutil.copy2(Path(__file__), target)
            return
    except Exception:
        pass

    try:
        history = globals().get("In", [])
        candidates = [
            str(cell)
            for cell in history
            if isinstance(cell, str)
            and "OSCD HCAT Final Factorial Trial v2.6"
            in cell
        ]
        if not candidates:
            raise RuntimeError(
                "Current v2.6 cell not found in Colab history."
            )
        current = candidates[-1]
        marker = "from __future__ import annotations"
        if marker in current:
            current = current[current.index(marker):]
            current = "# -*- coding: utf-8 -*-\n" + current
        compile(current, str(target), "exec")
        target.write_text(current, encoding="utf-8")
    except Exception as exc:
        target.write_text(
            f"# Source snapshot unavailable: {exc}\n",
            encoding="utf-8",
        )


# =============================================================================
# 2. Physical challenge recipes and full-scene prediction
# =============================================================================

def scaled_shift(
    v24,
    x: torch.Tensor,
    corruption: str,
    severity: str,
    multiplier: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """
    Generate one v2.4 physical shift and interpolate/extrapolate its displacement.

    multiplier=1 reproduces the named v2.4 severity.
    multiplier>1 is explicitly an extrapolation stress test.
    """
    full = v24.PERTURBER(
        x,
        corruption,
        severity,
        generator=generator,
        date_mode="independent_both",
    )
    return (
        x + float(multiplier) * (full - x)
    ).clamp(0.0, 1.0)


def apply_recipe(
    v24,
    x: torch.Tensor,
    recipe: ShiftRecipe,
    cfg: Config,
    deterministic_key: str,
) -> torch.Tensor:
    out = x
    for step_index, (
        corruption,
        severity,
        multiplier,
    ) in enumerate(recipe):
        gen = torch.Generator(device=x.device).manual_seed(
            v24.cfg_seed_hash(
                cfg.seed,
                deterministic_key,
                step_index,
                corruption,
                severity,
                float(multiplier),
            )
        )
        out = scaled_shift(
            v24,
            out,
            corruption,
            severity,
            multiplier,
            gen,
        )
    return out


@torch.no_grad()
def predict_full_scene_recipe(
    v24,
    model: nn.Module,
    x1: np.ndarray,
    x2: np.ndarray,
    cfg: Config,
    device: torch.device,
    recipe: ShiftRecipe = (),
    deterministic_key: str = "",
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    x = torch.from_numpy(
        np.concatenate([x1, x2], axis=0)
    ).unsqueeze(0).float()
    x, original_hw = v24.pad_scene_pair(
        x,
        cfg.patch_size,
    )

    if recipe:
        x = apply_recipe(
            v24,
            x.to(device),
            recipe,
            cfg,
            deterministic_key,
        ).cpu()

    _, _, h, w = x.shape
    ys = v24.sliding_positions(
        h,
        cfg.patch_size,
        cfg.inference_stride,
    )
    xs = v24.sliding_positions(
        w,
        cfg.patch_size,
        cfg.inference_stride,
    )
    coords = [(y, x0) for y in ys for x0 in xs]

    prob_sum = torch.zeros(
        (2, h, w),
        dtype=torch.float32,
        device=device,
    )
    weight_sum = torch.zeros(
        (h, w),
        dtype=torch.float32,
        device=device,
    )
    weight = v24.stitch_weight(
        cfg.patch_size,
        device,
        cfg.use_hann_stitching,
    )

    amp_enabled = bool(
        cfg.use_amp and device.type == "cuda"
    )
    for start in range(
        0,
        len(coords),
        cfg.inference_batch_size,
    ):
        batch_coords = coords[
            start:start + cfg.inference_batch_size
        ]
        patches = torch.cat(
            [
                x[
                    :,
                    :,
                    y:y + cfg.patch_size,
                    x0:x0 + cfg.patch_size,
                ]
                for y, x0 in batch_coords
            ],
            dim=0,
        ).to(device, non_blocking=True)

        ctx = (
            torch.amp.autocast(
                device_type="cuda",
                enabled=amp_enabled,
            )
            if device.type == "cuda"
            else nullcontext()
        )
        with ctx:
            probs = torch.softmax(
                model(patches),
                dim=1,
            ).float()

        for i, (y, x0) in enumerate(batch_coords):
            prob_sum[
                :,
                y:y + cfg.patch_size,
                x0:x0 + cfg.patch_size,
            ] += probs[i] * weight
            weight_sum[
                y:y + cfg.patch_size,
                x0:x0 + cfg.patch_size,
            ] += weight

    probs = (
        prob_sum
        / weight_sum.clamp_min(1e-6).unsqueeze(0)
    )
    oh, ow = original_hw
    probs = probs[:, :oh, :ow].cpu().numpy()
    pred = probs.argmax(axis=0).astype(np.uint8)
    return probs, pred


def activated_recipe(
    cfg: Config,
    corruption: str,
    multiplier: float = 1.0,
) -> ShiftRecipe:
    return (
        (
            corruption,
            "stress",
            cfg.challenge_scale(corruption)
            * float(multiplier),
        ),
    )


def composite_recipe(
    cfg: Config,
    family: str,
    multiplier: float = 1.0,
) -> ShiftRecipe:
    if family == "radiometric":
        corruptions = ("drift", "calibration")
    elif family == "optical":
        corruptions = ("illumination", "blur")
    else:
        raise ValueError(
            f"Unknown composite family: {family}"
        )
    return tuple(
        (
            corruption,
            "stress",
            cfg.challenge_scale(corruption)
            * float(multiplier),
        )
        for corruption in corruptions
    )


# =============================================================================
# 3. Development-only activation calibration
# =============================================================================

def calibrate_activation_scales(
    v24,
    warm_start_path: Path,
    cfg: Config,
    scene_cache: Mapping[str, Mapping[str, object]],
    dev_scenes: Sequence[str],
    device: torch.device,
    dirs: Mapping[str, Path],
) -> pd.DataFrame:
    model = v24.build_model(cfg).to(device)
    payload = torch_load(warm_start_path, device)
    model.load_state_dict(payload["model_state"])
    model.eval()

    clean_cache: Dict[str, Tuple[np.ndarray, float]] = {}
    for scene in dev_scenes:
        data = scene_cache[scene]
        probs, pred = predict_full_scene_recipe(
            v24,
            model,
            np.asarray(data["x1"]),
            np.asarray(data["x2"]),
            cfg,
            device,
            recipe=(),
            deterministic_key=(
                f"activation_calibration|{scene}|clean"
            ),
        )
        metrics = v24.binary_segmentation_metrics(
            np.asarray(data["mask"]),
            pred,
            probs[1],
        )
        clean_cache[scene] = (
            pred,
            float(metrics["change_f1"]),
        )

    rows: List[Dict[str, float]] = []
    for corruption in cfg.corruption_types:
        for scale in cfg.activation_candidate_scales:
            flip_values: List[float] = []
            f1_values: List[float] = []
            clean_values: List[float] = []

            recipe: ShiftRecipe = (
                (corruption, "stress", float(scale)),
            )
            for scene in dev_scenes:
                data = scene_cache[scene]
                probs, shifted_pred = (
                    predict_full_scene_recipe(
                        v24,
                        model,
                        np.asarray(data["x1"]),
                        np.asarray(data["x2"]),
                        cfg,
                        device,
                        recipe=recipe,
                        deterministic_key=(
                            "activation_calibration|"
                            f"{scene}|{corruption}|{scale}"
                        ),
                    )
                )
                clean_pred, clean_f1 = clean_cache[scene]
                metrics = v24.binary_segmentation_metrics(
                    np.asarray(data["mask"]),
                    shifted_pred,
                    probs[1],
                )
                flip_values.append(
                    float(
                        np.mean(
                            shifted_pred != clean_pred
                        )
                    )
                )
                f1_values.append(
                    float(metrics["change_f1"])
                )
                clean_values.append(clean_f1)

            clean_mean = float(np.mean(clean_values))
            shifted_mean = float(np.mean(f1_values))
            retention = shifted_mean / max(
                clean_mean,
                1e-8,
            )
            rows.append(
                {
                    "corruption": corruption,
                    "scale_relative_to_stress": float(scale),
                    "mean_clean_to_shift_flip_rate": float(
                        np.mean(flip_values)
                    ),
                    "mean_clean_dev_f1": clean_mean,
                    "mean_shifted_dev_f1": shifted_mean,
                    "f1_retention": float(retention),
                }
            )

    calibration_df = pd.DataFrame(rows)
    selected_rows: List[Dict[str, float]] = []

    for corruption in cfg.corruption_types:
        cdf = calibration_df[
            calibration_df["corruption"] == corruption
        ].copy()
        eligible = cdf[
            cdf["f1_retention"]
            >= cfg.activation_min_f1_retention
        ].copy()
        pool = eligible if not eligible.empty else cdf
        pool["target_distance"] = np.abs(
            pool["mean_clean_to_shift_flip_rate"]
            - cfg.activation_target_flip_rate
        )
        pool = pool.sort_values(
            [
                "target_distance",
                "scale_relative_to_stress",
            ],
            ascending=[True, True],
        )
        chosen = pool.iloc[0]
        scale = float(
            chosen["scale_relative_to_stress"]
        )
        cfg.set_challenge_scale(corruption, scale)
        selected_rows.append(
            {
                "corruption": corruption,
                "selected_scale_relative_to_stress": scale,
                "mean_clean_to_shift_flip_rate": float(
                    chosen[
                        "mean_clean_to_shift_flip_rate"
                    ]
                ),
                "mean_shifted_dev_f1": float(
                    chosen["mean_shifted_dev_f1"]
                ),
                "f1_retention": float(
                    chosen["f1_retention"]
                ),
                "target_flip_rate": float(
                    cfg.activation_target_flip_rate
                ),
                "selection_used_retention_constraint": bool(
                    not eligible.empty
                ),
            }
        )

        # One figure per plot, avoiding cramped subplots.
        fig, ax = plt.subplots(figsize=(6.5, 4.3))
        ax.plot(
            cdf["scale_relative_to_stress"],
            cdf["mean_clean_to_shift_flip_rate"],
            marker="o",
        )
        ax.axhline(
            cfg.activation_target_flip_rate,
            linestyle="--",
            label="target flip rate",
        )
        ax.axvline(
            scale,
            linestyle=":",
            label=f"selected scale={scale:.2f}",
        )
        ax.set_xlabel("Multiplier relative to v2.4 stress severity")
        ax.set_ylabel("Mean clean-to-shift pixel flip rate")
        ax.set_title(
            f"Development activation calibration: {corruption}"
        )
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(
            dirs["figures"]
            / f"activation_flip_calibration_{corruption}.png",
            dpi=180,
        )
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6.5, 4.3))
        ax.plot(
            cdf["scale_relative_to_stress"],
            cdf["f1_retention"],
            marker="o",
        )
        ax.axhline(
            cfg.activation_min_f1_retention,
            linestyle="--",
            label="minimum retained F1",
        )
        ax.axvline(
            scale,
            linestyle=":",
            label=f"selected scale={scale:.2f}",
        )
        ax.set_xlabel("Multiplier relative to v2.4 stress severity")
        ax.set_ylabel("Shifted F1 / clean F1")
        ax.set_title(
            f"Development F1 retention: {corruption}"
        )
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(
            dirs["figures"]
            / f"activation_f1_retention_{corruption}.png",
            dpi=180,
        )
        plt.close(fig)

    calibration_df.to_csv(
        dirs["results"]
        / "development_activation_calibration_grid.csv",
        index=False,
    )
    selected_df = pd.DataFrame(selected_rows)
    selected_df.to_csv(
        dirs["results"]
        / "selected_activation_scales.csv",
        index=False,
    )
    save_json(
        {
            row["corruption"]: row[
                "selected_scale_relative_to_stress"
            ]
            for row in selected_rows
        },
        dirs["root"] / "selected_activation_scales.json",
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return selected_df


# =============================================================================
# 4. Factorial training objectives
# =============================================================================

def linear_ramp(
    epoch_index: int,
    total_epochs: int,
    fraction: float,
) -> float:
    denom = max(
        1,
        int(math.ceil(total_epochs * fraction)),
    )
    return float(
        min(1.0, (epoch_index + 1) / denom)
    )


def training_shift(
    v24,
    x: torch.Tensor,
    cfg: Config,
    generator: torch.Generator,
    epoch_index: int,
    total_epochs: int,
) -> Tuple[torch.Tensor, str, float, float]:
    ci = int(
        torch.randint(
            0,
            len(cfg.corruption_types),
            (1,),
            device=x.device,
            generator=generator,
        ).item()
    )
    corruption = cfg.corruption_types[ci]
    challenge_scale = cfg.challenge_scale(corruption)

    full = scaled_shift(
        v24,
        x,
        corruption,
        "stress",
        challenge_scale,
        generator,
    )
    amplitude = linear_ramp(
        epoch_index,
        total_epochs,
        cfg.perturbation_ramp_fraction,
    )
    shifted = (
        x + amplitude * (full - x)
    ).clamp(0.0, 1.0)
    return (
        shifted,
        corruption,
        float(amplitude),
        float(challenge_scale),
    )


def consistency_diagnostics(
    v24,
    perturbed_logits: torch.Tensor,
    clean_prediction: torch.Tensor,
    tau: float,
) -> Dict[str, float]:
    with torch.no_grad():
        margin = v24.margin_for_clean_class(
            perturbed_logits,
            clean_prediction,
        )
        perturbed_prediction = perturbed_logits.argmax(
            dim=1
        )
        flat = margin.float().reshape(-1)
        return {
            "clean_perturbed_flip_rate": float(
                (
                    perturbed_prediction
                    != clean_prediction
                ).float().mean()
            ),
            "hinge_active_pixel_fraction": float(
                (margin < float(tau)).float().mean()
            ),
            "margin_q10": float(
                torch.quantile(flat, 0.10)
            ),
            "margin_q50": float(
                torch.quantile(flat, 0.50)
            ),
        }


def compute_factorial_loss(
    v24,
    method: str,
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    class_weights: torch.Tensor,
    cfg: Config,
    epoch_index: int,
    total_epochs: int,
    generator: torch.Generator,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    clean_logits = model(x)
    clean_loss, clean_components = (
        v24.supervised_segmentation_loss(
            clean_logits,
            y,
            class_weights,
            cfg.dice_weight,
        )
    )
    log: Dict[str, float] = {
        "clean_supervised": float(
            clean_loss.detach()
        ),
        **{
            f"clean_{key}": value
            for key, value in clean_components.items()
        },
    }

    if method == "standard":
        return clean_loss, log

    xp, corruption, amplitude, scale = training_shift(
        v24,
        x,
        cfg,
        generator,
        epoch_index,
        total_epochs,
    )
    perturbed_logits = model(xp)
    log.update(
        {
            "train_corruption_id": float(
                cfg.corruption_types.index(corruption)
            ),
            "perturbation_amplitude": amplitude,
            "challenge_scale_relative_to_stress": scale,
        }
    )

    perturbed_loss: Optional[torch.Tensor] = None
    perturbed_components: Dict[str, float] = {}
    if method in ("physaug", "hybrid"):
        (
            perturbed_loss,
            perturbed_components,
        ) = v24.supervised_segmentation_loss(
            perturbed_logits,
            y,
            class_weights,
            cfg.dice_weight,
        )
        log.update(
            {
                "pert_supervised": float(
                    perturbed_loss.detach()
                ),
                **{
                    f"pert_{key}": value
                    for key, value
                    in perturbed_components.items()
                },
            }
        )

    consistency_loss: Optional[torch.Tensor] = None
    if method in ("hcat", "hybrid"):
        with torch.no_grad():
            clean_prediction = (
                v24.clean_prediction_argmax(
                    clean_logits
                )
            )
        consistency_loss = (
            v24.faithful_hcat_hinge_loss(
                perturbed_logits,
                clean_prediction,
                cfg.hcat_tau,
            )
        )
        log.update(
            {
                "hcat_consistency_hinge": float(
                    consistency_loss.detach()
                ),
                **consistency_diagnostics(
                    v24,
                    perturbed_logits,
                    clean_prediction,
                    cfg.hcat_tau,
                ),
            }
        )

    if method == "physaug":
        assert perturbed_loss is not None
        total = (
            cfg.physaug_clean_weight * clean_loss
            + (
                1.0 - cfg.physaug_clean_weight
            ) * perturbed_loss
        )
        return total, log

    if method == "hcat":
        assert consistency_loss is not None
        total = (
            clean_loss
            + cfg.hcat_lambda * consistency_loss
        )
        log["consistency_lambda"] = float(
            cfg.hcat_lambda
        )
        return total, log

    if method == "hybrid":
        assert perturbed_loss is not None
        assert consistency_loss is not None
        physaug_base = (
            cfg.physaug_clean_weight * clean_loss
            + (
                1.0 - cfg.physaug_clean_weight
            ) * perturbed_loss
        )
        total = (
            physaug_base
            + cfg.hybrid_lambda * consistency_loss
        )
        log.update(
            {
                "physaug_base": float(
                    physaug_base.detach()
                ),
                "consistency_lambda": float(
                    cfg.hybrid_lambda
                ),
            }
        )
        return total, log

    raise ValueError(f"Unknown method: {method}")


def train_one_epoch(
    v24,
    method: str,
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    class_weights: torch.Tensor,
    cfg: Config,
    device: torch.device,
    epoch_index: int,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_pixels = 0
    component_sums: Dict[str, float] = {}
    all_tp = all_tn = all_fp = all_fn = 0
    start = time.time()

    amp_enabled = bool(
        cfg.use_amp and device.type == "cuda"
    )
    # Same seed for PhysAug, HCAT and Hybrid at a given epoch.
    train_gen = torch.Generator(
        device=device
    ).manual_seed(
        v24.cfg_seed_hash(
            cfg.seed,
            "final_factorial_matched_shift",
            epoch_index,
        )
    )

    for x, y, _scene in tqdm(
        loader,
        desc=f"train {method} e{epoch_index + 1}",
        leave=False,
    ):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        ctx = (
            torch.amp.autocast(
                device_type="cuda",
                enabled=amp_enabled,
            )
            if device.type == "cuda"
            else nullcontext()
        )
        with ctx:
            loss, components = compute_factorial_loss(
                v24,
                method,
                model,
                x,
                y,
                class_weights,
                cfg,
                epoch_index,
                cfg.branch_epochs,
                train_gen,
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            cfg.gradient_clip_norm,
        )
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            pred = model(x).argmax(dim=1)
            yt = y.reshape(-1)
            yp = pred.reshape(-1)
            all_tp += int(
                ((yt == 1) & (yp == 1)).sum()
            )
            all_tn += int(
                ((yt == 0) & (yp == 0)).sum()
            )
            all_fp += int(
                ((yt == 0) & (yp == 1)).sum()
            )
            all_fn += int(
                ((yt == 1) & (yp == 0)).sum()
            )

        pixels = int(y.numel())
        total_loss += float(loss.detach()) * pixels
        total_pixels += pixels
        for key, value in components.items():
            component_sums[key] = (
                component_sums.get(key, 0.0)
                + float(value)
            )

    precision = all_tp / max(
        all_tp + all_fp,
        1,
    )
    recall = all_tp / max(
        all_tp + all_fn,
        1,
    )
    f1 = (
        2 * precision * recall
        / max(precision + recall, 1e-12)
    )
    specificity = all_tn / max(
        all_tn + all_fp,
        1,
    )
    n_batches = max(len(loader), 1)

    return {
        "train_loss": total_loss
        / max(total_pixels, 1),
        "train_change_f1": float(f1),
        "train_change_recall": float(recall),
        "train_specificity": float(specificity),
        "epoch_seconds": float(
            time.time() - start
        ),
        **{
            key: value / n_batches
            for key, value in component_sums.items()
        },
    }


# =============================================================================
# 5. Robust development selection and branch training
# =============================================================================

def evaluate_dev_selection(
    v24,
    model: nn.Module,
    scene_cache: Mapping[str, Mapping[str, object]],
    dev_scenes: Sequence[str],
    cfg: Config,
    device: torch.device,
) -> Dict[str, float]:
    clean_values: List[float] = []
    activated_values: List[float] = []
    composite_values: List[float] = []

    for scene in dev_scenes:
        data = scene_cache[scene]
        target = np.asarray(data["mask"])

        probs, pred = predict_full_scene_recipe(
            v24,
            model,
            np.asarray(data["x1"]),
            np.asarray(data["x2"]),
            cfg,
            device,
            recipe=(),
            deterministic_key=(
                f"dev_selection|{scene}|clean"
            ),
        )
        clean_values.append(
            v24.binary_segmentation_metrics(
                target,
                pred,
                probs[1],
            )["change_f1"]
        )

        for corruption in cfg.corruption_types:
            recipe = activated_recipe(
                cfg,
                corruption,
            )
            probs, pred = predict_full_scene_recipe(
                v24,
                model,
                np.asarray(data["x1"]),
                np.asarray(data["x2"]),
                cfg,
                device,
                recipe=recipe,
                deterministic_key=(
                    "dev_selection|"
                    f"{scene}|activated_{corruption}"
                ),
            )
            activated_values.append(
                v24.binary_segmentation_metrics(
                    target,
                    pred,
                    probs[1],
                )["change_f1"]
            )

        for family in ("radiometric", "optical"):
            recipe = composite_recipe(cfg, family)
            probs, pred = predict_full_scene_recipe(
                v24,
                model,
                np.asarray(data["x1"]),
                np.asarray(data["x2"]),
                cfg,
                device,
                recipe=recipe,
                deterministic_key=(
                    "dev_selection|"
                    f"{scene}|composite_{family}"
                ),
            )
            composite_values.append(
                v24.binary_segmentation_metrics(
                    target,
                    pred,
                    probs[1],
                )["change_f1"]
            )

    clean_mean = float(np.mean(clean_values))
    activated_mean = float(
        np.mean(activated_values)
    )
    composite_mean = float(
        np.mean(composite_values)
    )
    score = (
        cfg.selection_clean_weight * clean_mean
        + cfg.selection_activated_weight
        * activated_mean
        + cfg.selection_composite_weight
        * composite_mean
    )

    return {
        "dev_clean_change_f1": clean_mean,
        "dev_activated_change_f1": activated_mean,
        "dev_composite_change_f1": composite_mean,
        "dev_selection_score": float(score),
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: ReduceLROnPlateau,
    epoch: int,
    metrics: Mapping[str, object],
    cfg: Config,
    method: str,
) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": int(epoch),
            "metrics": dict(metrics),
            "config": asdict(cfg),
            "method": method,
            "model_class": model.__class__.__name__,
        },
        path,
    )


def save_training_plot(
    history: pd.DataFrame,
    path: Path,
    method: str,
) -> None:
    if history.empty:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(
        history["epoch"],
        history["train_change_f1"],
        marker="o",
        label="train patch change-F1",
    )
    selected = history.dropna(
        subset=["dev_selection_score"]
    )
    if not selected.empty:
        ax.plot(
            selected["epoch"],
            selected["dev_clean_change_f1"],
            marker="s",
            label="dev clean F1",
        )
        ax.plot(
            selected["epoch"],
            selected["dev_activated_change_f1"],
            marker="^",
            label="dev activated F1",
        )
        ax.plot(
            selected["epoch"],
            selected["dev_composite_change_f1"],
            marker="d",
            label="dev composite F1",
        )
    ax.axvline(
        CFG.selection_start_epoch,
        linestyle=":",
        label="first eligible checkpoint",
    )
    ax.set_xlabel("Branch epoch")
    ax.set_ylabel("Change-class F1")
    ax.set_title(method)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def train_branch(
    v24,
    method: str,
    warm_start_path: Path,
    cfg: Config,
    loader: DataLoader,
    scene_cache: Mapping[str, Mapping[str, object]],
    dev_scenes: Sequence[str],
    class_weights: torch.Tensor,
    dirs: Mapping[str, Path],
    device: torch.device,
) -> Tuple[Path, Path, pd.DataFrame, Dict[str, object]]:
    set_seed(cfg.seed, cfg.deterministic_torch)

    model = v24.build_model(cfg).to(device)
    warm = torch_load(warm_start_path, device)
    model.load_state_dict(warm["model_state"])

    optimizer = AdamW(
        model.parameters(),
        lr=cfg.branch_learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=bool(
            cfg.use_amp and device.type == "cuda"
        ),
    )

    best_path = (
        dirs["checkpoints"] / f"{method}_best.pt"
    )
    last_path = (
        dirs["checkpoints"] / f"{method}_last.pt"
    )
    best_score = -float("inf")
    best_epoch = 0
    patience = 0
    history: List[Dict[str, float]] = []

    start = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(cfg.branch_epochs):
        row = train_one_epoch(
            v24,
            method,
            model,
            loader,
            optimizer,
            scaler,
            class_weights,
            cfg,
            device,
            epoch,
        )
        dev = {
            "dev_clean_change_f1": np.nan,
            "dev_activated_change_f1": np.nan,
            "dev_composite_change_f1": np.nan,
            "dev_selection_score": np.nan,
        }

        eligible = (
            epoch + 1 >= cfg.selection_start_epoch
        )
        scheduled = (
            (epoch + 1) % cfg.dev_selection_every == 0
            or epoch == cfg.branch_epochs - 1
        )
        if eligible and scheduled:
            dev = evaluate_dev_selection(
                v24,
                model,
                scene_cache,
                dev_scenes,
                cfg,
                device,
            )
            scheduler.step(
                dev["dev_selection_score"]
            )
            if (
                dev["dev_selection_score"]
                > best_score
            ):
                best_score = float(
                    dev["dev_selection_score"]
                )
                best_epoch = epoch + 1
                patience = 0
                save_checkpoint(
                    best_path,
                    model,
                    optimizer,
                    scheduler,
                    epoch + 1,
                    dev,
                    cfg,
                    method,
                )
            else:
                patience += 1

        row.update(dev)
        row.update(
            {
                "epoch": epoch + 1,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        history.append(row)

        dev_score = row["dev_selection_score"]
        print(
            f"[{method}] epoch={epoch + 1}/"
            f"{cfg.branch_epochs} "
            f"trainF1={row['train_change_f1']:.4f} "
            f"devScore="
            f"{dev_score if np.isfinite(dev_score) else float('nan'):.4f}"
        )

        if (
            epoch + 1
            >= cfg.minimum_branch_epochs_before_stopping
            and patience
            >= cfg.early_stopping_patience
        ):
            print(
                f"[{method}] early stopping "
                f"after epoch {epoch + 1}"
            )
            break

    if best_epoch == 0:
        # Defensive fallback; the configured selection gate should make this
        # unreachable.
        fallback = evaluate_dev_selection(
            v24,
            model,
            scene_cache,
            dev_scenes,
            cfg,
            device,
        )
        best_epoch = len(history)
        best_score = float(
            fallback["dev_selection_score"]
        )
        save_checkpoint(
            best_path,
            model,
            optimizer,
            scheduler,
            best_epoch,
            fallback,
            cfg,
            method,
        )

    save_checkpoint(
        last_path,
        model,
        optimizer,
        scheduler,
        len(history),
        history[-1],
        cfg,
        method,
    )

    hist = pd.DataFrame(history)
    hist.to_csv(
        dirs["results"] / f"{method}_history.csv",
        index=False,
    )
    save_training_plot(
        hist,
        dirs["figures"]
        / f"{method}_training_curve.png",
        method,
    )

    resource = {
        "method": method,
        "best_epoch": int(best_epoch),
        "best_dev_selection_score": float(
            best_score
        ),
        "branch_seconds": float(
            time.time() - start
        ),
        "peak_gpu_memory_mb": (
            float(
                torch.cuda.max_memory_allocated()
                / 1024**2
            )
            if torch.cuda.is_available()
            else 0.0
        ),
        "parameters": int(
            v24.count_parameters(model)
        ),
        "training_forward_passes_per_batch": (
            1 if method == "standard" else 2
        ),
        "iterative_inner_maximisation": False,
    }

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return best_path, last_path, hist, resource


# =============================================================================
# 6. Development-only showcase selection
# =============================================================================

def challenge_grid(cfg: Config) -> List[Dict[str, object]]:
    conditions: List[Dict[str, object]] = []

    for corruption in cfg.corruption_types:
        for multiplier in cfg.showcase_multiplier_grid:
            conditions.append(
                {
                    "condition": (
                        f"{corruption}_challenge_x"
                        f"{multiplier:.2f}"
                    ),
                    "recipe": activated_recipe(
                        cfg,
                        corruption,
                        multiplier,
                    ),
                    "family": corruption,
                    "multiplier": float(multiplier),
                }
            )

    for family in ("radiometric", "optical"):
        for multiplier in cfg.composite_multiplier_grid:
            conditions.append(
                {
                    "condition": (
                        f"composite_{family}_x"
                        f"{multiplier:.2f}"
                    ),
                    "recipe": composite_recipe(
                        cfg,
                        family,
                        multiplier,
                    ),
                    "family": (
                        f"composite_{family}"
                    ),
                    "multiplier": float(multiplier),
                }
            )

    return conditions


def choose_dev_showcase(
    v24,
    checkpoint_paths: Mapping[str, Path],
    cfg: Config,
    scene_cache: Mapping[str, Mapping[str, object]],
    dev_scenes: Sequence[str],
    device: torch.device,
    dirs: Mapping[str, Path],
) -> Dict[str, object]:
    grid = challenge_grid(cfg)
    rows: List[Dict[str, object]] = []

    # Include clean in the saved development table.
    all_conditions = [
        {
            "condition": "clean",
            "recipe": (),
            "family": "clean",
            "multiplier": 0.0,
        },
        *grid,
    ]

    for method, path in checkpoint_paths.items():
        model = v24.build_model(cfg).to(device)
        payload = torch_load(path, device)
        model.load_state_dict(payload["model_state"])
        model.eval()

        for cond in all_conditions:
            values: List[float] = []
            for scene in dev_scenes:
                data = scene_cache[scene]
                probs, pred = predict_full_scene_recipe(
                    v24,
                    model,
                    np.asarray(data["x1"]),
                    np.asarray(data["x2"]),
                    cfg,
                    device,
                    recipe=cond["recipe"],
                    deterministic_key=(
                        "dev_showcase|"
                        f"{scene}|{cond['condition']}"
                    ),
                )
                metrics = v24.binary_segmentation_metrics(
                    np.asarray(data["mask"]),
                    pred,
                    probs[1],
                )
                values.append(
                    float(metrics["change_f1"])
                )
                rows.append(
                    {
                        "method": method,
                        "scene": scene,
                        "condition": cond[
                            "condition"
                        ],
                        "family": cond["family"],
                        "multiplier": cond[
                            "multiplier"
                        ],
                        "change_f1": float(
                            metrics["change_f1"]
                        ),
                    }
                )

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    scene_df = pd.DataFrame(rows)
    scene_df.to_csv(
        dirs["results"]
        / "development_showcase_scene_metrics.csv",
        index=False,
    )
    means = (
        scene_df.groupby(
            [
                "method",
                "condition",
                "family",
                "multiplier",
            ],
            as_index=False,
        )["change_f1"]
        .mean()
        .rename(
            columns={
                "change_f1": "mean_dev_change_f1"
            }
        )
    )
    means.to_csv(
        dirs["results"]
        / "development_showcase_grid_summary.csv",
        index=False,
    )

    clean = (
        means[means["condition"] == "clean"]
        .set_index("method")["mean_dev_change_f1"]
        .to_dict()
    )

    candidate_rows: List[Dict[str, object]] = []
    for cond in grid:
        condition = str(cond["condition"])
        cdf = means[
            means["condition"] == condition
        ].set_index("method")

        standard_f1 = float(
            cdf.loc["standard", "mean_dev_change_f1"]
        )
        physaug_f1 = float(
            cdf.loc["physaug", "mean_dev_change_f1"]
        )
        hcat_f1 = float(
            cdf.loc["hcat", "mean_dev_change_f1"]
        )
        hybrid_f1 = float(
            cdf.loc["hybrid", "mean_dev_change_f1"]
        )

        if hybrid_f1 >= hcat_f1:
            proposed_method = "hybrid"
            proposed_f1 = hybrid_f1
        else:
            proposed_method = "hcat"
            proposed_f1 = hcat_f1

        candidate_rows.append(
            {
                **cond,
                "standard_dev_f1": standard_f1,
                "physaug_dev_f1": physaug_f1,
                "hcat_dev_f1": hcat_f1,
                "hybrid_dev_f1": hybrid_f1,
                "best_proposed_method": proposed_method,
                "best_proposed_dev_f1": proposed_f1,
                "gain_over_physaug": (
                    proposed_f1 - physaug_f1
                ),
                "standard_f1_drop_from_clean": (
                    float(clean["standard"])
                    - standard_f1
                ),
                "eligible_standard_failure": (
                    float(clean["standard"])
                    - standard_f1
                    >= cfg.showcase_min_standard_f1_drop
                ),
                "eligible_proposed_absolute_f1": (
                    proposed_f1
                    >= cfg.showcase_min_proposed_f1
                ),
            }
        )

    candidate_df = pd.DataFrame(candidate_rows)
    candidate_df.to_csv(
        dirs["results"]
        / "development_showcase_candidate_ranking.csv",
        index=False,
    )

    eligible = candidate_df[
        candidate_df["eligible_standard_failure"]
        & candidate_df[
            "eligible_proposed_absolute_f1"
        ]
    ].copy()
    pool = eligible if not eligible.empty else candidate_df
    pool = pool.sort_values(
        [
            "gain_over_physaug",
            "best_proposed_dev_f1",
        ],
        ascending=[False, False],
    )
    selected = pool.iloc[0].to_dict()

    # Recover the exact tuple recipe from the declared grid.
    recipe_map = {
        str(row["condition"]): row["recipe"]
        for row in grid
    }
    selected["recipe"] = recipe_map[
        str(selected["condition"])
    ]
    selected["selection_split"] = (
        "development scenes only"
    )
    selected["test_labels_used"] = False
    selected["all_candidate_conditions_saved"] = True

    save_json(
        selected,
        dirs["root"]
        / "dev_selected_showcase_condition.json",
    )
    print("\n[dev-selected showcase]")
    print(
        pd.DataFrame([{
            key: value
            for key, value in selected.items()
            if key != "recipe"
        }]).to_string(index=False)
    )
    return selected


# =============================================================================
# 7. Frozen official-test condition matrix and evaluation
# =============================================================================

def fixed_test_conditions(
    cfg: Config,
    showcase: Mapping[str, object],
) -> List[Dict[str, object]]:
    conditions: List[Dict[str, object]] = [
        {
            "condition": "clean",
            "corruption": "clean",
            "severity": "clean",
            "category": "clean",
            "recipe": (),
        }
    ]

    for severity in cfg.ordinary_evaluation_severities:
        for corruption in cfg.corruption_types:
            conditions.append(
                {
                    "condition": (
                        f"{corruption}_{severity}"
                    ),
                    "corruption": corruption,
                    "severity": severity,
                    "category": "ordinary",
                    "recipe": (
                        (
                            corruption,
                            severity,
                            1.0,
                        ),
                    ),
                }
            )

    for corruption in cfg.corruption_types:
        conditions.append(
            {
                "condition": (
                    f"{corruption}_activated"
                ),
                "corruption": corruption,
                "severity": "dev_calibrated",
                "category": "activated",
                "recipe": activated_recipe(
                    cfg,
                    corruption,
                ),
            }
        )
        conditions.append(
            {
                "condition": (
                    f"{corruption}_extrapolated"
                ),
                "corruption": corruption,
                "severity": "extrapolated",
                "category": "extrapolated",
                "recipe": activated_recipe(
                    cfg,
                    corruption,
                    cfg.extrapolation_multiplier,
                ),
            }
        )

    for family in ("radiometric", "optical"):
        conditions.append(
            {
                "condition": (
                    f"composite_{family}"
                ),
                "corruption": (
                    f"composite_{family}"
                ),
                "severity": "dev_calibrated",
                "category": "composite",
                "recipe": composite_recipe(
                    cfg,
                    family,
                ),
            }
        )

    showcase_name = str(showcase["condition"])
    if not any(
        row["condition"] == showcase_name
        for row in conditions
    ):
        conditions.append(
            {
                "condition": showcase_name,
                "corruption": str(
                    showcase["family"]
                ),
                "severity": "dev_selected_showcase",
                "category": "dev_selected_showcase",
                "recipe": tuple(
                    tuple(step)
                    for step in showcase["recipe"]
                ),
            }
        )
    else:
        for row in conditions:
            if row["condition"] == showcase_name:
                row["category"] = (
                    "dev_selected_showcase"
                )

    return conditions


def save_mask(
    mask: np.ndarray,
    path: Path,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    Image.fromarray(
        mask.astype(np.uint8) * 255
    ).save(path)


def evaluate_test_suite(
    v24,
    method: str,
    checkpoint_path: Path,
    conditions: Sequence[Mapping[str, object]],
    cfg: Config,
    scene_cache: Mapping[str, Mapping[str, object]],
    test_scenes: Sequence[str],
    showcase_name: str,
    dirs: Mapping[str, Path],
    device: torch.device,
) -> pd.DataFrame:
    model = v24.build_model(cfg).to(device)
    payload = torch_load(checkpoint_path, device)
    model.load_state_dict(payload["model_state"])
    model.eval()

    rows: List[Dict[str, object]] = []
    save_conditions = {
        "clean",
        showcase_name,
        "composite_radiometric",
        "composite_optical",
    }

    for cond in conditions:
        condition = str(cond["condition"])
        print(f"[evaluate] {method}: {condition}")

        for scene in tqdm(test_scenes, leave=False):
            data = scene_cache[scene]
            probs, pred = predict_full_scene_recipe(
                v24,
                model,
                np.asarray(data["x1"]),
                np.asarray(data["x2"]),
                cfg,
                device,
                recipe=tuple(cond["recipe"]),
                deterministic_key=(
                    f"official_test|{scene}|{condition}"
                ),
            )
            metrics = v24.binary_segmentation_metrics(
                np.asarray(data["mask"]),
                pred,
                probs[1],
            )
            rows.append(
                {
                    "method": method,
                    "scene": scene,
                    "condition": condition,
                    "corruption": cond[
                        "corruption"
                    ],
                    "severity": cond["severity"],
                    "category": cond["category"],
                    "checkpoint_epoch": int(
                        payload.get("epoch", -1)
                    ),
                    **metrics,
                }
            )

            if (
                cfg.save_prediction_masks
                and condition in save_conditions
            ):
                save_mask(
                    pred,
                    dirs["masks"]
                    / method
                    / condition
                    / f"{scene}_prediction.png",
                )
                gt_path = (
                    dirs["masks"]
                    / "ground_truth"
                    / f"{scene}_ground_truth.png"
                )
                if not gt_path.exists():
                    save_mask(
                        np.asarray(data["mask"]),
                        gt_path,
                    )

    df = pd.DataFrame(rows)
    df.to_csv(
        dirs["results"]
        / f"{method}_official_test_scene_metrics.csv",
        index=False,
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return df


def bootstrap_summary(
    v24,
    all_scene_df: pd.DataFrame,
    cfg: Config,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    metrics = (
        "change_f1",
        "change_iou",
        "change_precision",
        "change_recall",
        "specificity",
        "balanced_accuracy",
        "kappa",
        "mean_predictive_entropy",
        "pred_change_fraction",
    )

    for (
        method,
        condition,
        corruption,
        severity,
        category,
    ), group in all_scene_df.groupby(
        [
            "method",
            "condition",
            "corruption",
            "severity",
            "category",
        ],
        sort=False,
    ):
        row: Dict[str, object] = {
            "method": method,
            "condition": condition,
            "corruption": corruption,
            "severity": severity,
            "category": category,
            "n_scenes": int(
                group["scene"].nunique()
            ),
        }
        for metric in metrics:
            mean, lo, hi = v24.scene_bootstrap_ci(
                group[metric].to_numpy(),
                cfg.bootstrap_repeats,
                v24.cfg_seed_hash(
                    cfg.seed,
                    method,
                    condition,
                    metric,
                ),
            )
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci_low"] = lo
            row[f"{metric}_ci_high"] = hi
        rows.append(row)

    return pd.DataFrame(rows)


def paired_comparisons(
    v24,
    all_scene_df: pd.DataFrame,
    cfg: Config,
) -> pd.DataFrame:
    comparisons = (
        ("hybrid", "physaug"),
        ("hcat", "physaug"),
        ("hybrid", "hcat"),
        ("hybrid", "standard"),
        ("hcat", "standard"),
        ("physaug", "standard"),
    )
    rows: List[Dict[str, object]] = []

    for condition in all_scene_df[
        "condition"
    ].unique():
        cond = all_scene_df[
            all_scene_df["condition"] == condition
        ]
        for method_a, method_b in comparisons:
            a = cond[
                cond["method"] == method_a
            ][["scene", "change_f1", "change_iou"]]
            b = cond[
                cond["method"] == method_b
            ][["scene", "change_f1", "change_iou"]]
            if a.empty or b.empty:
                continue
            merged = a.merge(
                b,
                on="scene",
                suffixes=("_a", "_b"),
                validate="one_to_one",
            )
            for metric in (
                "change_f1",
                "change_iou",
            ):
                mean, lo, hi, n = (
                    v24.paired_scene_bootstrap(
                        merged,
                        metric,
                        cfg.bootstrap_repeats,
                        v24.cfg_seed_hash(
                            cfg.seed,
                            condition,
                            method_a,
                            method_b,
                            metric,
                        ),
                    )
                )
                rows.append(
                    {
                        "condition": condition,
                        "method_a": method_a,
                        "method_b": method_b,
                        "metric": metric,
                        "mean_paired_difference_a_minus_b": mean,
                        "ci_low": lo,
                        "ci_high": hi,
                        "n_scenes": n,
                    }
                )

    return pd.DataFrame(rows)


def paper_facing_summary(
    summary: pd.DataFrame,
    showcase_name: str,
) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []

    for method in summary["method"].unique():
        mdf = summary[
            summary["method"] == method
        ]
        clean = float(
            mdf[mdf["condition"] == "clean"][
                "change_f1_mean"
            ].iloc[0]
        )

        ordinary = mdf[
            mdf["category"] == "ordinary"
        ]["change_f1_mean"].to_numpy(dtype=float)
        activated = mdf[
            mdf["category"] == "activated"
        ]["change_f1_mean"].to_numpy(dtype=float)
        extrapolated = mdf[
            mdf["category"] == "extrapolated"
        ]["change_f1_mean"].to_numpy(dtype=float)
        composites = mdf[
            mdf["category"] == "composite"
        ]["change_f1_mean"].to_numpy(dtype=float)

        showcase_rows = mdf[
            mdf["condition"] == showcase_name
        ]
        showcase = (
            float(
                showcase_rows[
                    "change_f1_mean"
                ].iloc[0]
            )
            if not showcase_rows.empty
            else float("nan")
        )

        shifted_all = mdf[
            mdf["condition"] != "clean"
        ]["change_f1_mean"].to_numpy(dtype=float)

        rows.append(
            {
                "method": method,
                "clean_change_f1": clean,
                "mean_ordinary_shift_f1": (
                    float(ordinary.mean())
                    if len(ordinary)
                    else float("nan")
                ),
                "mean_activated_f1": (
                    float(activated.mean())
                    if len(activated)
                    else float("nan")
                ),
                "mean_extrapolated_f1": (
                    float(extrapolated.mean())
                    if len(extrapolated)
                    else float("nan")
                ),
                "mean_composite_f1": (
                    float(composites.mean())
                    if len(composites)
                    else float("nan")
                ),
                "dev_selected_showcase_f1": showcase,
                "worst_evaluated_shift_f1": (
                    float(shifted_all.min())
                    if len(shifted_all)
                    else float("nan")
                ),
                "clean_to_worst_drop": (
                    clean
                    - float(shifted_all.min())
                    if len(shifted_all)
                    else float("nan")
                ),
            }
        )

    return pd.DataFrame(rows)


# =============================================================================
# 8. Figures
# =============================================================================

def save_primary_profile(
    summary: pd.DataFrame,
    showcase_name: str,
    path: Path,
) -> None:
    chosen = [
        "clean",
        "drift_activated",
        "illumination_activated",
        "calibration_activated",
        "blur_activated",
        "composite_radiometric",
        "composite_optical",
    ]
    if showcase_name not in chosen:
        chosen.append(showcase_name)

    sdf = summary[
        summary["condition"].isin(chosen)
    ].copy()
    order = [
        cond
        for cond in chosen
        if cond in sdf["condition"].unique()
    ]

    fig, ax = plt.subplots(figsize=(10.5, 5.3))
    x = np.arange(len(order))
    for method, group in sdf.groupby("method"):
        values = (
            group.set_index("condition")
            .reindex(order)["change_f1_mean"]
            .to_numpy()
        )
        ax.plot(
            x,
            values,
            marker="o",
            label=method,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(
        order,
        rotation=35,
        ha="right",
    )
    ax.set_ylabel("Mean full-scene change F1")
    ax.set_title(
        "Final factorial robustness profile"
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=190)
    plt.close(fig)


def save_showcase_bar(
    summary: pd.DataFrame,
    showcase_name: str,
    path: Path,
) -> None:
    sdf = summary[
        summary["condition"] == showcase_name
    ].copy()
    order = [
        method
        for method in CFG.methods
        if method in sdf["method"].unique()
    ]
    sdf = sdf.set_index("method").reindex(order)

    means = sdf["change_f1_mean"].to_numpy()
    lower = means - sdf[
        "change_f1_ci_low"
    ].to_numpy()
    upper = sdf[
        "change_f1_ci_high"
    ].to_numpy() - means

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    x = np.arange(len(order))
    ax.bar(x, means)
    ax.errorbar(
        x,
        means,
        yerr=np.vstack([lower, upper]),
        fmt="none",
        capsize=4,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylabel("Mean full-scene change F1")
    ax.set_title(
        f"Frozen dev-selected challenge: {showcase_name}"
    )
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=190)
    plt.close(fig)


def save_showcase_qualitative(
    cfg: Config,
    showcase_name: str,
    scene_cache: Mapping[str, Mapping[str, object]],
    test_scenes: Sequence[str],
    dirs: Mapping[str, Path],
) -> None:
    scene = (
        "brasilia"
        if "brasilia" in test_scenes
        else test_scenes[0]
    )
    data = scene_cache[scene]
    rgb = np.asarray(
        v24_global.sentinel_rgb(
            torch.from_numpy(
                np.asarray(data["x2"])
            ).float()
        )
    )
    gt = np.asarray(data["mask"])

    panels: List[Tuple[str, np.ndarray]] = [
        ("T2", rgb),
        ("Ground truth", gt),
    ]
    for method in cfg.methods:
        path = (
            dirs["masks"]
            / method
            / showcase_name
            / f"{scene}_prediction.png"
        )
        if path.exists():
            panels.append(
                (
                    method,
                    np.asarray(
                        Image.open(path)
                    ) > 0,
                )
            )

    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(3.0 * len(panels), 3.3),
    )
    if len(panels) == 1:
        axes = [axes]
    for ax, (title, image) in zip(axes, panels):
        ax.imshow(
            image,
            cmap=(
                "gray"
                if image.ndim == 2
                else None
            ),
        )
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(
        f"{scene}: {showcase_name}"
    )
    fig.tight_layout()
    fig.savefig(
        dirs["figures"]
        / "dev_selected_showcase_qualitative.png",
        dpi=190,
        bbox_inches="tight",
    )
    plt.close(fig)


# Assigned during run; used only by the qualitative helper.
v24_global = None


# =============================================================================
# 9. Main
# =============================================================================

def run_final_factorial_trial(
    cfg: Config = CFG,
) -> Path:
    global v24_global

    mount_drive()
    set_seed(
        cfg.seed,
        cfg.deterministic_torch,
    )
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    source_run = resolve_v24_run()
    source_path = resolve_v24_source(source_run)
    v24 = import_v24(source_path)
    v24_global = v24

    dirs = create_run_dirs(cfg)
    save_current_source(dirs)
    shutil.copy2(
        source_path,
        dirs["source"] / source_path.name,
    )

    print("=" * 92)
    print("OSCD HCAT FINAL FACTORIAL TRIAL V2.6")
    print("Device:", device)
    print("Source v2.4 run:", source_run)
    print("Source code:", source_path)
    print("Output:", dirs["root"])
    print("=" * 92)

    split_path = source_run / "scene_split.json"
    with split_path.open("r", encoding="utf-8") as f:
        split = json.load(f)
    train_scenes = list(split["train_scenes"])
    dev_scenes = list(split["dev_scenes"])
    test_scenes = list(split["test_scenes"])

    root = Path(cfg.oscd_root)
    if not root.exists():
        raise FileNotFoundError(
            f"OSCD root does not exist: {root}"
        )
    scene_meta = v24.discover_oscd_scenes(root)
    selected_scenes = sorted(
        set(
            train_scenes
            + dev_scenes
            + test_scenes
        )
    )
    missing = [
        scene
        for scene in selected_scenes
        if scene not in scene_meta
    ]
    if missing:
        raise RuntimeError(
            f"Scenes missing from OSCD root: {missing}"
        )

    save_json(
        {
            "train_scenes": train_scenes,
            "dev_scenes": dev_scenes,
            "test_scenes": test_scenes,
            "source": (
                "reused exactly from latest v2.4 run"
            ),
        },
        dirs["root"] / "scene_split.json",
    )

    scene_cache = v24.load_scene_cache(
        scene_meta,
        selected_scenes,
    )
    records = v24.build_fixed_dense_records(
        cfg,
        scene_cache,
        train_scenes,
        dirs,
    )

    weights_cpu, weight_audit = (
        v24.compute_change_class_weight(
            scene_cache,
            train_scenes,
            cfg.max_change_class_weight,
        )
    )
    class_weights = weights_cpu.to(device)
    save_json(
        weight_audit,
        dirs["root"] / "class_weight_audit.json",
    )

    warm_source = (
        source_run
        / "checkpoints"
        / "shared_clean_warm_start_best.pt"
    )
    if not warm_source.exists():
        raise FileNotFoundError(
            f"Missing v2.4 warm start: {warm_source}"
        )
    warm_start = (
        dirs["checkpoints"]
        / "reused_v2_4_shared_clean_warm_start.pt"
    )
    shutil.copy2(warm_source, warm_start)

    # Confirm architectural compatibility before doing expensive work.
    probe = v24.build_model(cfg).to(device)
    warm_payload = torch_load(warm_start, device)
    probe.load_state_dict(
        warm_payload["model_state"]
    )
    model_info = {
        "model": probe.__class__.__name__,
        "parameters": v24.count_parameters(probe),
        "model_base": cfg.model_base,
        "warm_start_epoch": int(
            warm_payload.get("epoch", -1)
        ),
        "warm_start_source": str(warm_source),
    }
    save_json(
        model_info,
        dirs["root"] / "model_info.json",
    )
    del probe
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Development-only activation calibration.
    selected_scales = calibrate_activation_scales(
        v24,
        warm_start,
        cfg,
        scene_cache,
        dev_scenes,
        device,
        dirs,
    )
    print("\nSelected activation scales:")
    print(selected_scales.to_string(index=False))

    # Save the now-calibrated configuration before training.
    save_json(
        asdict(cfg),
        dirs["root"] / "final_trial_config.json",
    )

    best_paths: Dict[str, Path] = {}
    last_paths: Dict[str, Path] = {}
    resource_rows: List[Dict[str, object]] = []

    for method in cfg.methods:
        print("\n" + "=" * 84)
        print(f"Training branch: {method}")
        # Fresh loader plus identical seed -> identical patch order and
        # geometric augmentation sequence for every branch.
        loader = v24.make_train_loader(
            cfg,
            scene_cache,
            records,
        )
        best, last, _history, resource = train_branch(
            v24,
            method,
            warm_start,
            cfg,
            loader,
            scene_cache,
            dev_scenes,
            class_weights,
            dirs,
            device,
        )
        best_paths[method] = best
        last_paths[method] = last
        resource_rows.append(resource)

    resource_df = pd.DataFrame(resource_rows)
    resource_df.to_csv(
        dirs["results"]
        / "training_resource_summary.csv",
        index=False,
    )

    # Select one showcase only from development scenes.
    showcase = choose_dev_showcase(
        v24,
        best_paths,
        cfg,
        scene_cache,
        dev_scenes,
        device,
        dirs,
    )
    showcase_name = str(showcase["condition"])

    # Freeze condition matrix before touching official-test labels.
    conditions = fixed_test_conditions(
        cfg,
        showcase,
    )
    save_json(
        [
            {
                **{
                    key: value
                    for key, value in row.items()
                    if key != "recipe"
                },
                "recipe": list(row["recipe"]),
            }
            for row in conditions
        ],
        dirs["root"]
        / "frozen_official_test_condition_matrix.json",
    )

    frames: List[pd.DataFrame] = []
    for method, checkpoint in best_paths.items():
        frames.append(
            evaluate_test_suite(
                v24,
                method,
                checkpoint,
                conditions,
                cfg,
                scene_cache,
                test_scenes,
                showcase_name,
                dirs,
                device,
            )
        )

    all_scene_df = pd.concat(
        frames,
        ignore_index=True,
    )
    all_scene_df.to_csv(
        dirs["results"]
        / "official_test_all_scene_metrics.csv",
        index=False,
    )

    summary = bootstrap_summary(
        v24,
        all_scene_df,
        cfg,
    )
    summary.to_csv(
        dirs["results"] / "robustness_summary.csv",
        index=False,
    )

    paired = paired_comparisons(
        v24,
        all_scene_df,
        cfg,
    )
    paired.to_csv(
        dirs["results"]
        / "paired_scene_bootstrap_differences.csv",
        index=False,
    )

    paper = paper_facing_summary(
        summary,
        showcase_name,
    )
    paper.to_csv(
        dirs["results"]
        / "paper_facing_final_factorial_summary.csv",
        index=False,
    )

    showcase_summary = summary[
        summary["condition"] == showcase_name
    ].copy()
    showcase_summary.to_csv(
        dirs["results"]
        / "dev_selected_showcase_official_test_summary.csv",
        index=False,
    )

    save_primary_profile(
        summary,
        showcase_name,
        dirs["figures"]
        / "final_factorial_robustness_profile.png",
    )
    save_showcase_bar(
        summary,
        showcase_name,
        dirs["figures"]
        / "dev_selected_showcase_test_f1.png",
    )
    save_showcase_qualitative(
        cfg,
        showcase_name,
        scene_cache,
        test_scenes,
        dirs,
    )

    protocol = {
        "revision": "v2.6_final_factorial_trial",
        "source_v2_4_run": str(source_run),
        "test_labels_used_for_activation_calibration": False,
        "test_labels_used_for_showcase_selection": False,
        "activation_calibration_split": "development only",
        "showcase_selection_split": "development only",
        "all_dev_candidate_conditions_saved": True,
        "all_frozen_test_conditions_reported": True,
        "methods": list(cfg.methods),
        "objectives": {
            "standard": "supervised(clean)",
            "physaug": (
                "0.5 supervised(clean) + "
                "0.5 supervised(shifted)"
            ),
            "hcat": (
                "supervised(clean) + "
                "lambda faithful clean-decision hinge"
            ),
            "hybrid": (
                "PhysAug objective + "
                "lambda faithful clean-decision hinge"
            ),
        },
        "hcat_lambda": cfg.hcat_lambda,
        "hybrid_lambda": cfg.hybrid_lambda,
        "hcat_tau": cfg.hcat_tau,
        "selection_first_eligible_epoch": (
            cfg.selection_start_epoch
        ),
        "branch_epochs": cfg.branch_epochs,
        "dev_selected_showcase": showcase_name,
        "primary_threshold": 0.5,
        "interpretation_boundary": (
            "The dev-selected showcase is a labelled stress-test "
            "result, not an unbiased estimate over all deployment shifts."
        ),
    }
    save_json(
        protocol,
        dirs["root"]
        / "final_factorial_protocol.json",
    )

    completed = {
        "run_folder": str(dirs["root"]),
        "paper_facing_summary": str(
            dirs["results"]
            / "paper_facing_final_factorial_summary.csv"
        ),
        "selected_activation_scales": str(
            dirs["results"]
            / "selected_activation_scales.csv"
        ),
        "dev_showcase_ranking": str(
            dirs["results"]
            / "development_showcase_candidate_ranking.csv"
        ),
        "showcase_test_summary": str(
            dirs["results"]
            / "dev_selected_showcase_official_test_summary.csv"
        ),
        "paired_comparisons": str(
            dirs["results"]
            / "paired_scene_bootstrap_differences.csv"
        ),
        "dev_selected_showcase": showcase_name,
    }
    save_json(
        completed,
        dirs["root"]
        / "completed_final_factorial_summary.json",
    )

    print("\n" + "=" * 92)
    print("FINAL FACTORIAL TRIAL COMPLETE")
    print("Output:", dirs["root"])
    print("\nPaper-facing summary:")
    print(paper.to_string(index=False))
    print("\nDev-selected showcase official-test summary:")
    print(
        showcase_summary[
            [
                "method",
                "condition",
                "change_f1_mean",
                "change_f1_ci_low",
                "change_f1_ci_high",
            ]
        ].to_string(index=False)
    )
    print("=" * 92)

    return dirs["root"]


# =============================================================================
# 10. Local smoke test
# =============================================================================

def _smoke_test(
    source_override: Optional[str] = None,
) -> None:
    global V24_SOURCE_OVERRIDE

    if source_override is not None:
        V24_SOURCE_OVERRIDE = source_override

    source = (
        Path(V24_SOURCE_OVERRIDE)
        if V24_SOURCE_OVERRIDE is not None
        else None
    )
    if source is None or not source.exists():
        print(
            "[smoke] skipped: provide a local v2.4 source path"
        )
        return

    v24 = import_v24(source)
    cfg = copy.deepcopy(CFG)
    cfg.use_amp = False

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model = v24.build_model(cfg).to(device)
    x = torch.rand(
        2,
        26,
        128,
        128,
        device=device,
    )
    y = torch.randint(
        0,
        2,
        (2, 128, 128),
        device=device,
    )
    weights = torch.tensor(
        [1.0, 2.0],
        device=device,
    )

    for method in cfg.methods:
        loss, logs = compute_factorial_loss(
            v24,
            method,
            model,
            x,
            y,
            weights,
            cfg,
            epoch_index=5,
            total_epochs=cfg.branch_epochs,
            generator=torch.Generator(
                device=device
            ).manual_seed(11),
        )
        assert torch.isfinite(loss)
        if method in ("hcat", "hybrid"):
            assert "hcat_consistency_hinge" in logs
            assert "hinge_active_pixel_fraction" in logs
        if method in ("physaug", "hybrid"):
            assert "pert_supervised" in logs

    recipe = composite_recipe(
        cfg,
        "radiometric",
        1.25,
    )
    assert len(recipe) == 2
    assert cfg.selection_start_epoch > int(
        math.ceil(
            cfg.branch_epochs
            * cfg.perturbation_ramp_fraction
        )
    )

    print(
        "[smoke] OK | "
        f"model={model.__class__.__name__} "
        f"params={v24.count_parameters(model):,} "
        f"methods={cfg.methods}"
    )


if __name__ == "__main__":
    run_final_factorial_trial(CFG)
