# -*- coding: utf-8 -*-
"""
OSCD HCAT Dense Faithful Recovery v2.4
=====================================

Colab-ready recovery experiment for dense, pixelwise multispectral change
segmentation. This revision returns to the method preserved in the recovered
HCT source rather than continuing the ground-truth absolute-margin variant
tested in v2.2.

Default branches
----------------
    standard  : clean weighted cross-entropy + Dice
    physaug   : matched clean/physically perturbed supervised loss
    hcat      : clean supervised loss plus the recovered clean-decision
                consistency hinge on perturbed logits

For HCAT, the clean prediction is detached:
    c*(p) = argmax_c z_c(x,p)

The perturbed margin is then measured for that same clean-predicted class:
    m_c*(x~,p) = z_c*(x~,p) - z_1-c*(x~,p)

and the recovered hinge is:
    mean_p max(0, tau - m_c*(x~,p)).

The default model is the recovered EncDec_LiRPA topology with base width 8:
26 -> 8 -> 16 -> 32 -> 64 -> 128 and a symmetric skip-connected decoder.

Safeguards retained from the new reconstruction
------------------------------------------------
* official OSCD test split remains untouched;
* development scenes come only from official training scenes;
* every official test scene is evaluated through overlapping full-scene
  probability stitching;
* the current reflectance-like [0,1] loader is retained because the recovered
  per-image standardisation is inconsistent with clipped physical shifts;
* Standard, PhysAug, and HCAT start from the same mature clean checkpoint;
* fresh, identically seeded data loaders are used for each branch;
* PhysAug and HCAT receive the same training-shift realization at each epoch;
* development and test corruption realizations are fixed across methods;
* scene-level bootstrap intervals, masks, checkpoints, CSVs, figures,
  configuration, and a clean source snapshot are saved.

With quick_start=True, this planned recovery run uses 10 shared clean epochs,
20 branch epochs, and 120 positive-focused plus 120 background-focused patches
per training scene. PGD-AT remains implemented but is excluded from the
default recovery run until faithful HCAT is assessed.
"""

from __future__ import annotations

import copy
import csv
import gc
import hashlib
import inspect
import json
import math
import os
import platform
import random
import shutil
import sys
import time
import traceback
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

try:
    import rasterio
except Exception:
    rasterio = None

try:
    import tifffile
except Exception:
    tifffile = None


# =============================================================================
# 0. Colab / configuration
# =============================================================================

def mount_google_drive() -> None:
    """Mount Drive when running inside Colab; do nothing elsewhere."""
    try:
        from google.colab import drive  # type: ignore
        drive.mount("/content/drive")
    except Exception as exc:
        print(f"[Drive] Colab mount skipped: {exc}")


@dataclass
class Config:
    # ------------------------ paths ------------------------
    oscd_root: str = "/content/drive/MyDrive/CD_Verify/OSCD"
    output_root: str = "/content/drive/MyDrive/CD_Verify/SPAICE_HCAT_DENSE_V2_4_FAITHFUL"
    run_name: str = "oscd_hcat_dense_v2_4_faithful"

    # -------------------- experiment scope -----------------
    seed: int = 2489
    methods: Tuple[str, ...] = ("standard", "physaug", "hcat")
    quick_start: bool = True

    # Shared clean warm-start followed by equal-length branches.
    warmup_epochs_quick: int = 10
    branch_epochs_quick: int = 20
    warmup_epochs_full: int = 14
    branch_epochs_full: int = 30
    early_stopping_patience_quick: int = 5
    early_stopping_patience_full: int = 7
    dev_selection_every_quick: int = 2
    dev_selection_every_full: int = 1
    minimum_branch_epochs_before_stopping_quick: int = 12
    minimum_branch_epochs_before_stopping_full: int = 18

    # ---------------------- dense data ----------------------
    patch_size: int = 128
    train_positive_patches_per_scene_quick: int = 120
    train_background_patches_per_scene_quick: int = 120
    train_positive_patches_per_scene_full: int = 200
    train_background_patches_per_scene_full: int = 200
    min_positive_pixels: int = 16
    background_max_positive_pixels: int = 0
    random_flip_rotate: bool = True

    # Official test scenes remain untouched. Dev comes from official train.
    dev_fraction_from_official_train: float = 0.28
    split_mode: str = "official"  # official | random
    random_train_fraction: float = 0.60

    # Sliding-window full-scene inference.
    inference_stride_quick: int = 96
    inference_stride_full: int = 64
    inference_batch_size: int = 8
    use_hann_stitching: bool = True

    # ----------------------- model --------------------------
    # Recovered EncDec_LiRPA default: 26->8->16->32->64->128.
    # Set to 11 only for a later footprint-matched sensitivity run.
    model_base: int = 8
    dropout: float = 0.0

    # ---------------------- optimisation --------------------
    train_batch_size: int = 8
    num_workers: int = 0
    warmup_learning_rate: float = 3e-4
    branch_learning_rate: float = 1e-4
    weight_decay: float = 5e-4
    gradient_clip_norm: float = 5.0
    use_amp: bool = True
    dice_weight: float = 0.20
    max_change_class_weight: float = 20.0

    # Faithful recovered HCAT: clean supervised loss + lambda * clean-class
    # perturbed-margin hinge. Perturbation amplitude, not lambda, is ramped.
    hcat_lambda: float = 0.35
    hcat_tau: float = 0.10
    hcat_k: int = 1
    perturbation_ramp_fraction: float = 0.40

    # Matched same-perturbation supervised augmentation.
    # HCAT uses this identical base weighting before adding its margin term.
    physaug_clean_weight: float = 0.50

    # PGD-AT. Quick mode uses 2 steps; full mode uses 3.
    pgd_epsilon: float = 0.02
    pgd_steps_quick: int = 2
    pgd_steps_full: int = 3
    pgd_clean_weight: float = 0.50
    pgd_epsilon_warmup_fraction: float = 0.50
    pgd_random_start: bool = True

    # -------------------- model selection -------------------
    selection_clean_weight: float = 0.50
    selection_corruptions_quick: Tuple[str, ...] = (
        "drift", "illumination", "calibration", "blur"
    )
    selection_corruptions_full: Tuple[str, ...] = (
        "drift", "illumination", "calibration", "blur"
    )

    # ---------------------- evaluation ----------------------
    corruption_types: Tuple[str, ...] = (
        "drift", "illumination", "calibration", "blur"
    )
    evaluation_severities_quick: Tuple[str, ...] = ("mild", "moderate")
    evaluation_severities_full: Tuple[str, ...] = ("mild", "moderate", "stress")
    bootstrap_repeats: int = 2000
    save_probability_maps: bool = False
    save_prediction_masks: bool = True
    save_qualitative_figures: bool = True
    deterministic_torch: bool = True

    @property
    def warmup_epochs(self) -> int:
        return self.warmup_epochs_quick if self.quick_start else self.warmup_epochs_full

    @property
    def branch_epochs(self) -> int:
        return self.branch_epochs_quick if self.quick_start else self.branch_epochs_full

    @property
    def early_stopping_patience(self) -> int:
        return (
            self.early_stopping_patience_quick
            if self.quick_start
            else self.early_stopping_patience_full
        )

    @property
    def dev_selection_every(self) -> int:
        return (
            self.dev_selection_every_quick
            if self.quick_start
            else self.dev_selection_every_full
        )

    @property
    def minimum_branch_epochs_before_stopping(self) -> int:
        return (
            self.minimum_branch_epochs_before_stopping_quick
            if self.quick_start
            else self.minimum_branch_epochs_before_stopping_full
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
        return self.inference_stride_quick if self.quick_start else self.inference_stride_full

    @property
    def pgd_steps(self) -> int:
        return self.pgd_steps_quick if self.quick_start else self.pgd_steps_full

    @property
    def selection_corruptions(self) -> Tuple[str, ...]:
        return (
            self.selection_corruptions_quick
            if self.quick_start
            else self.selection_corruptions_full
        )

    @property
    def evaluation_severities(self) -> Tuple[str, ...]:
        return (
            self.evaluation_severities_quick
            if self.quick_start
            else self.evaluation_severities_full
        )


CFG = Config()


# =============================================================================
# 1. Reproducibility / outputs
# =============================================================================

def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic
    try:
        torch.use_deterministic_algorithms(deterministic, warn_only=True)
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


def save_json(obj: Mapping, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=json_default)


def create_run_dirs(cfg: Config) -> Dict[str, Path]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode = "quick" if cfg.quick_start else "full"
    root = Path(cfg.output_root) / f"{cfg.run_name}_{mode}_{stamp}"
    dirs = {
        "root": root,
        "checkpoints": root / "checkpoints",
        "results": root / "results",
        "figures": root / "figures",
        "masks": root / "prediction_masks",
        "probabilities": root / "probability_maps",
        "source": root / "source",
        "records": root / "records",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def save_source_snapshot(dirs: Mapping[str, Path]) -> None:
    """
    Save one importable source program.

    In Colab, save only the most recent executed cell containing this v2.4
    marker. This avoids concatenating stale notebook history and therefore
    avoids repeated mid-file future imports.
    """
    target = dirs["source"] / "oscd_hcat_dense_v2_4_faithful_executed.py"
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
            and "OSCD HCAT Dense Faithful Recovery v2.4" in cell
        ]
        if not candidates:
            raise RuntimeError("Current v2.4 cell was not found in Colab history.")
        current = candidates[-1]
        marker = "from __future__ import annotations"
        if marker in current:
            current = current[current.index(marker):]
            current = "# -*- coding: utf-8 -*-\n" + current
        compile(current, str(target), "exec")
        target.write_text(current, encoding="utf-8")
    except Exception as exc:
        target.write_text(f"# Source snapshot unavailable: {exc}\n", encoding="utf-8")


def save_environment(dirs: Mapping[str, Path], cfg: Config, device: torch.device) -> None:
    manifest = {
        "created_at": datetime.now().isoformat(),
        "config": asdict(cfg),
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "rasterio": getattr(rasterio, "__version__", None),
    }
    save_json(manifest, dirs["root"] / "run_manifest.json")
    save_source_snapshot(dirs)


# =============================================================================
# 2. Latest OSCD loader, scene discovery and official split
# =============================================================================

BAND_ORDER: Tuple[str, ...] = (
    "B01", "B02", "B03", "B04", "B05", "B06", "B07",
    "B08", "B8A", "B09", "B10", "B11", "B12",
)


def find_child_dir(scene_dir: Path, candidate_names: Sequence[str]) -> Optional[Path]:
    if not scene_dir.exists():
        return None
    children = [p for p in scene_dir.iterdir() if p.is_dir()]
    lower_map = {p.name.lower(): p for p in children}
    for name in candidate_names:
        if name.lower() in lower_map:
            return lower_map[name.lower()]
    for p in children:
        low = p.name.lower()
        if any(name.lower() in low for name in candidate_names):
            return p
    return None


def find_image_dirs(scene_dir: Path) -> Tuple[Optional[Path], Optional[Path]]:
    d1 = find_child_dir(scene_dir, ("imgs_1_rect", "imgs_1", "img1", "image1", "t1", "before"))
    d2 = find_child_dir(scene_dir, ("imgs_2_rect", "imgs_2", "img2", "image2", "t2", "after"))
    return d1, d2


def find_mask_file(scene_dir: Path) -> Optional[Path]:
    for dname in ("cm", "label", "labels", "mask", "masks", "gt", "groundtruth"):
        d = find_child_dir(scene_dir, (dname,))
        if d is not None:
            for ext in ("*.png", "*.tif", "*.tiff", "*.jpg", "*.jpeg"):
                files = sorted(d.glob(ext))
                if files:
                    return files[0]
    for ext in ("*.png", "*.tif", "*.tiff", "*.jpg", "*.jpeg"):
        for f in scene_dir.rglob(ext):
            low = f.name.lower()
            if any(k in low for k in ("cm", "label", "mask", "change", "gt")):
                return f
    return None


def discover_oscd_scenes(root: Path) -> Dict[str, Dict[str, str]]:
    found: Dict[str, Dict[str, str]] = {}
    for p in root.rglob("*"):
        if not p.is_dir():
            continue
        d1, d2 = find_image_dirs(p)
        mask = find_mask_file(p)
        if d1 is not None and d2 is not None and mask is not None:
            found[p.name] = {
                "scene": p.name,
                "scene_dir": str(p),
                "img1_dir": str(d1),
                "img2_dir": str(d2),
                "mask_file": str(mask),
            }
    return dict(sorted(found.items()))


def parse_split_list(path: Path) -> List[str]:
    raw = path.read_text(encoding="utf-8")
    return [x.strip() for x in raw.replace("\n", ",").split(",") if x.strip()]


def resolve_scene_split(
    cfg: Config,
    scene_meta: Mapping[str, Mapping[str, str]],
) -> Tuple[List[str], List[str], List[str]]:
    all_names = sorted(scene_meta)
    rng = np.random.default_rng(cfg.seed)

    train_txt = Path(cfg.oscd_root) / "train.txt"
    test_txt = Path(cfg.oscd_root) / "test.txt"
    if cfg.split_mode == "official" and train_txt.exists() and test_txt.exists():
        official_train = [s for s in parse_split_list(train_txt) if s in scene_meta]
        official_test = [s for s in parse_split_list(test_txt) if s in scene_meta]
        if not official_train or not official_test:
            raise RuntimeError("Official split files were found but yielded no discovered scenes.")

        shuffled = list(official_train)
        rng.shuffle(shuffled)
        n_dev = max(1, int(round(cfg.dev_fraction_from_official_train * len(shuffled))))
        n_dev = min(n_dev, len(shuffled) - 1)
        dev = sorted(shuffled[:n_dev])
        train = sorted(shuffled[n_dev:])
        test = sorted(official_test)
        return train, dev, test

    shuffled = list(all_names)
    rng.shuffle(shuffled)
    n_train_dev = max(2, int(round(cfg.random_train_fraction * len(shuffled))))
    train_dev = shuffled[:n_train_dev]
    test = sorted(shuffled[n_train_dev:])
    n_dev = max(1, int(round(cfg.dev_fraction_from_official_train * len(train_dev))))
    dev = sorted(train_dev[:n_dev])
    train = sorted(train_dev[n_dev:])
    return train, dev, test


def _normalised_tokens(stem: str) -> List[str]:
    return stem.upper().replace("-", "_").replace(".", "_").split("_")


def find_band_file(img_dir: Path, band: str) -> Path:
    candidates: List[Path] = []
    for ext in ("*.tif", "*.tiff", "*.TIF", "*.TIFF"):
        candidates.extend(img_dir.glob(ext))
    band_u = band.upper()
    exact = []
    for p in candidates:
        tokens = _normalised_tokens(p.stem)
        if band_u in tokens or p.stem.upper() == band_u:
            exact.append(p)
    if exact:
        return sorted(exact)[0]
    # Conservative substring fallback, longest band names checked first by caller.
    fallback = [p for p in candidates if band_u in p.stem.upper()]
    if fallback:
        return sorted(fallback)[0]
    raise FileNotFoundError(f"Band {band} not found in {img_dir}")


def read_raster(path: Path) -> np.ndarray:
    if rasterio is not None:
        with rasterio.open(path) as src:
            arr = src.read(1).astype(np.float32)
        return arr
    if tifffile is None:
        raise RuntimeError("Neither rasterio nor tifffile is available for TIFF input.")
    arr = np.asarray(tifffile.imread(path), dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr


def resize_array(img: np.ndarray, target_hw: Tuple[int, int], mode: str) -> np.ndarray:
    if img.shape == target_hw:
        return img.astype(np.float32, copy=False)
    pil_mode = Image.NEAREST if mode == "nearest" else Image.BILINEAR
    out = Image.fromarray(img).resize((target_hw[1], target_hw[0]), resample=pil_mode)
    return np.asarray(out, dtype=np.float32)


def scale_to_reflectance01(stack: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    finite = stack[np.isfinite(stack)]
    if finite.size == 0:
        raise RuntimeError("Raster stack contains no finite values.")
    raw_min = float(finite.min())
    raw_max = float(finite.max())

    x = np.nan_to_num(stack, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    # Standard Sentinel-2 L2A products are commonly quantised around 10,000.
    # Preserve already-normalised reflectance-like input.
    if raw_max > 2.0:
        x = x / 10000.0
    x = np.clip(x, 0.0, 1.0).astype(np.float32)
    info = {
        "raw_min": raw_min,
        "raw_max": raw_max,
        "scaled_min": float(x.min()),
        "scaled_max": float(x.max()),
    }
    return x, info


def load_band_stack(img_dir: Path) -> Tuple[np.ndarray, Dict[str, float]]:
    files = [find_band_file(img_dir, b) for b in BAND_ORDER]
    ref = read_raster(files[BAND_ORDER.index("B04")])
    target_hw = ref.shape
    bands = [resize_array(read_raster(p), target_hw, "bilinear") for p in files]
    stack = np.stack(bands, axis=0).astype(np.float32)
    return scale_to_reflectance01(stack)


def load_mask(mask_path: Path, target_hw: Tuple[int, int]) -> np.ndarray:
    if mask_path.suffix.lower() in (".tif", ".tiff"):
        m = read_raster(mask_path)
    else:
        m = np.asarray(Image.open(mask_path))
        if m.ndim == 3:
            m = m[..., 0]
    m = resize_array(m.astype(np.float32), target_hw, "nearest")
    return (m > 0).astype(np.uint8)


def load_scene_cache(
    scene_meta: Mapping[str, Mapping[str, str]],
    selected_scenes: Sequence[str],
) -> Dict[str, Dict[str, object]]:
    cache: Dict[str, Dict[str, object]] = {}
    for scene in tqdm(selected_scenes, desc="Loading OSCD scenes"):
        meta = scene_meta[scene]
        x1, info1 = load_band_stack(Path(meta["img1_dir"]))
        x2, info2 = load_band_stack(Path(meta["img2_dir"]))
        if x2.shape[1:] != x1.shape[1:]:
            x2 = np.stack(
                [resize_array(b, x1.shape[1:], "bilinear") for b in x2], axis=0
            ).astype(np.float32)
        mask = load_mask(Path(meta["mask_file"]), x1.shape[1:])
        cache[scene] = {
            "x1": x1,
            "x2": x2,
            "mask": mask,
            "meta": dict(meta),
            "scale_t1": info1,
            "scale_t2": info2,
        }
        print(
            f"  {scene:20s} x={tuple(x1.shape)} changed_pixels={int(mask.sum())} "
            f"range_t1=({x1.min():.4f},{x1.max():.4f})"
        )
    return cache


# =============================================================================
# 3. Fixed dense-patch records and training dataset
# =============================================================================

def patch_sum_map(mask: np.ndarray, patch_size: int) -> np.ndarray:
    """Changed-pixel count for every valid patch top-left using an integral image."""
    h, w = mask.shape
    if h < patch_size or w < patch_size:
        raise ValueError(f"Scene {mask.shape} is smaller than patch {patch_size}.")
    integ = np.pad(mask.astype(np.int64), ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    p = patch_size
    return (
        integ[p:, p:] - integ[:-p, p:] - integ[p:, :-p] + integ[:-p, :-p]
    )


def sample_top_lefts(
    sum_map: np.ndarray,
    n: int,
    rng: np.random.Generator,
    mode: str,
    min_positive_pixels: int,
    max_background_pixels: int,
) -> Tuple[List[Tuple[int, int]], Dict[str, object]]:
    if mode == "positive":
        candidates = np.argwhere(sum_map >= min_positive_pixels)
    elif mode == "background":
        candidates = np.argwhere(sum_map <= max_background_pixels)
        if len(candidates) == 0:
            # Dense segmentation retains the true pixel mask, so a low-change
            # fallback does not create incorrect patch labels.
            q = float(np.quantile(sum_map, 0.02))
            candidates = np.argwhere(sum_map <= q)
    else:
        raise ValueError(mode)

    if len(candidates) == 0:
        # Last-resort natural random patches; still scientifically valid because
        # the complete pixel mask is returned during training.
        candidates = np.argwhere(np.ones_like(sum_map, dtype=bool))

    replace = len(candidates) < n
    idx = rng.choice(len(candidates), size=n, replace=replace)
    sampled = [(int(candidates[i, 0]), int(candidates[i, 1])) for i in idx]
    audit = {
        "mode": mode,
        "candidate_count": int(len(candidates)),
        "requested": int(n),
        "replacement": bool(replace),
        "sampled_min_changed": int(min(sum_map[y, x] for y, x in sampled)),
        "sampled_max_changed": int(max(sum_map[y, x] for y, x in sampled)),
    }
    return sampled, audit


def build_fixed_dense_records(
    cfg: Config,
    scene_cache: Mapping[str, Mapping[str, object]],
    train_scenes: Sequence[str],
    dirs: Mapping[str, Path],
) -> List[Dict[str, object]]:
    rng = np.random.default_rng(cfg.seed)
    records: List[Dict[str, object]] = []
    audits: List[Dict[str, object]] = []

    for scene in train_scenes:
        mask = np.asarray(scene_cache[scene]["mask"], dtype=np.uint8)
        sums = patch_sum_map(mask, cfg.patch_size)
        pos, pos_audit = sample_top_lefts(
            sums,
            cfg.train_positive_patches_per_scene,
            rng,
            "positive",
            cfg.min_positive_pixels,
            cfg.background_max_positive_pixels,
        )
        bg, bg_audit = sample_top_lefts(
            sums,
            cfg.train_background_patches_per_scene,
            rng,
            "background",
            cfg.min_positive_pixels,
            cfg.background_max_positive_pixels,
        )

        for y, x in pos:
            records.append({"scene": scene, "y": y, "x": x, "source": "positive"})
        for y, x in bg:
            records.append({"scene": scene, "y": y, "x": x, "source": "background"})

        audits.extend(
            [
                {"scene": scene, **pos_audit},
                {"scene": scene, **bg_audit},
            ]
        )
        print(
            f"[records] {scene:20s} positive={len(pos)} background={len(bg)} "
            f"mask_pixels={int(mask.sum())}"
        )

    rng.shuffle(records)
    save_json(
        {
            "patch_size": cfg.patch_size,
            "seed": cfg.seed,
            "train_scenes": list(train_scenes),
            "records": records,
        },
        dirs["records"] / "dense_training_patch_records.json",
    )
    pd.DataFrame(records).to_csv(
        dirs["records"] / "dense_training_patch_records.csv", index=False
    )
    pd.DataFrame(audits).to_csv(
        dirs["results"] / "dense_patch_sampling_audit.csv", index=False
    )
    return records


class OSCDDensePatchDataset(Dataset):
    def __init__(
        self,
        scene_cache: Mapping[str, Mapping[str, object]],
        records: Sequence[Mapping[str, object]],
        patch_size: int,
        augment: bool,
    ):
        self.scene_cache = scene_cache
        self.records = list(records)
        self.patch_size = int(patch_size)
        self.augment = bool(augment)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        r = self.records[index]
        scene = str(r["scene"])
        y0, x0 = int(r["y"]), int(r["x"])
        p = self.patch_size
        data = self.scene_cache[scene]
        x1 = np.asarray(data["x1"], dtype=np.float32)[:, y0:y0+p, x0:x0+p]
        x2 = np.asarray(data["x2"], dtype=np.float32)[:, y0:y0+p, x0:x0+p]
        mask = np.asarray(data["mask"], dtype=np.uint8)[y0:y0+p, x0:x0+p]

        x = torch.from_numpy(np.concatenate([x1, x2], axis=0).copy()).float()
        y = torch.from_numpy(mask.copy()).long()

        if self.augment:
            if random.random() < 0.5:
                x = torch.flip(x, dims=(-1,))
                y = torch.flip(y, dims=(-1,))
            if random.random() < 0.5:
                x = torch.flip(x, dims=(-2,))
                y = torch.flip(y, dims=(-2,))
            k = random.randint(0, 3)
            if k:
                x = torch.rot90(x, k, dims=(-2, -1))
                y = torch.rot90(y, k, dims=(-2, -1))

        return x.contiguous(), y.contiguous(), scene


def compute_change_class_weight(
    scene_cache: Mapping[str, Mapping[str, object]],
    train_scenes: Sequence[str],
    max_weight: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    pos = sum(int(np.asarray(scene_cache[s]["mask"]).sum()) for s in train_scenes)
    total = sum(int(np.asarray(scene_cache[s]["mask"]).size) for s in train_scenes)
    neg = total - pos
    ratio = neg / max(pos, 1)
    # Square-root weighting is less brittle than the raw extreme imbalance ratio.
    change_weight = float(min(max_weight, max(1.0, math.sqrt(ratio))))
    weights = torch.tensor([1.0, change_weight], dtype=torch.float32)
    audit = {
        "positive_pixels": int(pos),
        "negative_pixels": int(neg),
        "positive_fraction": float(pos / max(total, 1)),
        "negative_to_positive_ratio": float(ratio),
        "change_class_weight": change_weight,
    }
    return weights, audit


# =============================================================================
# 4. Recovered EncDec_LiRPA dense encoder-decoder
# =============================================================================

class DoubleConv(nn.Module):
    """Recovered two-convolution block; Conv2d biases are retained."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class Down(nn.Module):
    """Recovered strided-convolution downsampling block."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                stride=2,
                padding=1,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Up(nn.Module):
    """Recovered nearest-neighbour upsampling, convolution, concatenation block."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
            ),
        )
        # The skip tensor and upsampled tensor each have out_channels;
        # their concatenation therefore has in_channels == 2*out_channels.
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
    ) -> torch.Tensor:
        x1 = self.up(x1)

        # Recovered code padded to the skip size. This crop-then-pad version is
        # safe for odd dimensions while being identical on 128x128 patches.
        h2, w2 = int(x2.shape[-2]), int(x2.shape[-1])
        h1, w1 = int(x1.shape[-2]), int(x1.shape[-1])

        crop_top = max((h1 - h2) // 2, 0)
        crop_left = max((w1 - w2) // 2, 0)
        end_h = min(crop_top + h2, h1)
        end_w = min(crop_left + w2, w1)
        x1 = x1[:, :, crop_top:end_h, crop_left:end_w]

        hc, wc = int(x1.shape[-2]), int(x1.shape[-1])
        pad_h = h2 - hc
        pad_w = w2 - wc
        pad_top = max(pad_h // 2, 0)
        pad_bottom = max(pad_h - pad_top, 0)
        pad_left = max(pad_w // 2, 0)
        pad_right = max(pad_w - pad_left, 0)
        x1 = F.pad(
            x1,
            (pad_left, pad_right, pad_top, pad_bottom),
            mode="constant",
            value=0.0,
        )

        return self.conv(torch.cat([x2, x1], dim=1))


class OutConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class EncDec_LiRPA(nn.Module):
    """
    Recovered architecture.

    The original forward signature accepted two 13-band images. For
    compatibility with the current dataset and stitching pipeline, this class
    accepts either:
        forward(x_cat)       where x_cat is [B,26,H,W], or
        forward(x1, x2)      where each input is [B,13,H,W].
    """

    def __init__(
        self,
        in_channels: int = 26,
        out_channels: int = 2,
        base: int = 8,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.base = int(base)

        self.inc = DoubleConv(in_channels, base)
        self.down1 = Down(base, base * 2)
        self.down2 = Down(base * 2, base * 4)
        self.down3 = Down(base * 4, base * 8)
        self.down4 = Down(base * 8, base * 16)
        self.up1 = Up(base * 16, base * 8)
        self.up2 = Up(base * 8, base * 4)
        self.up3 = Up(base * 4, base * 2)
        self.up4 = Up(base * 2, base)
        self.outc = OutConv(base, out_channels)

    def forward(
        self,
        x1: torch.Tensor,
        x2: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x2 is None:
            if x1.ndim == 5:
                b, t, c, h, w = x1.shape
                if t != 2 or c != 13:
                    raise ValueError(
                        f"Expected [B,2,13,H,W], received {tuple(x1.shape)}"
                    )
                x1 = x1.reshape(b, 26, h, w)

            if x1.ndim != 4 or x1.shape[1] != 26:
                raise ValueError(
                    f"Expected concatenated [B,26,H,W], received {tuple(x1.shape)}"
                )
            x = x1
        else:
            if x1.shape[1] != 13 or x2.shape[1] != 13:
                raise ValueError(
                    "Two-input mode expects two tensors with 13 bands each."
                )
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


def build_model(cfg: Config) -> nn.Module:
    return EncDec_LiRPA(
        in_channels=26,
        out_channels=2,
        base=cfg.model_base,
    )


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =============================================================================
# 5. Physics-motivated acquisition shifts
# =============================================================================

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


def _rand(
    shape: Sequence[int],
    device: torch.device,
    generator: Optional[torch.Generator],
    dtype: torch.dtype,
) -> torch.Tensor:
    return torch.rand(tuple(shape), device=device, generator=generator, dtype=dtype)


def gaussian_blur_grouped(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return x
    radius = max(1, int(math.ceil(3 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=x.dtype)
    kernel_1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    kernel_1d /= kernel_1d.sum()
    kernel_2d = torch.outer(kernel_1d, kernel_1d)
    kernel = kernel_2d[None, None].repeat(x.shape[1], 1, 1, 1)
    return F.conv2d(x, kernel, padding=radius, groups=x.shape[1])


class PhysicalPerturber:
    """
    Apply one controlled acquisition shift.

    Important AMP safeguard:
    physical image synthesis is always performed in float32 with autocast
    disabled. This prevents mixed float16/float32 indexed-assignment errors
    and avoids precision loss in interpolation and Gaussian-kernel creation.
    The result is cast back to the input dtype only after the complete
    perturbation has been formed.
    """

    def __init__(self, severity_table: Mapping[str, Mapping[str, float]]):
        self.table = severity_table

    def __call__(
        self,
        x: torch.Tensor,
        corruption: str,
        severity: str,
        generator: Optional[torch.Generator] = None,
        date_mode: str = "independent_both",
    ) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 26:
            raise ValueError(f"Expected [B,26,H,W], received {tuple(x.shape)}")
        if severity not in self.table:
            raise ValueError(f"Unknown severity: {severity}")

        input_dtype = x.dtype
        device_type = x.device.type

        # Do not let the surrounding training autocast context change the
        # dtype of interpolation, blur kernels, or indexed assignments.
        with torch.amp.autocast(device_type=device_type, enabled=False):
            x32 = x.detach().to(dtype=torch.float32)
            pars = self.table[severity]
            b, _, h, w = x32.shape
            dates = x32.reshape(b, 2, 13, h, w).clone()

            if date_mode == "one_random":
                which = torch.randint(0, 2, (b,), device=x.device, generator=generator)
            elif date_mode == "t1_only":
                which = torch.zeros(b, dtype=torch.long, device=x.device)
            elif date_mode == "t2_only":
                which = torch.ones(b, dtype=torch.long, device=x.device)
            elif date_mode == "independent_both":
                which = None
            else:
                raise ValueError(f"Unknown date_mode: {date_mode}")

            for date_idx in (0, 1):
                selected = (
                    torch.ones(b, dtype=torch.bool, device=x.device)
                    if which is None
                    else (which == date_idx)
                )
                if not bool(selected.any()):
                    continue

                z = dates[selected, date_idx].clone()  # float32 by construction
                n = z.shape[0]
                dtype = dates.dtype

                if corruption == "drift":
                    low_h = max(4, min(12, h // 64))
                    low_w = max(4, min(12, w // 64))
                    low = _rand((n, 1, low_h, low_w), x.device, generator, dtype) * 2 - 1
                    field = F.interpolate(
                        low, size=(h, w), mode="bicubic", align_corners=False
                    )
                    field = field / field.abs().amax(
                        dim=(-2, -1), keepdim=True
                    ).clamp_min(1e-6)
                    band_scale = 0.7 + 0.3 * _rand(
                        (n, 13, 1, 1), x.device, generator, dtype
                    )
                    z = z + float(pars["drift"]) * band_scale * field

                elif corruption == "illumination":
                    low_h = max(4, min(10, h // 80))
                    low_w = max(4, min(10, w // 80))
                    low = _rand((n, 1, low_h, low_w), x.device, generator, dtype)
                    field = F.interpolate(
                        low, size=(h, w), mode="bicubic", align_corners=False
                    )
                    field = field - field.amin(dim=(-2, -1), keepdim=True)
                    field = field / field.amax(
                        dim=(-2, -1), keepdim=True
                    ).clamp_min(1e-6)
                    z = z * (1.0 - float(pars["illumination"]) * field)

                elif corruption == "calibration":
                    gains = 1.0 + (
                        2 * _rand((n, 13, 1, 1), x.device, generator, dtype) - 1
                    ) * float(pars["gain"])
                    offsets = (
                        2 * _rand((n, 13, 1, 1), x.device, generator, dtype) - 1
                    ) * float(pars["offset"])
                    z = gains * z + offsets

                elif corruption == "blur":
                    z = gaussian_blur_grouped(z, float(pars["blur_sigma"]))
                else:
                    raise ValueError(f"Unknown corruption: {corruption}")

                # Explicit dtype match makes indexed assignment safe even if
                # this method is called from an AMP-enabled training context.
                dates[selected, date_idx] = z.clamp(0.0, 1.0).to(dates.dtype)

            out = dates.reshape(b, 26, h, w).contiguous()

        return out.to(dtype=input_dtype)

    def random_training_shift(
        self,
        x: torch.Tensor,
        generator: Optional[torch.Generator],
        severities: Sequence[str],
    ) -> Tuple[torch.Tensor, str, str]:
        corruptions = ("drift", "illumination", "calibration", "blur")
        ci = int(
            torch.randint(
                0, len(corruptions), (1,), device=x.device, generator=generator
            ).item()
        )
        si = int(
            torch.randint(
                0, len(severities), (1,), device=x.device, generator=generator
            ).item()
        )
        corruption = corruptions[ci]
        severity = tuple(severities)[si]
        return (
            self(
                x,
                corruption,
                severity,
                generator=generator,
                date_mode="independent_both",
            ),
            corruption,
            severity,
        )


PERTURBER = PhysicalPerturber(SEVERITY_TABLE)


def sentinel_rgb(x13: torch.Tensor) -> np.ndarray:
    idx = [BAND_ORDER.index("B04"), BAND_ORDER.index("B03"), BAND_ORDER.index("B02")]
    rgb = x13[idx].detach().cpu().permute(1, 2, 0).numpy()
    lo, hi = np.percentile(rgb, (1, 99))
    if hi > lo:
        rgb = (rgb - lo) / (hi - lo)
    return np.clip(rgb, 0, 1)


def save_severity_visualisation(
    scene_cache: Mapping[str, Mapping[str, object]],
    scene_name: str,
    dirs: Mapping[str, Path],
    device: torch.device,
) -> None:
    data = scene_cache[scene_name]
    x = torch.from_numpy(
        np.concatenate([np.asarray(data["x1"]), np.asarray(data["x2"])], axis=0)
    ).unsqueeze(0).float().to(device)
    # Use a 256x256 central crop for a compact, memory-safe visualisation.
    h, w = x.shape[-2:]
    p = min(256, h, w)
    y0, x0 = max(0, (h - p) // 2), max(0, (w - p) // 2)
    x = x[:, :, y0:y0+p, x0:x0+p]

    clean = sentinel_rgb(x[0, 13:])
    fig, axes = plt.subplots(4, 5, figsize=(14, 11))
    axes[0, 0].imshow(clean)
    axes[0, 0].set_title("Clean T2")
    axes[0, 0].axis("off")
    for j, corruption in enumerate(("drift", "illumination", "calibration", "blur"), start=1):
        axes[0, j].set_title(corruption)
        axes[0, j].axis("off")

    for i, severity in enumerate(("mild", "moderate", "stress"), start=1):
        axes[i, 0].text(0.5, 0.5, severity, ha="center", va="center", fontsize=12)
        axes[i, 0].axis("off")
        for j, corruption in enumerate(("drift", "illumination", "calibration", "blur"), start=1):
            gen = torch.Generator(device=device).manual_seed(
                cfg_seed_hash(scene_name, corruption, severity)
            )
            xp = PERTURBER(x, corruption, severity, generator=gen, date_mode="t2_only")
            axes[i, j].imshow(sentinel_rgb(xp[0, 13:]))
            axes[i, j].axis("off")

    fig.suptitle(
        "Controlled OSCD acquisition-shift severity visualisation\n"
        "Stress is an extrapolation test, not claimed as routine acquisition variation",
        fontsize=14,
    )
    fig.tight_layout()
    fig.savefig(dirs["figures"] / "dense_acquisition_shift_severity_examples.png", dpi=180)
    plt.close(fig)


def cfg_seed_hash(*parts: object) -> int:
    text = "|".join(str(p) for p in parts)
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


# =============================================================================
# 6. Dense losses: supervised, corrected HCAT, PGD
# =============================================================================

def soft_dice_change_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    prob = torch.softmax(logits, dim=1)[:, 1]
    y = (target == 1).float()
    dims = (-2, -1)
    intersection = (prob * y).sum(dim=dims)
    denominator = prob.sum(dim=dims) + y.sum(dim=dims)
    dice = (2 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def supervised_segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    class_weights: torch.Tensor,
    dice_weight: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    ce = F.cross_entropy(logits, target, weight=class_weights)
    dice = soft_dice_change_loss(logits, target)
    total = ce + dice_weight * dice
    return total, {"ce": float(ce.detach()), "dice": float(dice.detach())}


def clean_prediction_argmax(clean_logits: torch.Tensor) -> torch.Tensor:
    """Detached clean pixel decision c*(p) in {0,1}."""
    return torch.argmax(clean_logits.detach(), dim=1)


def margin_for_clean_class(
    perturbed_logits: torch.Tensor,
    clean_prediction: torch.Tensor,
) -> torch.Tensor:
    """
    Recovered head-consistency margin:
        z_{c*}(x~) - z_{1-c*}(x~),
    where c* is the detached clean prediction.
    """
    other = 1 - clean_prediction
    z_clean_class = torch.gather(
        perturbed_logits,
        1,
        clean_prediction.unsqueeze(1),
    ).squeeze(1)
    z_other_class = torch.gather(
        perturbed_logits,
        1,
        other.unsqueeze(1),
    ).squeeze(1)
    return z_clean_class - z_other_class


def faithful_hcat_hinge_loss(
    perturbed_logits: torch.Tensor,
    clean_prediction: torch.Tensor,
    tau: float,
) -> torch.Tensor:
    """
    Exact recovered reduction: global pixel mean of max(0, tau - margin).

    No ground-truth class weighting and no class-balanced reduction are used,
    because the purpose of this experiment is faithful method recovery.
    """
    margin = margin_for_clean_class(
        perturbed_logits,
        clean_prediction,
    )
    return F.relu(float(tau) - margin).mean()


def linear_ramp(epoch_index: int, total_epochs: int, fraction: float) -> float:
    denom = max(1, int(math.ceil(total_epochs * fraction)))
    return float(min(1.0, (epoch_index + 1) / denom))


def faithful_training_shift(
    x: torch.Tensor,
    generator: torch.Generator,
    epoch_index: int,
    total_epochs: int,
    cfg: Config,
) -> Tuple[torch.Tensor, str, float]:
    """
    Sample one of the four recovered physical-shift families.

    A deterministic moderate target shift is blended with the clean input using
    a linear amplitude ramp over the first cfg.perturbation_ramp_fraction of
    branch training. This reproduces the recovered epsilon-ramp principle while
    retaining the current physically interpretable perturbation generators.
    """
    corruptions = ("drift", "illumination", "calibration", "blur")
    ci = int(
        torch.randint(
            0,
            len(corruptions),
            (1,),
            device=x.device,
            generator=generator,
        ).item()
    )
    corruption = corruptions[ci]
    full_shift = PERTURBER(
        x,
        corruption,
        "moderate",
        generator=generator,
        date_mode="independent_both",
    )
    amplitude = linear_ramp(
        epoch_index,
        total_epochs,
        cfg.perturbation_ramp_fraction,
    )
    shifted = (x + amplitude * (full_shift - x)).clamp(0.0, 1.0)
    return shifted, corruption, float(amplitude)


def pgd_linf_attack_dense(
    model: nn.Module,
    x: torch.Tensor,
    target: torch.Tensor,
    class_weights: torch.Tensor,
    epsilon: float,
    steps: int,
    random_start: bool,
) -> torch.Tensor:
    if epsilon <= 0 or steps <= 0:
        return x.detach()
    step_size = max(epsilon / max(steps - 0.5, 1.0), epsilon / steps)
    x0 = x.detach()
    if random_start:
        adv = (x0 + torch.empty_like(x0).uniform_(-epsilon, epsilon)).clamp(0, 1)
    else:
        adv = x0.clone()

    was_training = model.training
    model.eval()  # stable BN statistics during the inner maximisation
    for _ in range(steps):
        adv.requires_grad_(True)
        logits = model(adv)
        attack_loss = F.cross_entropy(logits, target, weight=class_weights)
        grad = torch.autograd.grad(attack_loss, adv, only_inputs=True)[0]
        adv = adv.detach() + step_size * grad.sign()
        adv = torch.maximum(torch.minimum(adv, x0 + epsilon), x0 - epsilon)
        adv = adv.clamp(0, 1).detach()
    model.train(was_training)
    return adv


def compute_method_loss(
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
    clean_loss, components = supervised_segmentation_loss(
        clean_logits,
        y,
        class_weights,
        cfg.dice_weight,
    )
    log: Dict[str, float] = {
        "clean_supervised": float(clean_loss.detach()),
        **{f"clean_{k}": v for k, v in components.items()},
    }

    if method == "standard":
        return clean_loss, log

    if method in ("physaug", "hcat"):
        xp, corruption, amplitude = faithful_training_shift(
            x,
            generator,
            epoch_index,
            total_epochs,
            cfg,
        )
        perturbed_logits = model(xp)
        log.update(
            {
                "train_corruption_id": float(
                    ("drift", "illumination", "calibration", "blur").index(
                        corruption
                    )
                ),
                "perturbation_amplitude": float(amplitude),
            }
        )

        if method == "physaug":
            perturbed_loss, perturbed_components = (
                supervised_segmentation_loss(
                    perturbed_logits,
                    y,
                    class_weights,
                    cfg.dice_weight,
                )
            )
            total = (
                cfg.physaug_clean_weight * clean_loss
                + (1.0 - cfg.physaug_clean_weight) * perturbed_loss
            )
            log.update(
                {
                    "pert_supervised": float(perturbed_loss.detach()),
                    **{
                        f"pert_{k}": v
                        for k, v in perturbed_components.items()
                    },
                }
            )
            return total, log

        # Faithful recovered HCAT:
        #   clean supervised loss
        # + lambda * mean(max(0, tau - margin_for_clean_class(perturbed))).
        with torch.no_grad():
            clean_prediction = clean_prediction_argmax(clean_logits)

        consistency_terms: List[torch.Tensor] = []
        first_perturbed_prediction: Optional[torch.Tensor] = None

        # K=1 by default, retained as an explicit recovered knob.
        for k_index in range(max(1, int(cfg.hcat_k))):
            if k_index == 0:
                logits_k = perturbed_logits
            else:
                xp_k, _, _ = faithful_training_shift(
                    x,
                    generator,
                    epoch_index,
                    total_epochs,
                    cfg,
                )
                logits_k = model(xp_k)

            consistency_terms.append(
                faithful_hcat_hinge_loss(
                    logits_k,
                    clean_prediction,
                    cfg.hcat_tau,
                )
            )
            if first_perturbed_prediction is None:
                first_perturbed_prediction = logits_k.argmax(dim=1)

        consistency_loss = torch.stack(consistency_terms).mean()
        total = clean_loss + cfg.hcat_lambda * consistency_loss

        with torch.no_grad():
            flip_rate = (
                first_perturbed_prediction != clean_prediction
            ).float().mean()

        log.update(
            {
                "hcat_consistency_hinge": float(
                    consistency_loss.detach()
                ),
                "hcat_lambda": float(cfg.hcat_lambda),
                "clean_perturbed_flip_rate": float(flip_rate.detach()),
            }
        )
        return total, log

    if method == "pgdat":
        eps = cfg.pgd_epsilon * linear_ramp(
            epoch_index,
            total_epochs,
            cfg.pgd_epsilon_warmup_fraction,
        )
        x_adv = pgd_linf_attack_dense(
            model,
            x,
            y,
            class_weights,
            epsilon=eps,
            steps=cfg.pgd_steps,
            random_start=cfg.pgd_random_start,
        )
        adv_logits = model(x_adv)
        adv_loss, adv_components = supervised_segmentation_loss(
            adv_logits,
            y,
            class_weights,
            cfg.dice_weight,
        )
        total = (
            cfg.pgd_clean_weight * clean_loss
            + (1.0 - cfg.pgd_clean_weight) * adv_loss
        )
        log.update(
            {
                "pgd_epsilon": float(eps),
                "adv_supervised": float(adv_loss.detach()),
                **{f"adv_{k}": v for k, v in adv_components.items()},
            }
        )
        return total, log

    raise ValueError(f"Unknown method: {method}")


# =============================================================================
# 7. Full-scene stitching, metrics and scene-level uncertainty
# =============================================================================

def sliding_positions(length: int, patch: int, stride: int) -> List[int]:
    if length <= patch:
        return [0]
    pos = list(range(0, length - patch + 1, stride))
    last = length - patch
    if pos[-1] != last:
        pos.append(last)
    return pos


def pad_scene_pair(x: torch.Tensor, patch: int) -> Tuple[torch.Tensor, Tuple[int, int]]:
    h, w = x.shape[-2:]
    pad_h = max(0, patch - h)
    pad_w = max(0, patch - w)
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    return x, (h, w)


def stitch_weight(patch: int, device: torch.device, use_hann: bool) -> torch.Tensor:
    if not use_hann:
        return torch.ones((patch, patch), device=device)
    one = torch.hann_window(patch, periodic=False, device=device)
    two = torch.outer(one, one)
    # A non-zero floor keeps image boundaries numerically stable.
    return (0.10 + 0.90 * two / two.max().clamp_min(1e-6)).float()


@torch.no_grad()
def predict_full_scene(
    model: nn.Module,
    x1: np.ndarray,
    x2: np.ndarray,
    cfg: Config,
    device: torch.device,
    corruption: Optional[str] = None,
    severity: Optional[str] = None,
    deterministic_key: str = "",
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    x = torch.from_numpy(np.concatenate([x1, x2], axis=0)).unsqueeze(0).float()
    x, original_hw = pad_scene_pair(x, cfg.patch_size)

    if corruption is not None:
        gen = torch.Generator(device=device).manual_seed(
            cfg_seed_hash(cfg.seed, deterministic_key, corruption, severity)
        )
        # Apply the spatially coherent shift to the complete scene, not to each
        # patch independently.
        x = PERTURBER(
            x.to(device), corruption, str(severity), generator=gen,
            date_mode="independent_both",
        ).cpu()

    _, _, h, w = x.shape
    ys = sliding_positions(h, cfg.patch_size, cfg.inference_stride)
    xs = sliding_positions(w, cfg.patch_size, cfg.inference_stride)
    coords = [(y, x0) for y in ys for x0 in xs]

    prob_sum = torch.zeros((2, h, w), dtype=torch.float32, device=device)
    weight_sum = torch.zeros((h, w), dtype=torch.float32, device=device)
    weight = stitch_weight(cfg.patch_size, device, cfg.use_hann_stitching)

    amp_enabled = bool(cfg.use_amp and device.type == "cuda")
    for start in range(0, len(coords), cfg.inference_batch_size):
        batch_coords = coords[start:start + cfg.inference_batch_size]
        patches = torch.cat(
            [x[:, :, y:y+cfg.patch_size, x0:x0+cfg.patch_size] for y, x0 in batch_coords],
            dim=0,
        ).to(device, non_blocking=True)
        ctx = torch.amp.autocast(device_type="cuda", enabled=amp_enabled) if device.type == "cuda" else nullcontext()
        with ctx:
            probs = torch.softmax(model(patches), dim=1).float()
        for i, (y, x0) in enumerate(batch_coords):
            prob_sum[:, y:y+cfg.patch_size, x0:x0+cfg.patch_size] += probs[i] * weight
            weight_sum[y:y+cfg.patch_size, x0:x0+cfg.patch_size] += weight

    probs = prob_sum / weight_sum.clamp_min(1e-6).unsqueeze(0)
    oh, ow = original_hw
    probs = probs[:, :oh, :ow].cpu().numpy()
    pred = probs.argmax(axis=0).astype(np.uint8)
    return probs, pred


def binary_segmentation_metrics(
    target: np.ndarray,
    pred: np.ndarray,
    prob_change: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    y = target.astype(np.uint8).ravel()
    p = pred.astype(np.uint8).ravel()
    cm = confusion_matrix(y, p, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    iou = tp / max(tp + fp + fn, 1)
    out = {
        "accuracy": float(accuracy_score(y, p)),
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "change_precision": float(precision),
        "change_recall": float(recall),
        "specificity": float(specificity),
        "change_f1": float(f1),
        "change_iou": float(iou),
        "kappa": float(cohen_kappa_score(y, p)),
        "true_change_fraction": float(y.mean()),
        "pred_change_fraction": float(p.mean()),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }
    if prob_change is not None:
        pc = np.clip(prob_change.astype(np.float64), 1e-7, 1 - 1e-7)
        entropy = -(pc * np.log(pc) + (1 - pc) * np.log(1 - pc))
        out.update(
            {
                "mean_predictive_entropy": float(entropy.mean()),
                "p95_predictive_entropy": float(np.quantile(entropy, 0.95)),
                "mean_change_probability": float(pc.mean()),
            }
        )
    return out


def scene_bootstrap_ci(
    values: Sequence[float],
    repeats: int,
    seed: int,
) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    samples = rng.choice(arr, size=(repeats, len(arr)), replace=True).mean(axis=1)
    return float(arr.mean()), float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def paired_scene_bootstrap(
    merged: pd.DataFrame,
    value_col: str,
    repeats: int,
    seed: int,
) -> Tuple[float, float, float, int]:
    diff = (merged[f"{value_col}_a"] - merged[f"{value_col}_b"]).to_numpy(dtype=float)
    mean, lo, hi = scene_bootstrap_ci(diff, repeats, seed)
    return mean, lo, hi, len(diff)


# =============================================================================
# 8. Training and dev-scene checkpoint selection
# =============================================================================

def make_train_loader(
    cfg: Config,
    scene_cache: Mapping[str, Mapping[str, object]],
    records: Sequence[Mapping[str, object]],
) -> DataLoader:
    ds = OSCDDensePatchDataset(
        scene_cache,
        records,
        cfg.patch_size,
        augment=cfg.random_flip_rotate,
    )
    gen = torch.Generator().manual_seed(cfg.seed)
    return DataLoader(
        ds,
        batch_size=cfg.train_batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=gen,
    )


def aggregate_component_logs(component_sums: Dict[str, float], n_batches: int) -> Dict[str, float]:
    return {k: v / max(n_batches, 1) for k, v in component_sums.items()}


def train_one_epoch(
    method: str,
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    class_weights: torch.Tensor,
    cfg: Config,
    device: torch.device,
    epoch_index: int,
    total_epochs: int,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_pixels = 0
    component_sums: Dict[str, float] = {}
    all_tp = all_tn = all_fp = all_fn = 0
    start = time.time()
    amp_enabled = bool(cfg.use_amp and device.type == "cuda")
    train_gen = torch.Generator(device=device).manual_seed(
        cfg_seed_hash(cfg.seed, "matched_training_shift", epoch_index)
    )

    for x, y, _scene in tqdm(loader, desc=f"train {method} e{epoch_index+1}", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        ctx = torch.amp.autocast(device_type="cuda", enabled=amp_enabled) if device.type == "cuda" else nullcontext()
        with ctx:
            loss, components = compute_method_loss(
                method,
                model,
                x,
                y,
                class_weights,
                cfg,
                epoch_index,
                total_epochs,
                train_gen,
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.gradient_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            pred = model(x).argmax(dim=1)
            yt, yp = y.view(-1), pred.view(-1)
            all_tp += int(((yt == 1) & (yp == 1)).sum())
            all_tn += int(((yt == 0) & (yp == 0)).sum())
            all_fp += int(((yt == 0) & (yp == 1)).sum())
            all_fn += int(((yt == 1) & (yp == 0)).sum())

        pixels = int(y.numel())
        total_loss += float(loss.detach()) * pixels
        total_pixels += pixels
        for k, v in components.items():
            component_sums[k] = component_sums.get(k, 0.0) + float(v)

    precision = all_tp / max(all_tp + all_fp, 1)
    recall = all_tp / max(all_tp + all_fn, 1)
    change_f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    specificity = all_tn / max(all_tn + all_fp, 1)
    return {
        "train_loss": total_loss / max(total_pixels, 1),
        "train_change_f1": float(change_f1),
        "train_change_recall": float(recall),
        "train_specificity": float(specificity),
        "epoch_seconds": float(time.time() - start),
        **aggregate_component_logs(component_sums, len(loader)),
    }


def evaluate_dev_selection(
    model: nn.Module,
    scene_cache: Mapping[str, Mapping[str, object]],
    dev_scenes: Sequence[str],
    cfg: Config,
    device: torch.device,
    epoch_key: str,
) -> Dict[str, float]:
    clean_values: List[float] = []
    shifted_values: List[float] = []
    rows: List[Dict[str, object]] = []

    for scene in dev_scenes:
        data = scene_cache[scene]
        probs, pred = predict_full_scene(
            model,
            np.asarray(data["x1"]),
            np.asarray(data["x2"]),
            cfg,
            device,
            deterministic_key=f"dev_fixed|{scene}|clean",
        )
        m = binary_segmentation_metrics(np.asarray(data["mask"]), pred, probs[1])
        clean_values.append(m["change_f1"])
        rows.append({"scene": scene, "condition": "clean", **m})

        for corruption in cfg.selection_corruptions:
            probs, pred = predict_full_scene(
                model,
                np.asarray(data["x1"]),
                np.asarray(data["x2"]),
                cfg,
                device,
                corruption=corruption,
                severity="moderate",
                deterministic_key=f"dev_fixed|{scene}|{corruption}|moderate",
            )
            m = binary_segmentation_metrics(np.asarray(data["mask"]), pred, probs[1])
            shifted_values.append(m["change_f1"])
            rows.append({"scene": scene, "condition": f"{corruption}_moderate", **m})

    clean_mean = float(np.mean(clean_values))
    shifted_mean = float(np.mean(shifted_values)) if shifted_values else clean_mean
    score = cfg.selection_clean_weight * clean_mean + (1 - cfg.selection_clean_weight) * shifted_mean
    return {
        "dev_clean_change_f1": clean_mean,
        "dev_moderate_change_f1": shifted_mean,
        "dev_selection_score": float(score),
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[ReduceLROnPlateau],
    epoch: int,
    metrics: Mapping[str, object],
    cfg: Config,
    method: str,
) -> None:
    payload = {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "scheduler_state": scheduler.state_dict() if scheduler is not None else None,
        "epoch": int(epoch),
        "metrics": dict(metrics),
        "config": asdict(cfg),
        "method": method,
        "model_class": model.__class__.__name__,
    }
    torch.save(payload, path)


def save_training_plot(history: pd.DataFrame, path: Path, method: str) -> None:
    if history.empty:
        return
    fig = plt.figure(figsize=(7, 4.5))
    ax = fig.add_subplot(111)
    ax.plot(history["epoch"], history["train_change_f1"], marker="o", label="train patch change-F1")
    selected = history.dropna(subset=["dev_selection_score"])
    if not selected.empty:
        ax.plot(selected["epoch"], selected["dev_clean_change_f1"], marker="s", label="dev full-scene clean F1")
        ax.plot(selected["epoch"], selected["dev_moderate_change_f1"], marker="^", label="dev full-scene moderate F1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Change-class F1")
    ax.set_title(method)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def train_shared_warm_start(
    cfg: Config,
    train_loader: DataLoader,
    scene_cache: Mapping[str, Mapping[str, object]],
    dev_scenes: Sequence[str],
    class_weights: torch.Tensor,
    dirs: Mapping[str, Path],
    device: torch.device,
) -> Path:
    set_seed(cfg.seed, cfg.deterministic_torch)
    model = build_model(cfg).to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.warmup_learning_rate, weight_decay=cfg.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg.use_amp and device.type == "cuda"))
    history: List[Dict[str, float]] = []
    best_score = -float("inf")
    best_path = dirs["checkpoints"] / "shared_clean_warm_start_best.pt"

    for epoch in range(cfg.warmup_epochs):
        row = train_one_epoch(
            "standard", model, train_loader, optimizer, scaler, class_weights,
            cfg, device, epoch, cfg.warmup_epochs,
        )
        dev = evaluate_dev_selection(
            model, scene_cache, dev_scenes, cfg, device, epoch_key=f"warmup_{epoch+1}"
        )
        row.update(dev)
        row.update({"epoch": epoch + 1, "lr": optimizer.param_groups[0]["lr"]})
        history.append(row)
        scheduler.step(dev["dev_selection_score"])
        print(
            f"[warmup] epoch={epoch+1}/{cfg.warmup_epochs} "
            f"trainF1={row['train_change_f1']:.4f} "
            f"devClean={dev['dev_clean_change_f1']:.4f} "
            f"devShift={dev['dev_moderate_change_f1']:.4f}"
        )
        if dev["dev_selection_score"] > best_score:
            best_score = dev["dev_selection_score"]
            save_checkpoint(best_path, model, optimizer, scheduler, epoch + 1, dev, cfg, "shared_warmup")

    hist = pd.DataFrame(history)
    hist.to_csv(dirs["results"] / "shared_warmup_history.csv", index=False)
    save_training_plot(hist, dirs["figures"] / "shared_warmup_training_curve.png", "shared warm-up")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_path


def train_method_branch(
    method: str,
    warm_start_path: Path,
    cfg: Config,
    train_loader: DataLoader,
    scene_cache: Mapping[str, Mapping[str, object]],
    dev_scenes: Sequence[str],
    class_weights: torch.Tensor,
    dirs: Mapping[str, Path],
    device: torch.device,
) -> Tuple[Path, pd.DataFrame, Dict[str, object]]:
    set_seed(cfg.seed, cfg.deterministic_torch)
    model = build_model(cfg).to(device)
    warm = torch.load(warm_start_path, map_location=device)
    model.load_state_dict(warm["model_state"])

    optimizer = AdamW(model.parameters(), lr=cfg.branch_learning_rate, weight_decay=cfg.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg.use_amp and device.type == "cuda"))

    best_path = dirs["checkpoints"] / f"{method}_best.pt"
    last_path = dirs["checkpoints"] / f"{method}_last.pt"
    best_score = -float("inf")
    best_epoch = 0
    patience = 0
    history: List[Dict[str, float]] = []
    branch_start = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(cfg.branch_epochs):
        row = train_one_epoch(
            method, model, train_loader, optimizer, scaler, class_weights,
            cfg, device, epoch, cfg.branch_epochs,
        )
        dev = {
            "dev_clean_change_f1": np.nan,
            "dev_moderate_change_f1": np.nan,
            "dev_selection_score": np.nan,
        }
        if (epoch + 1) % cfg.dev_selection_every == 0 or epoch == cfg.branch_epochs - 1:
            dev = evaluate_dev_selection(
                model, scene_cache, dev_scenes, cfg, device,
                epoch_key=f"{method}_{epoch+1}",
            )
            scheduler.step(dev["dev_selection_score"])
            if dev["dev_selection_score"] > best_score:
                best_score = dev["dev_selection_score"]
                best_epoch = epoch + 1
                patience = 0
                save_checkpoint(best_path, model, optimizer, scheduler, epoch + 1, dev, cfg, method)
            else:
                patience += 1
        row.update(dev)
        row.update({"epoch": epoch + 1, "lr": optimizer.param_groups[0]["lr"]})
        history.append(row)
        print(
            f"[{method}] epoch={epoch+1}/{cfg.branch_epochs} "
            f"trainF1={row['train_change_f1']:.4f} "
            f"devScore={row['dev_selection_score'] if np.isfinite(row['dev_selection_score']) else float('nan'):.4f}"
        )
        if (
            epoch + 1 >= cfg.minimum_branch_epochs_before_stopping
            and patience >= cfg.early_stopping_patience
        ):
            print(f"[{method}] early stopping after epoch {epoch+1}")
            break

    save_checkpoint(last_path, model, optimizer, scheduler, len(history), history[-1], cfg, method)
    hist = pd.DataFrame(history)
    hist.to_csv(dirs["results"] / f"{method}_history.csv", index=False)
    save_training_plot(hist, dirs["figures"] / f"{method}_training_curve.png", method)
    resource = {
        "method": method,
        "best_epoch": int(best_epoch),
        "best_dev_selection_score": float(best_score),
        "branch_seconds": float(time.time() - branch_start),
        "peak_gpu_memory_mb": float(torch.cuda.max_memory_allocated() / 1024**2) if torch.cuda.is_available() else 0.0,
        "parameters": int(count_parameters(model)),
    }
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_path, hist, resource


# =============================================================================
# 9. Official-test full evaluation, masks, CIs and figures
# =============================================================================

def condition_list(cfg: Config) -> List[Tuple[str, Optional[str], Optional[str]]]:
    conditions: List[Tuple[str, Optional[str], Optional[str]]] = [("clean", None, None)]
    for severity in cfg.evaluation_severities:
        for corruption in cfg.corruption_types:
            conditions.append((f"{corruption}_{severity}", corruption, severity))
    return conditions


def save_mask_png(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255)).save(path)


def evaluate_model_suite(
    method: str,
    checkpoint_path: Path,
    cfg: Config,
    scene_cache: Mapping[str, Mapping[str, object]],
    test_scenes: Sequence[str],
    dirs: Mapping[str, Path],
    device: torch.device,
) -> pd.DataFrame:
    model = build_model(cfg).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    rows: List[Dict[str, object]] = []

    for condition, corruption, severity in condition_list(cfg):
        print(f"[evaluate] {method}: {condition}")
        for scene in tqdm(test_scenes, leave=False):
            data = scene_cache[scene]
            probs, pred = predict_full_scene(
                model,
                np.asarray(data["x1"]),
                np.asarray(data["x2"]),
                cfg,
                device,
                corruption=corruption,
                severity=severity,
                deterministic_key=f"test_fixed|{scene}|{condition}",
            )
            metrics = binary_segmentation_metrics(np.asarray(data["mask"]), pred, probs[1])
            rows.append(
                {
                    "method": method,
                    "scene": scene,
                    "condition": condition,
                    "corruption": corruption or "clean",
                    "severity": severity or "clean",
                    **metrics,
                }
            )
            if cfg.save_prediction_masks:
                save_mask_png(
                    pred,
                    dirs["masks"] / method / condition / f"{scene}_prediction.png",
                )
                # Ground truth saved once for convenient qualitative inspection.
                gt_path = dirs["masks"] / "ground_truth" / f"{scene}_ground_truth.png"
                if not gt_path.exists():
                    save_mask_png(np.asarray(data["mask"]), gt_path)
            if cfg.save_probability_maps:
                prob_path = dirs["probabilities"] / method / condition / f"{scene}.npz"
                prob_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(prob_path, change_probability=probs[1].astype(np.float16))

    df = pd.DataFrame(rows)
    df.to_csv(dirs["results"] / f"{method}_official_test_scene_metrics.csv", index=False)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return df


def summarise_scene_metrics(all_scene_df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    rows: List[Dict[str, object]] = []
    for (method, condition, corruption, severity), group in all_scene_df.groupby(
        ["method", "condition", "corruption", "severity"], sort=False
    ):
        row: Dict[str, object] = {
            "method": method,
            "condition": condition,
            "corruption": corruption,
            "severity": severity,
            "n_scenes": int(group["scene"].nunique()),
        }
        for metric in (
            "change_f1", "change_iou", "change_precision", "change_recall",
            "specificity", "balanced_accuracy", "kappa", "mean_predictive_entropy",
        ):
            mean, lo, hi = scene_bootstrap_ci(
                group[metric].to_numpy(), cfg.bootstrap_repeats,
                cfg_seed_hash(cfg.seed, method, condition, metric),
            )
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci_low"] = lo
            row[f"{metric}_ci_high"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def paired_method_comparisons(all_scene_df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    comparisons = [("hcat", "physaug"), ("hcat", "standard"), ("hcat", "pgdat")]
    rows: List[Dict[str, object]] = []
    for condition in all_scene_df["condition"].unique():
        cond = all_scene_df[all_scene_df["condition"] == condition]
        for a, b in comparisons:
            ga = cond[cond["method"] == a][["scene", "change_f1", "change_iou"]]
            gb = cond[cond["method"] == b][["scene", "change_f1", "change_iou"]]
            if ga.empty or gb.empty:
                continue
            merged = ga.merge(gb, on="scene", suffixes=("_a", "_b"))
            for metric in ("change_f1", "change_iou"):
                mean, lo, hi, n = paired_scene_bootstrap(
                    merged, metric, cfg.bootstrap_repeats,
                    cfg_seed_hash(cfg.seed, condition, a, b, metric),
                )
                rows.append(
                    {
                        "condition": condition,
                        "method_a": a,
                        "method_b": b,
                        "metric": metric,
                        "mean_paired_difference_a_minus_b": mean,
                        "ci_low": lo,
                        "ci_high": hi,
                        "n_scenes": n,
                    }
                )
    return pd.DataFrame(rows)


def save_robustness_profile(summary: pd.DataFrame, path: Path) -> None:
    if summary.empty:
        return
    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_subplot(111)
    order = summary["condition"].drop_duplicates().tolist()
    x = np.arange(len(order))
    for method, g in summary.groupby("method"):
        vals = g.set_index("condition").reindex(order)["change_f1_mean"].to_numpy()
        ax.plot(x, vals, marker="o", label=method)
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=45, ha="right")
    ax.set_ylabel("Mean full-scene change F1")
    ax.set_title("Official OSCD test robustness profile")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def make_qualitative_figure(
    cfg: Config,
    all_scene_df: pd.DataFrame,
    scene_cache: Mapping[str, Mapping[str, object]],
    test_scenes: Sequence[str],
    dirs: Mapping[str, Path],
) -> None:
    if not cfg.save_qualitative_figures or all_scene_df.empty:
        return
    preferred = "brasilia" if "brasilia" in test_scenes else test_scenes[0]
    conditions = ["clean"]
    moderate = [c for c in all_scene_df["condition"].unique() if c.endswith("_moderate")]
    if moderate:
        conditions.append(moderate[0])
    methods = [m for m in cfg.methods if m in all_scene_df["method"].unique()]

    data = scene_cache[preferred]
    t2_rgb = sentinel_rgb(torch.from_numpy(np.asarray(data["x2"])).float())
    gt = np.asarray(data["mask"])
    fig, axes = plt.subplots(len(conditions), len(methods) + 2, figsize=(3.2 * (len(methods)+2), 3.2 * len(conditions)))
    if len(conditions) == 1:
        axes = np.asarray([axes])
    for r, condition in enumerate(conditions):
        axes[r, 0].imshow(t2_rgb)
        axes[r, 0].set_title(f"{preferred} T2")
        axes[r, 1].imshow(gt, cmap="gray")
        axes[r, 1].set_title("Ground truth")
        for c, method in enumerate(methods, start=2):
            p = dirs["masks"] / method / condition / f"{preferred}_prediction.png"
            if p.exists():
                pred = np.asarray(Image.open(p)) > 0
                axes[r, c].imshow(pred, cmap="gray")
            axes[r, c].set_title(f"{method}\n{condition}")
        for ax in axes[r]:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(dirs["figures"] / "dense_qualitative_predictions.png", dpi=180)
    plt.close(fig)


# =============================================================================
# 10. Main experiment
# =============================================================================

def run_experiment(cfg: Config = CFG) -> Path:
    mount_google_drive()
    set_seed(cfg.seed, cfg.deterministic_torch)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dirs = create_run_dirs(cfg)
    save_environment(dirs, cfg, device)
    save_json(SEVERITY_TABLE, dirs["root"] / "severity_table.json")

    print("=" * 88)
    print("OSCD HCAT DENSE FAITHFUL RECOVERY V2.4")
    print("Device:", device)
    print("Quick start:", cfg.quick_start)
    print("Run folder:", dirs["root"])
    print("=" * 88)

    root = Path(cfg.oscd_root)
    if not root.exists():
        raise FileNotFoundError(f"OSCD root does not exist: {root}")
    scene_meta = discover_oscd_scenes(root)
    if not scene_meta:
        raise RuntimeError(f"No OSCD scenes discovered under {root}")
    train_scenes, dev_scenes, test_scenes = resolve_scene_split(cfg, scene_meta)
    save_json(
        {"train_scenes": train_scenes, "dev_scenes": dev_scenes, "test_scenes": test_scenes},
        dirs["root"] / "scene_split.json",
    )
    print("Train scenes:", train_scenes)
    print("Dev scenes  :", dev_scenes)
    print("Test scenes :", test_scenes)

    selected = sorted(set(train_scenes + dev_scenes + test_scenes))
    scene_cache = load_scene_cache(scene_meta, selected)
    records = build_fixed_dense_records(cfg, scene_cache, train_scenes, dirs)
    warmup_loader = make_train_loader(cfg, scene_cache, records)

    class_weights_cpu, weight_audit = compute_change_class_weight(
        scene_cache, train_scenes, cfg.max_change_class_weight
    )
    save_json(weight_audit, dirs["root"] / "class_weight_audit.json")
    class_weights = class_weights_cpu.to(device)
    print("Class-weight audit:", weight_audit)

    model_probe = build_model(cfg)
    model_info = {
        "model": model_probe.__class__.__name__,
        "parameters": count_parameters(model_probe),
        "base": cfg.model_base,
        "channel_path": [
            26,
            cfg.model_base,
            cfg.model_base * 2,
            cfg.model_base * 4,
            cfg.model_base * 8,
            cfg.model_base * 16,
        ],
        "input_channels": 26,
        "input_interface": "concatenated 2 x 13-band pair",
        "output_classes": 2,
        "architecture_source": "recovered EncDec_LiRPA topology",
    }
    save_json(model_info, dirs["root"] / "model_info.json")
    print("Model:", model_info)
    del model_probe

    save_severity_visualisation(scene_cache, test_scenes[0], dirs, device)

    warm_start = train_shared_warm_start(
        cfg, warmup_loader, scene_cache, dev_scenes, class_weights, dirs, device
    )

    best_paths: Dict[str, Path] = {}
    resource_rows: List[Dict[str, object]] = []
    for method in cfg.methods:
        print("\n" + "=" * 80)
        print(f"Training branch: {method}")
        # A fresh loader plus set_seed() inside train_method_branch gives every
        # branch the same patch order and augmentation sequence.
        branch_loader = make_train_loader(cfg, scene_cache, records)
        best_path, _history, resource = train_method_branch(
            method,
            warm_start,
            cfg,
            branch_loader,
            scene_cache,
            dev_scenes,
            class_weights,
            dirs,
            device,
        )
        best_paths[method] = best_path
        resource_rows.append(resource)

    resource_df = pd.DataFrame(resource_rows)
    resource_df.to_csv(dirs["results"] / "training_resource_summary.csv", index=False)

    scene_frames: List[pd.DataFrame] = []
    for method, path in best_paths.items():
        scene_frames.append(
            evaluate_model_suite(
                method, path, cfg, scene_cache, test_scenes, dirs, device
            )
        )
    all_scene_df = pd.concat(scene_frames, ignore_index=True)
    all_scene_df.to_csv(dirs["results"] / "official_test_all_scene_metrics.csv", index=False)

    summary = summarise_scene_metrics(all_scene_df, cfg)
    summary.to_csv(dirs["results"] / "robustness_summary.csv", index=False)
    paired = paired_method_comparisons(all_scene_df, cfg)
    paired.to_csv(dirs["results"] / "paired_scene_bootstrap_differences.csv", index=False)

    # Compact paper-facing pivot for the primary change-F1 endpoint.
    pivot = summary.pivot(index="method", columns="condition", values="change_f1_mean")
    pivot.to_csv(dirs["results"] / "paper_facing_change_f1_pivot.csv")

    save_robustness_profile(summary, dirs["figures"] / "dense_robustness_profile.png")
    make_qualitative_figure(cfg, all_scene_df, scene_cache, test_scenes, dirs)

    final_summary = {
        "run_folder": str(dirs["root"]),
        "quick_start": cfg.quick_start,
        "methods": list(cfg.methods),
        "n_train_scenes": len(train_scenes),
        "n_dev_scenes": len(dev_scenes),
        "n_test_scenes": len(test_scenes),
        "official_test_scenes": test_scenes,
        "model_parameters": model_info["parameters"],
        "primary_metric": "full-scene change-class F1",
        "warning": (
            "faithful recovery experiment: inspect fixed-threshold HCAT-versus-PhysAug "
            "scene differences, convergence, flip rate, and qualitative masks"
            if cfg.quick_start else "full faithful-recovery configuration"
        ),
    }
    save_json(final_summary, dirs["root"] / "completed_run_summary.json")

    save_json(
        {
            "revision": "v2.4_faithful_recovery",
            "default_methods": list(cfg.methods),
            "shared_warmup_epochs": cfg.warmup_epochs,
            "branch_epochs": cfg.branch_epochs,
            "minimum_branch_epochs_before_stopping": (
                cfg.minimum_branch_epochs_before_stopping
            ),
            "patches_per_training_scene": {
                "positive_focused": cfg.train_positive_patches_per_scene,
                "background_focused": cfg.train_background_patches_per_scene,
            },
            "model": {
                "class": "EncDec_LiRPA",
                "base": cfg.model_base,
                "channel_path": model_info["channel_path"],
                "parameters": model_info["parameters"],
            },
            "standard_objective": "supervised(clean)",
            "physaug_objective": (
                f"{cfg.physaug_clean_weight:.2f} * supervised(clean) + "
                f"{1.0 - cfg.physaug_clean_weight:.2f} * supervised(perturbed)"
            ),
            "hcat_objective": (
                "supervised(clean) + lambda * mean(max(0, tau - "
                "margin_for_detached_clean_prediction(perturbed_logits)))"
            ),
            "hcat_lambda": cfg.hcat_lambda,
            "hcat_tau": cfg.hcat_tau,
            "hcat_k": cfg.hcat_k,
            "hcat_reduction": "global pixel mean, faithful to recovered trainer",
            "perturbation_amplitude_ramp_fraction": (
                cfg.perturbation_ramp_fraction
            ),
            "primary_threshold": 0.5,
            "matched_branch_loader_seed": True,
            "matched_training_shift_seed_between_physaug_and_hcat": True,
            "fixed_dev_corruptions_across_methods_and_epochs": True,
            "fixed_test_corruptions_across_methods": True,
            "pgd_default_status": (
                "implemented but excluded until faithful HCAT is assessed"
            ),
        },
        dirs["root"] / "v2_4_faithful_recovery_design.json",
    )

    print("\nCompleted. Primary outputs:")
    print(" ", dirs["results"] / "robustness_summary.csv")
    print(" ", dirs["results"] / "paired_scene_bootstrap_differences.csv")
    print(" ", dirs["figures"] / "dense_robustness_profile.png")
    print(" ", dirs["root"])
    return dirs["root"]


# =============================================================================
# 11. Lightweight local smoke test (does not access OSCD)
# =============================================================================

def _smoke_test() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = copy.deepcopy(CFG)
    cfg.use_amp = False

    model = build_model(cfg).to(device)
    x = torch.rand(2, 26, 128, 128, device=device)
    y = torch.randint(0, 2, (2, 128, 128), device=device)
    weights = torch.tensor([1.0, 2.0], device=device)

    logits = model(x)
    assert logits.shape == (2, 2, 128, 128)

    # Two-input compatibility with the recovered signature.
    logits_pair = model(x[:, :13], x[:, 13:])
    assert torch.allclose(logits, logits_pair, atol=1e-6, rtol=1e-5)

    sup, _ = supervised_segmentation_loss(
        logits,
        y,
        weights,
        cfg.dice_weight,
    )

    clean_pred = clean_prediction_argmax(logits)
    xp, corruption, amplitude = faithful_training_shift(
        x,
        torch.Generator(device=device).manual_seed(3),
        epoch_index=0,
        total_epochs=cfg.branch_epochs,
        cfg=cfg,
    )
    pert_logits = model(xp)
    hinge = faithful_hcat_hinge_loss(
        pert_logits,
        clean_pred,
        cfg.hcat_tau,
    )

    phys_loss, phys_log = compute_method_loss(
        "physaug",
        model,
        x,
        y,
        weights,
        cfg,
        0,
        cfg.branch_epochs,
        torch.Generator(device=device).manual_seed(7),
    )
    hcat_loss, hcat_log = compute_method_loss(
        "hcat",
        model,
        x,
        y,
        weights,
        cfg,
        0,
        cfg.branch_epochs,
        torch.Generator(device=device).manual_seed(7),
    )

    assert torch.isfinite(sup)
    assert torch.isfinite(hinge)
    assert torch.isfinite(phys_loss)
    assert torch.isfinite(hcat_loss)
    assert "pert_supervised" in phys_log
    assert "hcat_consistency_hinge" in hcat_log
    assert "clean_perturbed_flip_rate" in hcat_log
    assert 0.0 <= hcat_log["clean_perturbed_flip_rate"] <= 1.0
    assert 0.0 < amplitude <= 1.0
    assert corruption in ("drift", "illumination", "calibration", "blur")

    print(
        f"[smoke] OK | model={model.__class__.__name__} "
        f"params={count_parameters(model):,} "
        f"supervised={float(sup.detach()):.4f} "
        f"hinge={float(hinge.detach()):.4f} "
        f"physaug={float(phys_loss.detach()):.4f} "
        f"hcat={float(hcat_loss.detach()):.4f} "
        f"flip={hcat_log['clean_perturbed_flip_rate']:.4f}"
    )


if __name__ == "__main__":
    run_experiment(CFG)
