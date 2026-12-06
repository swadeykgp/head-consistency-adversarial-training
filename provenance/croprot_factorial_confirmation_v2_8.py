# -*- coding: utf-8 -*-
"""
CropRot temporal-shift confirmation v2.8
========================================

Compact secondary confirmation on the recovered crop-rotation dataset.

Methods
-------
standard : supervised(clean)
physaug  : 0.5 supervised(clean) + 0.5 supervised(shifted)
hcat     : supervised(clean) + faithful clean-decision consistency
hybrid   : PhysAug + faithful clean-decision consistency

Scientific boundary
-------------------
* The historical split is preserved:
    train: Iowa 2017, 2018, 2020, 2022
    test : Iowa 2019, 2021
* The incomplete Occitanie scene is excluded because it is absent from the
  supplied train/test lists and contains invalid imagery/dimension mismatch.
* All four historical training years are used.
* No CropRot test scene is used for hyperparameter, checkpoint, threshold, or
  corruption-strength selection.
* Architecture, physical-shift scales, lambda, tau, patch protocol, and branch
  schedule are transferred from the latest completed OSCD v2.6 experiment.
* A common 10-epoch clean warm start is trained from scratch on CropRot.
* Every branch then runs a fixed 18-epoch schedule; the final checkpoint is
  evaluated at threshold 0.5.
* Results are reported separately for 2019 and 2021, as a two-year macro mean,
  and as pooled pixels. With only two test scenes, no inferential confidence
  claim is made.

The dataset is auto-detected from either:
    /content/drive/MyDrive/CD_Verify/crop_rotation/
or:
    /content/drive/MyDrive/CD_Verify/crop_rotation.zip
"""

from __future__ import annotations

import copy
import dataclasses
import gc
import importlib.util
import json
import os
import random
import re
import shutil
import sys
import time
import zipfile
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm.auto import tqdm


# =============================================================================
# 0. User settings
# =============================================================================

V26_PARENT_DIR = (
    "/content/drive/MyDrive/CD_Verify/"
    "SPAICE_HCAT_FINAL_FACTORIAL_V2_6"
)
V26_RUN_DIR_OVERRIDE: Optional[str] = None

CROPROT_DIRECTORY = (
    "/content/drive/MyDrive/CD_Verify/crop_rotation"
)
CROPROT_ZIP = (
    "/content/drive/MyDrive/CD_Verify/crop_rotation.zip"
)
CROPROT_EXTRACT_DIR = "/content/croprot_v2_8_dataset"

OUTPUT_PARENT = (
    "/content/drive/MyDrive/CD_Verify/"
    "SPAICE_CROPROT_FACTORIAL_V2_8"
)

WARMUP_EPOCHS = 10
WARMUP_LR = 3e-4
BRANCH_LR = 7.5e-5
WEIGHT_DECAY = 5e-4
GRAD_CLIP = 5.0
SEED = 2489


# =============================================================================
# 1. General utilities and source loading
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
    raise TypeError(f"Cannot serialize {type(value)}")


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


def resolve_completed_v26_run() -> Path:
    if V26_RUN_DIR_OVERRIDE is not None:
        p = Path(V26_RUN_DIR_OVERRIDE)
        if not p.exists():
            raise FileNotFoundError(
                f"V26_RUN_DIR_OVERRIDE does not exist: {p}"
            )
        return p

    parent = Path(V26_PARENT_DIR)
    if not parent.exists():
        raise FileNotFoundError(
            f"v2.6 parent directory does not exist: {parent}"
        )
    candidates = []
    for p in parent.iterdir():
        if not p.is_dir():
            continue
        required = (
            p / "completed_final_factorial_summary.json",
            p / "final_trial_config.json",
            p / "final_factorial_protocol.json",
            p / "source",
        )
        if all(x.exists() for x in required):
            candidates.append(p)
    if not candidates:
        raise FileNotFoundError(
            "No completed v2.6 run found. Wait for the current rerun to finish "
            "or set V26_RUN_DIR_OVERRIDE."
        )
    candidates.sort(
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    print("[auto-detect] completed v2.6 run:", candidates[0])
    return candidates[0]


def resolve_source(run_dir: Path, token: str) -> Path:
    source_dir = run_dir / "source"
    for pattern in (
        f"*{token}*executed*.py",
        f"*{token}*.py",
        "*.py",
    ):
        matches = sorted(source_dir.glob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"No source file found in {source_dir}"
    )


def prepare_importable_source(
    source_path: Path,
    temporary_name: str,
) -> Path:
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
            clean = Path("/tmp") / temporary_name
            clean.write_text(
                "# Sanitized from Colab history.\n" + candidate,
                encoding="utf-8",
            )
            print("[source repair] importing:", clean)
            return clean
        raise direct_error


def import_module_from_path(
    source_path: Path,
    module_name: str,
    temporary_name: str,
):
    importable = prepare_importable_source(
        source_path,
        temporary_name,
    )
    spec = importlib.util.spec_from_file_location(
        module_name,
        importable,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {importable}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def reconstruct_v26_config(v26, path: Path):
    with path.open("r", encoding="utf-8") as f:
        raw = json.load(f)
    valid = {field.name for field in dataclasses.fields(v26.Config)}
    kwargs = {key: value for key, value in raw.items() if key in valid}
    cfg = v26.Config(**kwargs)
    cfg.quick_start = True
    cfg.methods = (
        "standard",
        "physaug",
        "hcat",
        "hybrid",
    )
    return cfg


def create_dirs(source_run: Path) -> Dict[str, Path]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = (
        Path(OUTPUT_PARENT)
        / f"croprot_confirmation_from_{source_run.name}_{stamp}"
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
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def save_current_source(dirs: Mapping[str, Path]) -> None:
    target = (
        dirs["source"]
        / "croprot_factorial_confirmation_v2_8_executed.py"
    )
    try:
        if "__file__" in globals() and Path(__file__).exists():
            shutil.copy2(Path(__file__), target)
            return
    except Exception:
        pass

    try:
        history = globals().get("In", [])
        matches = [
            str(cell)
            for cell in history
            if isinstance(cell, str)
            and "CropRot temporal-shift confirmation v2.8" in cell
        ]
        if not matches:
            raise RuntimeError("Current v2.8 cell not found.")
        current = matches[-1]
        marker = "from __future__ import annotations"
        if marker in current:
            current = (
                "# -*- coding: utf-8 -*-\n"
                + current[current.index(marker):]
            )
        compile(current, str(target), "exec")
        target.write_text(current, encoding="utf-8")
    except Exception as exc:
        target.write_text(
            f"# Source snapshot unavailable: {exc}\n",
            encoding="utf-8",
        )


# =============================================================================
# 2. CropRot dataset resolution and audit
# =============================================================================

def contains_split_files(path: Path) -> bool:
    return (
        (path / "train.txt").exists()
        and (path / "test.txt").exists()
    )


def resolve_croprot_root() -> Path:
    directory = Path(CROPROT_DIRECTORY)
    if contains_split_files(directory):
        return directory
    if contains_split_files(directory / "crop_rotation"):
        return directory / "crop_rotation"

    zip_path = Path(CROPROT_ZIP)
    if not zip_path.exists():
        raise FileNotFoundError(
            "CropRot was not found as a directory or ZIP. Checked:\n"
            f"  {directory}\n  {zip_path}"
        )

    extract = Path(CROPROT_EXTRACT_DIR)
    marker = extract / ".extraction_complete"
    if not marker.exists():
        if extract.exists():
            shutil.rmtree(extract)
        extract.mkdir(parents=True, exist_ok=True)
        print("[CropRot] extracting:", zip_path)
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(extract)
        marker.write_text("complete\n", encoding="utf-8")

    if contains_split_files(extract):
        return extract
    if contains_split_files(extract / "crop_rotation"):
        return extract / "crop_rotation"
    raise RuntimeError(
        f"Extracted ZIP has no usable split files under {extract}"
    )


def parse_scene_list(path: Path) -> List[str]:
    text = path.read_text(encoding="utf-8").strip()
    return [
        token.strip()
        for token in text.replace("\n", ",").split(",")
        if token.strip()
    ]


def build_croprot_scene_meta(
    root: Path,
    scene_names: Sequence[str],
) -> Dict[str, Dict[str, str]]:
    meta: Dict[str, Dict[str, str]] = {}
    for scene in scene_names:
        scene_dir = root / scene
        img1 = scene_dir / "imgs_1"
        img2 = scene_dir / "imgs_2"
        mask = scene_dir / "cm" / "cm.png"
        if not img1.exists() or not img2.exists() or not mask.exists():
            raise FileNotFoundError(
                f"Incomplete CropRot scene: {scene_dir}"
            )
        meta[scene] = {
            "scene_dir": str(scene_dir),
            "img1_dir": str(img1),
            "img2_dir": str(img2),
            "mask_file": str(mask),
        }
    return meta


def save_dataset_audit(
    v24,
    root: Path,
    scene_cache,
    train_scenes,
    test_scenes,
    dirs,
) -> pd.DataFrame:
    rows = []
    for scene in train_scenes + test_scenes:
        data = scene_cache[scene]
        x1 = np.asarray(data["x1"])
        x2 = np.asarray(data["x2"])
        mask = np.asarray(data["mask"])
        b8a_index = v24.BAND_ORDER.index("B8A")
        rows.append(
            {
                "scene": scene,
                "split": (
                    "train"
                    if scene in train_scenes
                    else "test"
                ),
                "height": int(mask.shape[0]),
                "width": int(mask.shape[1]),
                "changed_pixels": int(mask.sum()),
                "changed_fraction": float(mask.mean()),
                "x1_min": float(x1.min()),
                "x1_max": float(x1.max()),
                "x2_min": float(x2.min()),
                "x2_max": float(x2.max()),
                "b8a_t1_std": float(
                    x1[b8a_index].std()
                ),
                "b8a_t2_std": float(
                    x2[b8a_index].std()
                ),
            }
        )
    audit = pd.DataFrame(rows)
    audit.to_csv(
        dirs["results"] / "croprot_dataset_audit.csv",
        index=False,
    )
    save_json(
        {
            "root": str(root),
            "train_scenes": train_scenes,
            "test_scenes": test_scenes,
            "excluded_occitanie": True,
            "exclusion_reason": (
                "not present in supplied train/test lists; invalid zero/binary "
                "imagery and image-mask dimension mismatch"
            ),
            "mask_conversion": "mask != 0",
            "normalization": (
                "divide raw Sentinel-like values by 10000 when raw max > 2, "
                "then clip to [0,1]"
            ),
        },
        dirs["root"] / "croprot_dataset_protocol.json",
    )
    return audit


# =============================================================================
# 3. Fixed warm-up and branch training
# =============================================================================

def save_simple_checkpoint(
    path: Path,
    model: nn.Module,
    epoch: int,
    method: str,
    cfg,
    extra: Optional[Mapping[str, object]] = None,
) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "epoch": int(epoch),
            "method": method,
            "config": dataclasses.asdict(cfg),
            "extra": dict(extra or {}),
        },
        path,
    )


def train_fixed_schedule(
    v24,
    v26,
    method: str,
    model: nn.Module,
    loader,
    class_weights: torch.Tensor,
    cfg,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    dirs,
    stage_name: str,
) -> Tuple[nn.Module, pd.DataFrame, Dict[str, object]]:
    set_seed(SEED, cfg.deterministic_torch)
    optimizer = AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=bool(
            cfg.use_amp and device.type == "cuda"
        ),
    )
    history: List[Dict[str, float]] = []
    start = time.time()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(epochs):
        row = v26.train_one_epoch(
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
        row.update(
            {
                "epoch": epoch + 1,
                "lr": optimizer.param_groups[0]["lr"],
                "stage": stage_name,
            }
        )
        history.append(row)
        print(
            f"[{stage_name}:{method}] "
            f"epoch={epoch + 1}/{epochs} "
            f"trainF1={row['train_change_f1']:.4f} "
            f"loss={row['train_loss']:.4f}"
        )

    history_df = pd.DataFrame(history)
    resource = {
        "method": method,
        "stage": stage_name,
        "epochs": int(epochs),
        "seconds": float(time.time() - start),
        "peak_gpu_memory_mb": (
            float(
                torch.cuda.max_memory_allocated()
                / 1024**2
            )
            if torch.cuda.is_available()
            else 0.0
        ),
        "parameters": int(v24.count_parameters(model)),
        "forward_passes_per_batch": (
            1 if method == "standard" else 2
        ),
        "iterative_inner_maximisation": False,
    }
    return model, history_df, resource


def save_training_curve(
    history: pd.DataFrame,
    method: str,
    path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.plot(
        history["epoch"],
        history["train_change_f1"],
        marker="o",
        label="train patch change-F1",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Change F1")
    ax.set_title(f"CropRot: {method}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


# =============================================================================
# 4. Held-out-year evaluation
# =============================================================================

def confusion_metrics(
    tp: int,
    tn: int,
    fp: int,
    fn: int,
) -> Dict[str, float]:
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)
    f1 = (
        2 * precision * recall
        / max(precision + recall, 1e-12)
    )
    iou = tp / max(tp + fp + fn, 1)
    balanced = 0.5 * (recall + specificity)
    total = tp + tn + fp + fn
    p0 = (tp + tn) / max(total, 1)
    pe = (
        (tp + fp) * (tp + fn)
        + (tn + fp) * (tn + fn)
    ) / max(total * total, 1)
    kappa = (
        (p0 - pe) / max(1.0 - pe, 1e-12)
    )
    return {
        "change_precision": float(precision),
        "change_recall": float(recall),
        "change_f1": float(f1),
        "change_iou": float(iou),
        "specificity": float(specificity),
        "balanced_accuracy": float(balanced),
        "kappa": float(kappa),
    }


def save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(
        mask.astype(np.uint8) * 255
    ).save(path)


def evaluate_croprot_method(
    v24,
    v26,
    method: str,
    checkpoint: Path,
    cfg,
    scene_cache,
    test_scenes,
    dirs,
    device,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    model = v24.build_model(cfg).to(device)
    payload = torch_load(checkpoint, device)
    model.load_state_dict(payload["model_state"])
    model.eval()

    rows = []
    pooled_tp = pooled_tn = pooled_fp = pooled_fn = 0

    for scene in test_scenes:
        data = scene_cache[scene]
        probs, pred = v26.predict_full_scene_recipe(
            v24,
            model,
            np.asarray(data["x1"]),
            np.asarray(data["x2"]),
            cfg,
            device,
            recipe=(),
            deterministic_key=f"croprot_test|{scene}|clean",
        )
        target = np.asarray(data["mask"])
        metrics = v24.binary_segmentation_metrics(
            target,
            pred,
            probs[1],
        )
        rows.append(
            {
                "method": method,
                "scene": scene,
                "year": int(scene.rsplit("_", 1)[-1]),
                "changed_fraction": float(target.mean()),
                **metrics,
            }
        )

        pooled_tp += int(
            ((target == 1) & (pred == 1)).sum()
        )
        pooled_tn += int(
            ((target == 0) & (pred == 0)).sum()
        )
        pooled_fp += int(
            ((target == 0) & (pred == 1)).sum()
        )
        pooled_fn += int(
            ((target == 1) & (pred == 0)).sum()
        )

        save_mask(
            pred,
            dirs["masks"]
            / method
            / f"{scene}_prediction.png",
        )
        gt_path = (
            dirs["masks"]
            / "ground_truth"
            / f"{scene}_ground_truth.png"
        )
        if not gt_path.exists():
            save_mask(target, gt_path)

    scene_df = pd.DataFrame(rows)
    pooled = confusion_metrics(
        pooled_tp,
        pooled_tn,
        pooled_fp,
        pooled_fn,
    )
    pooled.update(
        {
            "method": method,
            "pooled_tp": pooled_tp,
            "pooled_tn": pooled_tn,
            "pooled_fp": pooled_fp,
            "pooled_fn": pooled_fn,
        }
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return scene_df, pooled


def save_macro_figure(
    macro_df: pd.DataFrame,
    path: Path,
) -> None:
    order = [
        method
        for method in (
            "standard",
            "physaug",
            "hcat",
            "hybrid",
        )
        if method in macro_df["method"].unique()
    ]
    sdf = macro_df.set_index("method").reindex(order)

    fig, ax = plt.subplots(figsize=(7.5, 4.7))
    x = np.arange(len(order))
    ax.bar(
        x,
        sdf["macro_mean_change_f1"].to_numpy(),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylabel("Mean held-out-year change F1")
    ax.set_title("CropRot temporal-shift confirmation")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_yearwise_figure(
    scene_df: pd.DataFrame,
    path: Path,
) -> None:
    pivot = scene_df.pivot(
        index="method",
        columns="year",
        values="change_f1",
    )
    order = [
        method
        for method in (
            "standard",
            "physaug",
            "hcat",
            "hybrid",
        )
        if method in pivot.index
    ]
    years = sorted(pivot.columns)
    x = np.arange(len(order))
    width = 0.34

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    for index, year in enumerate(years):
        offset = (index - (len(years) - 1) / 2) * width
        ax.bar(
            x + offset,
            pivot.loc[order, year].to_numpy(),
            width,
            label=str(year),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylabel("Full-scene change F1")
    ax.set_title("CropRot held-out years")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(title="Test year")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_qualitative(
    v24,
    cfg,
    scene_cache,
    test_scenes,
    dirs,
) -> None:
    for scene in test_scenes:
        data = scene_cache[scene]
        rgb = v24.sentinel_rgb(
            torch.from_numpy(
                np.asarray(data["x2"])
            ).float()
        )
        panels = [
            ("T2", np.asarray(rgb)),
            ("Ground truth", np.asarray(data["mask"])),
        ]
        for method in cfg.methods:
            pred_path = (
                dirs["masks"]
                / method
                / f"{scene}_prediction.png"
            )
            panels.append(
                (
                    method,
                    np.asarray(
                        Image.open(pred_path)
                    ) > 0,
                )
            )

        fig, axes = plt.subplots(
            1,
            len(panels),
            figsize=(3.0 * len(panels), 3.3),
        )
        for ax, (title, image) in zip(axes, panels):
            ax.imshow(
                image,
                cmap="gray" if image.ndim == 2 else None,
            )
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle(scene)
        fig.tight_layout()
        fig.savefig(
            dirs["figures"]
            / f"qualitative_{scene}.png",
            dpi=180,
            bbox_inches="tight",
        )
        plt.close(fig)


# =============================================================================
# 5. Main
# =============================================================================

def run_croprot_confirmation() -> Path:
    mount_drive()
    set_seed(SEED)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    source_run = resolve_completed_v26_run()
    v26_source = resolve_source(source_run, "v2_6")
    v26 = import_module_from_path(
        v26_source,
        "oscd_hcat_v26_for_croprot",
        "oscd_hcat_v26_for_croprot.py",
    )

    with (
        source_run / "final_factorial_protocol.json"
    ).open("r", encoding="utf-8") as f:
        protocol = json.load(f)
    v24_run = Path(protocol["source_v2_4_run"])
    v24_source = v26.resolve_v24_source(v24_run)
    v24 = import_module_from_path(
        v24_source,
        "oscd_hcat_v24_for_croprot",
        "oscd_hcat_v24_for_croprot.py",
    )

    cfg = reconstruct_v26_config(
        v26,
        source_run / "final_trial_config.json",
    )
    dirs = create_dirs(source_run)
    save_current_source(dirs)
    shutil.copy2(v26_source, dirs["source"] / v26_source.name)
    shutil.copy2(v24_source, dirs["source"] / v24_source.name)

    root = resolve_croprot_root()
    train_scenes = parse_scene_list(root / "train.txt")
    test_scenes = parse_scene_list(root / "test.txt")
    all_scenes = train_scenes + test_scenes

    if any("occitanie" in scene.lower() for scene in all_scenes):
        raise RuntimeError(
            "The supplied split unexpectedly includes the invalid Occitanie scene."
        )

    print("=" * 92)
    print("CROPROT TEMPORAL-SHIFT CONFIRMATION V2.8")
    print("Device:", device)
    print("Source OSCD v2.6 run:", source_run)
    print("Dataset root:", root)
    print("Train:", train_scenes)
    print("Test:", test_scenes)
    print("Output:", dirs["root"])
    print("=" * 92)

    scene_meta = build_croprot_scene_meta(
        root,
        all_scenes,
    )
    scene_cache = v24.load_scene_cache(
        scene_meta,
        all_scenes,
    )
    audit = save_dataset_audit(
        v24,
        root,
        scene_cache,
        train_scenes,
        test_scenes,
        dirs,
    )
    print("\nDataset audit:")
    print(audit.to_string(index=False))

    records = v24.build_fixed_dense_records(
        cfg,
        scene_cache,
        train_scenes,
        dirs,
    )
    class_weights_cpu, weight_audit = (
        v24.compute_change_class_weight(
            scene_cache,
            train_scenes,
            cfg.max_change_class_weight,
        )
    )
    class_weights = class_weights_cpu.to(device)
    save_json(
        weight_audit,
        dirs["root"] / "class_weight_audit.json",
    )

    # Common clean warm start trained from scratch on all four train years.
    set_seed(SEED, cfg.deterministic_torch)
    warm_model = v24.build_model(cfg).to(device)
    warm_loader = v24.make_train_loader(
        cfg,
        scene_cache,
        records,
    )
    warm_model, warm_history, warm_resource = (
        train_fixed_schedule(
            v24,
            v26,
            "standard",
            warm_model,
            warm_loader,
            class_weights,
            cfg,
            device,
            epochs=WARMUP_EPOCHS,
            learning_rate=WARMUP_LR,
            weight_decay=WEIGHT_DECAY,
            dirs=dirs,
            stage_name="shared_clean_warmup",
        )
    )
    warm_path = (
        dirs["checkpoints"]
        / "shared_crop_clean_warm_start.pt"
    )
    save_simple_checkpoint(
        warm_path,
        warm_model,
        WARMUP_EPOCHS,
        "shared_clean_warmup",
        cfg,
    )
    warm_history.to_csv(
        dirs["results"]
        / "shared_clean_warmup_history.csv",
        index=False,
    )
    del warm_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    checkpoints: Dict[str, Path] = {}
    resource_rows = [warm_resource]

    for method in cfg.methods:
        print("\n" + "=" * 80)
        print("Training CropRot branch:", method)
        set_seed(SEED, cfg.deterministic_torch)
        model = v24.build_model(cfg).to(device)
        payload = torch_load(warm_path, device)
        model.load_state_dict(payload["model_state"])
        loader = v24.make_train_loader(
            cfg,
            scene_cache,
            records,
        )

        model, history, resource = train_fixed_schedule(
            v24,
            v26,
            method,
            model,
            loader,
            class_weights,
            cfg,
            device,
            epochs=cfg.branch_epochs,
            learning_rate=BRANCH_LR,
            weight_decay=WEIGHT_DECAY,
            dirs=dirs,
            stage_name="fixed_branch",
        )
        checkpoint = (
            dirs["checkpoints"]
            / f"{method}_final.pt"
        )
        save_simple_checkpoint(
            checkpoint,
            model,
            cfg.branch_epochs,
            method,
            cfg,
            extra={
                "checkpoint_policy": (
                    "fixed final epoch; no CropRot development or test selection"
                )
            },
        )
        checkpoints[method] = checkpoint
        history.to_csv(
            dirs["results"]
            / f"{method}_history.csv",
            index=False,
        )
        save_training_curve(
            history,
            method,
            dirs["figures"]
            / f"{method}_training_curve.png",
        )
        resource_rows.append(resource)

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    pd.DataFrame(resource_rows).to_csv(
        dirs["results"]
        / "training_resource_summary.csv",
        index=False,
    )

    scene_frames = []
    pooled_rows = []
    for method, checkpoint in checkpoints.items():
        scene_df, pooled = evaluate_croprot_method(
            v24,
            v26,
            method,
            checkpoint,
            cfg,
            scene_cache,
            test_scenes,
            dirs,
            device,
        )
        scene_frames.append(scene_df)
        pooled_rows.append(pooled)

    all_scene_df = pd.concat(
        scene_frames,
        ignore_index=True,
    )
    all_scene_df.to_csv(
        dirs["results"]
        / "croprot_heldout_year_scene_metrics.csv",
        index=False,
    )
    pooled_df = pd.DataFrame(pooled_rows)
    pooled_df.to_csv(
        dirs["results"]
        / "croprot_pooled_pixel_metrics.csv",
        index=False,
    )

    macro_rows = []
    for method, group in all_scene_df.groupby("method"):
        macro_rows.append(
            {
                "method": method,
                "test_years": ",".join(
                    str(year)
                    for year in sorted(group["year"])
                ),
                "macro_mean_change_f1": float(
                    group["change_f1"].mean()
                ),
                "macro_mean_change_iou": float(
                    group["change_iou"].mean()
                ),
                "macro_mean_balanced_accuracy": float(
                    group["balanced_accuracy"].mean()
                ),
                "minimum_year_change_f1": float(
                    group["change_f1"].min()
                ),
                "maximum_year_change_f1": float(
                    group["change_f1"].max()
                ),
            }
        )
    macro_df = pd.DataFrame(macro_rows)
    macro_df.to_csv(
        dirs["results"]
        / "croprot_macro_temporal_shift_summary.csv",
        index=False,
    )

    pair_rows = []
    for method_a, method_b in (
        ("hcat", "physaug"),
        ("hybrid", "physaug"),
        ("hcat", "standard"),
        ("physaug", "standard"),
    ):
        a = all_scene_df[
            all_scene_df["method"] == method_a
        ][["scene", "year", "change_f1"]]
        b = all_scene_df[
            all_scene_df["method"] == method_b
        ][["scene", "year", "change_f1"]]
        merged = a.merge(
            b,
            on=["scene", "year"],
            suffixes=("_a", "_b"),
            validate="one_to_one",
        )
        for _, row in merged.iterrows():
            pair_rows.append(
                {
                    "scene": row["scene"],
                    "year": int(row["year"]),
                    "method_a": method_a,
                    "method_b": method_b,
                    "change_f1_difference_a_minus_b": float(
                        row["change_f1_a"]
                        - row["change_f1_b"]
                    ),
                }
            )
        pair_rows.append(
            {
                "scene": "macro_mean_of_two_years",
                "year": -1,
                "method_a": method_a,
                "method_b": method_b,
                "change_f1_difference_a_minus_b": float(
                    merged["change_f1_a"].mean()
                    - merged["change_f1_b"].mean()
                ),
            }
        )
    pd.DataFrame(pair_rows).to_csv(
        dirs["results"]
        / "croprot_pairwise_year_differences.csv",
        index=False,
    )

    save_macro_figure(
        macro_df,
        dirs["figures"]
        / "croprot_macro_change_f1.png",
    )
    save_yearwise_figure(
        all_scene_df,
        dirs["figures"]
        / "croprot_yearwise_change_f1.png",
    )
    save_qualitative(
        v24,
        cfg,
        scene_cache,
        test_scenes,
        dirs,
    )

    save_json(
        {
            "revision": "v2.8_croprot_confirmation",
            "source_oscd_v2_6_run": str(source_run),
            "historical_train_scenes": train_scenes,
            "historical_test_scenes": test_scenes,
            "all_training_years_used": True,
            "crop_test_labels_used_for_training_selection": False,
            "crop_validation_split_created": False,
            "checkpoint_policy": (
                "fixed final epoch for every branch"
            ),
            "warmup_epochs": WARMUP_EPOCHS,
            "branch_epochs": cfg.branch_epochs,
            "threshold": 0.5,
            "oscd_selected_physical_shift_scales_reused": {
                corruption: cfg.challenge_scale(corruption)
                for corruption in cfg.corruption_types
            },
            "methods": list(cfg.methods),
            "interpretation_boundary": (
                "Secondary held-out-year confirmation with only two test "
                "scenes; report each year and the macro mean without an "
                "inferential significance claim."
            ),
        },
        dirs["root"] / "croprot_confirmation_protocol.json",
    )
    save_json(
        {
            "output_folder": str(dirs["root"]),
            "macro_summary": str(
                dirs["results"]
                / "croprot_macro_temporal_shift_summary.csv"
            ),
            "yearwise_metrics": str(
                dirs["results"]
                / "croprot_heldout_year_scene_metrics.csv"
            ),
            "pooled_metrics": str(
                dirs["results"]
                / "croprot_pooled_pixel_metrics.csv"
            ),
            "pairwise_differences": str(
                dirs["results"]
                / "croprot_pairwise_year_differences.csv"
            ),
        },
        dirs["root"] / "completed_croprot_summary.json",
    )

    print("\n" + "=" * 92)
    print("CROPROT CONFIRMATION COMPLETE")
    print("Output:", dirs["root"])
    print("\nPer-year results:")
    print(
        all_scene_df[
            [
                "method",
                "year",
                "change_f1",
                "change_iou",
                "balanced_accuracy",
            ]
        ].to_string(index=False)
    )
    print("\nTwo-year macro summary:")
    print(macro_df.to_string(index=False))
    print("=" * 92)
    return dirs["root"]


# =============================================================================
# 6. Local smoke test
# =============================================================================

def _smoke_test(
    v24_source: Optional[str] = None,
    v26_source: Optional[str] = None,
    local_zip: Optional[str] = None,
) -> None:
    if not v24_source or not v26_source or not local_zip:
        print("[smoke] skipped: local sources or ZIP not supplied")
        return

    v24 = import_module_from_path(
        Path(v24_source),
        "croprot_v24_smoke",
        "croprot_v24_smoke.py",
    )
    v26 = import_module_from_path(
        Path(v26_source),
        "croprot_v26_smoke",
        "croprot_v26_smoke.py",
    )
    cfg = copy.deepcopy(v26.CFG)
    cfg.use_amp = False

    extract = Path("/tmp/croprot_v2_8_smoke")
    if extract.exists():
        shutil.rmtree(extract)
    extract.mkdir(parents=True)
    with zipfile.ZipFile(local_zip, "r") as archive:
        archive.extractall(extract)
    root = extract / "crop_rotation"
    train = parse_scene_list(root / "train.txt")
    test = parse_scene_list(root / "test.txt")
    meta = build_croprot_scene_meta(
        root,
        [train[0], test[0]],
    )
    cache = v24.load_scene_cache(
        meta,
        [train[0], test[0]],
    )
    assert cache[train[0]]["x1"].shape[0] == 13
    assert cache[test[0]]["mask"].ndim == 2

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model = v24.build_model(cfg).to(device)
    x = torch.from_numpy(
        np.concatenate(
            [
                cache[train[0]]["x1"][:, :128, :128],
                cache[train[0]]["x2"][:, :128, :128],
            ],
            axis=0,
        )
    ).unsqueeze(0).float().to(device)
    y = torch.from_numpy(
        cache[train[0]]["mask"][:128, :128]
    ).unsqueeze(0).long().to(device)
    weights = torch.tensor(
        [1.0, 1.0],
        device=device,
    )
    loss, logs = v26.compute_factorial_loss(
        v24,
        "hybrid",
        model,
        x,
        y,
        weights,
        cfg,
        epoch_index=5,
        total_epochs=cfg.branch_epochs,
        generator=torch.Generator(
            device=device
        ).manual_seed(9),
    )
    assert torch.isfinite(loss)
    assert "hcat_consistency_hinge" in logs
    assert "pert_supervised" in logs
    print(
        "[smoke] OK | "
        f"train_scene={train[0]} "
        f"test_scene={test[0]} "
        f"shape={tuple(x.shape)} "
        f"hybrid_loss={float(loss.detach()):.4f}"
    )


if __name__ == "__main__":
    run_croprot_confirmation()
