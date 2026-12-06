# -*- coding: utf-8 -*-
"""
OSCD HCAT Threshold Calibration v2.3.1
====================================

Evaluation-only calibration for the already trained Dense v2.2 checkpoints.

Protocol
--------
1. Load Standard, PhysAug, and HCAT best checkpoints from one completed v2.2 run.
2. On development scenes only, sweep a shared threshold grid separately for
   each method.
3. Select the threshold maximizing:
       0.5 * mean clean scene F1
     + 0.5 * mean moderate-shift scene F1
   where moderate-shift F1 averages all four acquisition shifts.
4. Freeze the three thresholds.
5. Evaluate all ten official test scenes at both:
       a) fixed threshold 0.5
       b) development-calibrated threshold
6. Bootstrap uncertainty over scenes and save all CSVs, masks, and figures.

No model is retrained and no test labels are used for threshold selection.
The same deterministic corruption realization is used across methods.
"""

from __future__ import annotations

import dataclasses
import gc
import importlib.util
import json
import os
import platform
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import torch
from tqdm.auto import tqdm


# =============================================================================
# 0. USER SETTINGS
# =============================================================================

# Leave V22_RUN_DIR as None to auto-detect the latest completed v2.2 run.
V22_RUN_DIR: Optional[str] = None

V22_PARENT_DIR = (
    "/content/drive/MyDrive/CD_Verify/SPAICE_HCAT_DENSE_V2_2"
)

# Only needed when the executed source snapshot is absent from the run folder.
V22_SOURCE_OVERRIDE: Optional[str] = None

CALIBRATION_OUTPUT_PARENT = (
    "/content/drive/MyDrive/CD_Verify/SPAICE_HCAT_THRESHOLD_CALIBRATION"
)

METHODS: Tuple[str, ...] = ("standard", "physaug", "hcat")
THRESHOLDS = np.round(np.arange(0.10, 0.9001, 0.025), 3)

# Development threshold-selection objective.
SELECTION_CLEAN_WEIGHT = 0.50

# Save calibrated and fixed-0.5 masks for all official test scenes.
SAVE_TEST_MASKS = True

# Scene-bootstrap repeats.
BOOTSTRAP_REPEATS = 5000
SEED = 2489


# =============================================================================
# 1. Basic utilities
# =============================================================================

def mount_drive() -> None:
    try:
        from google.colab import drive  # type: ignore
        drive.mount("/content/drive")
    except Exception as exc:
        print(f"[Drive] mount skipped: {exc}")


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


def torch_load_payload(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def resolve_v22_run_dir() -> Path:
    if V22_RUN_DIR is not None:
        run_dir = Path(V22_RUN_DIR)
        if not run_dir.exists():
            raise FileNotFoundError(f"V22_RUN_DIR does not exist: {run_dir}")
        return run_dir

    parent = Path(V22_PARENT_DIR)
    if not parent.exists():
        raise FileNotFoundError(
            f"v2.2 parent directory does not exist: {parent}\n"
            "Set V22_RUN_DIR explicitly near the top of the notebook."
        )

    candidates = []
    for p in parent.iterdir():
        if not p.is_dir():
            continue
        required = [
            p / "checkpoints" / "standard_best.pt",
            p / "checkpoints" / "physaug_best.pt",
            p / "checkpoints" / "hcat_best.pt",
            p / "scene_split.json",
        ]
        if all(x.exists() for x in required):
            candidates.append(p)

    if not candidates:
        raise FileNotFoundError(
            f"No completed v2.2 run found under {parent}. "
            "Set V22_RUN_DIR explicitly."
        )

    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    print("[auto-detect] using latest completed v2.2 run:", candidates[0])
    return candidates[0]


def resolve_source_file(run_dir: Path) -> Path:
    if V22_SOURCE_OVERRIDE is not None:
        p = Path(V22_SOURCE_OVERRIDE)
        if not p.exists():
            raise FileNotFoundError(f"V22_SOURCE_OVERRIDE does not exist: {p}")
        return p

    source_dir = run_dir / "source"
    patterns = (
        "*v2_2*executed*.py",
        "*dense*v2_2*.py",
        "*.py",
    )
    for pattern in patterns:
        matches = sorted(source_dir.glob(pattern))
        if matches:
            return matches[0]

    raise FileNotFoundError(
        f"No v2.2 source snapshot found in {source_dir}. "
        "Set V22_SOURCE_OVERRIDE to oscd_hcat_dense_v2_2.py."
    )


def _prepare_importable_v22_source(source_path: Path) -> Path:
    """
    Colab's v2.2 source snapshot may contain several executed cells concatenated
    together. In that case a repeated ``from __future__`` statement can appear
    in the middle of the file and make the snapshot non-importable.

    First try the source unchanged. If it does not compile, retain the final
    complete v2.2 program beginning at its last future-import statement. The
    actual v2.2 notebook placed that statement before all imports and
    definitions, so this removes stale earlier Colab history without changing
    the trained model or evaluation code.
    """
    raw = source_path.read_text(encoding="utf-8")

    try:
        compile(raw, str(source_path), "exec")
        return source_path
    except SyntaxError as direct_error:
        marker = "from __future__ import annotations"
        positions = [m.start() for m in re.finditer(re.escape(marker), raw)]

        if not positions:
            raise SyntaxError(
                f"The v2.2 source snapshot is not importable and contains no "
                f"recoverable future-import marker: {source_path}"
            ) from direct_error

        # Try candidate suffixes from the last future import backwards. This is
        # robust when a Colab runtime contains more than one historical source
        # cell before the final v2.2 cell.
        candidate_errors = []
        for start in reversed(positions):
            candidate = raw[start:]
            try:
                compile(candidate, str(source_path), "exec")
            except SyntaxError as exc:
                candidate_errors.append(str(exc))
                continue

            clean_path = Path("/tmp/oscd_hcat_dense_v2_2_importable.py")
            clean_path.write_text(
                "# Sanitized from Colab executed-cell history.\n" + candidate,
                encoding="utf-8",
            )
            print(
                "[source repair] Colab history snapshot contained repeated "
                "future imports."
            )
            print("[source repair] Importing sanitized suffix:", clean_path)
            return clean_path

        raise SyntaxError(
            "Could not recover an importable v2.2 program from the Colab "
            f"history snapshot: {source_path}\n"
            + "\n".join(candidate_errors[-3:])
        ) from direct_error


def import_v22_module(source_path: Path):
    name = "oscd_hcat_dense_v2_2_loaded"
    importable_path = _prepare_importable_v22_source(source_path)

    spec = importlib.util.spec_from_file_location(name, importable_path)
    if spec is None or spec.loader is None:
        raise ImportError(
            f"Could not create import spec for {importable_path}"
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def create_output_dirs(run_dir: Path) -> Dict[str, Path]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = (
        Path(CALIBRATION_OUTPUT_PARENT)
        / f"threshold_calibration_from_{run_dir.name}_{stamp}"
    )
    dirs = {
        "root": root,
        "results": root / "results",
        "figures": root / "figures",
        "masks": root / "prediction_masks",
        "source": root / "source",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def reconstruct_config(module, checkpoint_payload):
    cfg_dict = dict(checkpoint_payload.get("config", {}))
    valid = {f.name for f in dataclasses.fields(module.Config)}
    cfg_kwargs = {k: v for k, v in cfg_dict.items() if k in valid}
    cfg = module.Config(**cfg_kwargs)
    return cfg


def load_scene_split(run_dir: Path):
    path = run_dir / "scene_split.json"
    with path.open("r", encoding="utf-8") as f:
        split = json.load(f)
    return (
        list(split["train_scenes"]),
        list(split["dev_scenes"]),
        list(split["test_scenes"]),
    )


def save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255)).save(path)


# =============================================================================
# 2. Threshold metrics and uncertainty
# =============================================================================

def threshold_metrics(module, target, prob_change, threshold):
    pred = (prob_change >= float(threshold)).astype(np.uint8)
    metrics = module.binary_segmentation_metrics(
        np.asarray(target), pred, np.asarray(prob_change)
    )
    return pred, metrics


def scene_bootstrap_ci(
    values: Sequence[float],
    repeats: int,
    seed: int,
) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = rng.choice(
        arr, size=(repeats, len(arr)), replace=True
    ).mean(axis=1)
    return (
        float(arr.mean()),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
    )


def paired_bootstrap_difference(
    a: pd.DataFrame,
    b: pd.DataFrame,
    value_col: str,
    keys: Sequence[str],
    repeats: int,
    seed: int,
) -> Tuple[float, float, float, int]:
    merged = a.merge(
        b,
        on=list(keys),
        suffixes=("_a", "_b"),
        validate="one_to_one",
    )
    diff = (
        merged[f"{value_col}_a"] - merged[f"{value_col}_b"]
    ).to_numpy(dtype=np.float64)
    mean, lo, hi = scene_bootstrap_ci(diff, repeats, seed)
    return mean, lo, hi, len(diff)


# =============================================================================
# 3. Load v2.2 source, checkpoints, scenes, and models
# =============================================================================

def load_model(module, cfg, checkpoint_path: Path, device):
    model = module.build_model(cfg).to(device)
    payload = torch_load_payload(checkpoint_path, device)
    model.load_state_dict(payload["model_state"])
    model.eval()
    return model, payload


def make_dev_conditions(cfg):
    return [("clean", None, None)] + [
        (f"{corruption}_moderate", corruption, "moderate")
        for corruption in cfg.corruption_types
    ]


def same_shift_key(split_name: str, scene: str, condition: str) -> str:
    # Deliberately excludes method: all models see the same shift realization.
    return f"threshold_calibration|{split_name}|{scene}|{condition}"


# =============================================================================
# 4. Development-only threshold sweep
# =============================================================================

def run_development_sweep(
    module,
    cfg,
    scene_cache,
    dev_scenes,
    checkpoint_paths,
    device,
    dirs,
):
    rows: List[Dict[str, object]] = []
    conditions = make_dev_conditions(cfg)

    for method in METHODS:
        print("\n" + "=" * 80)
        print("[development threshold sweep]", method)
        model, _ = load_model(
            module, cfg, checkpoint_paths[method], device
        )

        for condition, corruption, severity in conditions:
            print(f"  condition: {condition}")
            for scene in tqdm(dev_scenes, leave=False):
                data = scene_cache[scene]
                probs, _ = module.predict_full_scene(
                    model,
                    np.asarray(data["x1"]),
                    np.asarray(data["x2"]),
                    cfg,
                    device,
                    corruption=corruption,
                    severity=severity,
                    deterministic_key=same_shift_key(
                        "development", scene, condition
                    ),
                )
                prob_change = probs[1]
                target = np.asarray(data["mask"])

                for threshold in THRESHOLDS:
                    _, metrics = threshold_metrics(
                        module, target, prob_change, threshold
                    )
                    rows.append(
                        {
                            "method": method,
                            "scene": scene,
                            "condition": condition,
                            "corruption": corruption or "none",
                            "severity": severity or "clean",
                            "threshold": float(threshold),
                            **metrics,
                        }
                    )

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    dev_df = pd.DataFrame(rows)
    dev_df.to_csv(
        dirs["results"] / "development_threshold_scene_metrics.csv",
        index=False,
    )

    summary_rows = []
    for method in METHODS:
        method_df = dev_df[dev_df["method"] == method]
        for threshold in THRESHOLDS:
            tdf = method_df[
                np.isclose(method_df["threshold"], threshold)
            ]
            clean_mean = float(
                tdf[tdf["condition"] == "clean"]["change_f1"].mean()
            )
            shifted_mean = float(
                tdf[tdf["condition"] != "clean"]["change_f1"].mean()
            )
            score = (
                SELECTION_CLEAN_WEIGHT * clean_mean
                + (1.0 - SELECTION_CLEAN_WEIGHT) * shifted_mean
            )
            summary_rows.append(
                {
                    "method": method,
                    "threshold": float(threshold),
                    "dev_clean_scene_mean_f1": clean_mean,
                    "dev_moderate_shift_scene_mean_f1": shifted_mean,
                    "dev_selection_score": float(score),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(
        dirs["results"] / "development_threshold_sweep_summary.csv",
        index=False,
    )

    selected_rows = []
    for method in METHODS:
        mdf = summary_df[summary_df["method"] == method].copy()
        # Primary: highest dev score. Tie-break: threshold closest to 0.5.
        mdf["distance_from_0p5"] = np.abs(mdf["threshold"] - 0.5)
        mdf = mdf.sort_values(
            ["dev_selection_score", "distance_from_0p5"],
            ascending=[False, True],
        )
        best = mdf.iloc[0]
        selected_rows.append(
            {
                "method": method,
                "selected_threshold": float(best["threshold"]),
                "dev_clean_scene_mean_f1": float(
                    best["dev_clean_scene_mean_f1"]
                ),
                "dev_moderate_shift_scene_mean_f1": float(
                    best["dev_moderate_shift_scene_mean_f1"]
                ),
                "dev_selection_score": float(
                    best["dev_selection_score"]
                ),
            }
        )

    selected_df = pd.DataFrame(selected_rows)
    selected_df.to_csv(
        dirs["results"] / "selected_thresholds.csv", index=False
    )

    return dev_df, summary_df, selected_df


# =============================================================================
# 5. Frozen-threshold official-test evaluation
# =============================================================================

def run_test_evaluation(
    module,
    cfg,
    scene_cache,
    test_scenes,
    checkpoint_paths,
    selected_df,
    device,
    dirs,
):
    selected = dict(
        zip(
            selected_df["method"],
            selected_df["selected_threshold"],
        )
    )
    conditions = module.condition_list(cfg)
    rows: List[Dict[str, object]] = []

    for method in METHODS:
        print("\n" + "=" * 80)
        print("[official test evaluation]", method)
        model, _ = load_model(
            module, cfg, checkpoint_paths[method], device
        )
        calibrated_threshold = float(selected[method])

        for condition, corruption, severity in conditions:
            print(f"  condition: {condition}")
            for scene in tqdm(test_scenes, leave=False):
                data = scene_cache[scene]
                probs, _ = module.predict_full_scene(
                    model,
                    np.asarray(data["x1"]),
                    np.asarray(data["x2"]),
                    cfg,
                    device,
                    corruption=corruption,
                    severity=severity,
                    deterministic_key=same_shift_key(
                        "official_test", scene, condition
                    ),
                )
                prob_change = probs[1]
                target = np.asarray(data["mask"])

                for operating_point, threshold in (
                    ("fixed_0p5", 0.5),
                    ("development_calibrated", calibrated_threshold),
                ):
                    pred, metrics = threshold_metrics(
                        module, target, prob_change, threshold
                    )
                    rows.append(
                        {
                            "method": method,
                            "operating_point": operating_point,
                            "threshold": float(threshold),
                            "scene": scene,
                            "condition": condition,
                            "corruption": corruption or "none",
                            "severity": severity or "clean",
                            **metrics,
                        }
                    )

                    if SAVE_TEST_MASKS:
                        save_mask(
                            pred,
                            dirs["masks"]
                            / operating_point
                            / method
                            / condition
                            / f"{scene}.png",
                        )

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    test_df = pd.DataFrame(rows)
    test_df.to_csv(
        dirs["results"] / "official_test_threshold_metrics.csv",
        index=False,
    )
    return test_df


# =============================================================================
# 6. Summaries and paired bootstrap comparisons
# =============================================================================

def summarise_test(test_df, dirs):
    rows = []
    metric_cols = (
        "change_f1",
        "change_iou",
        "change_precision",
        "change_recall",
        "specificity",
        "balanced_accuracy",
        "kappa",
        "pred_change_fraction",
        "mean_predictive_entropy",
    )
    for (
        method,
        operating_point,
        condition,
    ), g in test_df.groupby(
        ["method", "operating_point", "condition"],
        sort=False,
    ):
        row = {
            "method": method,
            "operating_point": operating_point,
            "condition": condition,
            "threshold": float(g["threshold"].iloc[0]),
            "n_scenes": int(len(g)),
        }
        for metric in metric_cols:
            mean, lo, hi = scene_bootstrap_ci(
                g[metric].to_numpy(dtype=float),
                BOOTSTRAP_REPEATS,
                SEED,
            )
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci_low"] = lo
            row[f"{metric}_ci_high"] = hi
        rows.append(row)

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(
        dirs["results"] / "official_test_threshold_summary.csv",
        index=False,
    )

    paper_rows = []
    for method in METHODS:
        for op in ("fixed_0p5", "development_calibrated"):
            sdf = summary_df[
                (summary_df["method"] == method)
                & (summary_df["operating_point"] == op)
            ]
            clean = float(
                sdf[sdf["condition"] == "clean"][
                    "change_f1_mean"
                ].iloc[0]
            )
            shifted = sdf[sdf["condition"] != "clean"][
                "change_f1_mean"
            ].to_numpy(dtype=float)
            paper_rows.append(
                {
                    "method": method,
                    "operating_point": op,
                    "threshold": float(sdf["threshold"].iloc[0]),
                    "clean_change_f1": clean,
                    "mean_shifted_change_f1": float(shifted.mean()),
                    "worst_shifted_change_f1": float(shifted.min()),
                }
            )

    paper_df = pd.DataFrame(paper_rows)
    paper_df.to_csv(
        dirs["results"] / "paper_facing_threshold_summary.csv",
        index=False,
    )
    return summary_df, paper_df


def calibrated_method_comparisons(test_df, dirs):
    calibrated = test_df[
        test_df["operating_point"] == "development_calibrated"
    ]
    pairs = (
        ("hcat", "physaug"),
        ("hcat", "standard"),
        ("physaug", "standard"),
    )
    rows = []

    for condition in calibrated["condition"].unique():
        cdf = calibrated[calibrated["condition"] == condition]
        for method_a, method_b in pairs:
            a = cdf[cdf["method"] == method_a]
            b = cdf[cdf["method"] == method_b]
            mean, lo, hi, n = paired_bootstrap_difference(
                a,
                b,
                value_col="change_f1",
                keys=("scene", "condition"),
                repeats=BOOTSTRAP_REPEATS,
                seed=SEED,
            )
            rows.append(
                {
                    "condition": condition,
                    "method_a": method_a,
                    "method_b": method_b,
                    "mean_change_f1_difference_a_minus_b": mean,
                    "ci_low": lo,
                    "ci_high": hi,
                    "n_scenes": n,
                }
            )

    pair_df = pd.DataFrame(rows)
    pair_df.to_csv(
        dirs["results"]
        / "paired_scene_bootstrap_calibrated_methods.csv",
        index=False,
    )
    return pair_df


def calibration_gain_comparisons(test_df, dirs):
    rows = []
    for method in METHODS:
        for condition in test_df["condition"].unique():
            mdf = test_df[
                (test_df["method"] == method)
                & (test_df["condition"] == condition)
            ]
            calibrated = mdf[
                mdf["operating_point"] == "development_calibrated"
            ]
            fixed = mdf[mdf["operating_point"] == "fixed_0p5"]
            mean, lo, hi, n = paired_bootstrap_difference(
                calibrated,
                fixed,
                value_col="change_f1",
                keys=("scene", "condition"),
                repeats=BOOTSTRAP_REPEATS,
                seed=SEED,
            )
            rows.append(
                {
                    "method": method,
                    "condition": condition,
                    "mean_change_f1_gain_calibrated_minus_fixed": mean,
                    "ci_low": lo,
                    "ci_high": hi,
                    "n_scenes": n,
                }
            )

    gain_df = pd.DataFrame(rows)
    gain_df.to_csv(
        dirs["results"]
        / "paired_scene_bootstrap_calibration_gain.csv",
        index=False,
    )
    return gain_df


# =============================================================================
# 7. Figures
# =============================================================================

def plot_threshold_sweep(summary_df, selected_df, dirs):
    selected = dict(
        zip(
            selected_df["method"],
            selected_df["selected_threshold"],
        )
    )
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    for method in METHODS:
        mdf = summary_df[
            summary_df["method"] == method
        ].sort_values("threshold")
        ax.plot(
            mdf["threshold"],
            mdf["dev_selection_score"],
            marker="o",
            markersize=3,
            label=method,
        )
        ax.axvline(
            selected[method],
            linestyle="--",
            alpha=0.55,
        )
    ax.set_xlabel("Change-probability threshold")
    ax.set_ylabel(
        "Development selection score\n"
        "(0.5 clean F1 + 0.5 moderate-shift F1)"
    )
    ax.set_title("Development-only threshold calibration")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        dirs["figures"] / "development_threshold_sweep.png",
        dpi=190,
    )
    plt.close(fig)


def plot_paper_summary(paper_df, dirs):
    calibrated = paper_df[
        paper_df["operating_point"] == "development_calibrated"
    ].copy()
    labels = ["Clean", "Mean shifted", "Worst shifted"]
    x = np.arange(len(labels))
    width = 0.24

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    for idx, method in enumerate(METHODS):
        row = calibrated[
            calibrated["method"] == method
        ].iloc[0]
        vals = [
            row["clean_change_f1"],
            row["mean_shifted_change_f1"],
            row["worst_shifted_change_f1"],
        ]
        ax.bar(
            x + (idx - 1) * width,
            vals,
            width,
            label=(
                f"{method} "
                f"(t={row['threshold']:.3f})"
            ),
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Full-scene change-class F1")
    ax.set_title("Official-test performance after frozen dev calibration")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        dirs["figures"] / "calibrated_paper_summary.png",
        dpi=190,
    )
    plt.close(fig)


def plot_calibration_effect(paper_df, dirs):
    clean = paper_df[
        ["method", "operating_point", "clean_change_f1"]
    ].copy()
    pivot = clean.pivot(
        index="method",
        columns="operating_point",
        values="clean_change_f1",
    ).reindex(METHODS)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    x = np.arange(len(METHODS))
    width = 0.34
    ax.bar(
        x - width / 2,
        pivot["fixed_0p5"],
        width,
        label="fixed threshold 0.5",
    )
    ax.bar(
        x + width / 2,
        pivot["development_calibrated"],
        width,
        label="dev-calibrated threshold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(METHODS)
    ax.set_ylabel("Official-test clean change-F1")
    ax.set_title("Effect of development-only threshold calibration")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        dirs["figures"] / "clean_f1_fixed_vs_calibrated.png",
        dpi=190,
    )
    plt.close(fig)


def make_brasilia_qualitative(
    module,
    cfg,
    scene_cache,
    test_scenes,
    checkpoint_paths,
    selected_df,
    device,
    dirs,
):
    scene = "brasilia" if "brasilia" in test_scenes else test_scenes[0]
    selected = dict(
        zip(
            selected_df["method"],
            selected_df["selected_threshold"],
        )
    )
    data = scene_cache[scene]
    gt = np.asarray(data["mask"])

    fig, axes = plt.subplots(
        len(METHODS),
        4,
        figsize=(12, 3.2 * len(METHODS)),
    )
    if len(METHODS) == 1:
        axes = np.expand_dims(axes, axis=0)

    for r, method in enumerate(METHODS):
        model, _ = load_model(
            module, cfg, checkpoint_paths[method], device
        )
        probs, _ = module.predict_full_scene(
            model,
            np.asarray(data["x1"]),
            np.asarray(data["x2"]),
            cfg,
            device,
            deterministic_key=same_shift_key(
                "qualitative", scene, "clean"
            ),
        )
        pc = probs[1]
        pred_fixed = (pc >= 0.5).astype(np.uint8)
        pred_cal = (pc >= selected[method]).astype(np.uint8)

        axes[r, 0].imshow(gt, cmap="gray")
        axes[r, 0].set_title(f"{method}: ground truth")
        im = axes[r, 1].imshow(pc, vmin=0, vmax=1)
        axes[r, 1].set_title("change probability")
        axes[r, 2].imshow(pred_fixed, cmap="gray")
        axes[r, 2].set_title("fixed threshold 0.5")
        axes[r, 3].imshow(pred_cal, cmap="gray")
        axes[r, 3].set_title(
            f"calibrated t={selected[method]:.3f}"
        )
        for ax in axes[r]:
            ax.axis("off")

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    fig.suptitle(
        f"Threshold-calibration effect on {scene}",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(
        dirs["figures"] / f"qualitative_threshold_effect_{scene}.png",
        dpi=190,
        bbox_inches="tight",
    )
    plt.close(fig)


# =============================================================================
# 8. Main
# =============================================================================

def run_threshold_calibration():
    mount_drive()
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    run_dir = resolve_v22_run_dir()
    source_path = resolve_source_file(run_dir)
    module = import_v22_module(source_path)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    dirs = create_output_dirs(run_dir)

    checkpoint_paths = {
        method: run_dir / "checkpoints" / f"{method}_best.pt"
        for method in METHODS
    }
    for method, path in checkpoint_paths.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {method} checkpoint: {path}"
            )

    standard_payload = torch_load_payload(
        checkpoint_paths["standard"], device
    )
    cfg = reconstruct_config(module, standard_payload)

    train_scenes, dev_scenes, test_scenes = load_scene_split(
        run_dir
    )

    print("=" * 88)
    print("OSCD HCAT THRESHOLD CALIBRATION V2.3.1")
    print("Source v2.2 run:", run_dir)
    print("Imported source :", source_path)
    print("Device          :", device)
    print("Dev scenes      :", dev_scenes)
    print("Test scenes     :", test_scenes)
    print("Threshold grid  :", THRESHOLDS[0], "to", THRESHOLDS[-1],
          "step", THRESHOLDS[1] - THRESHOLDS[0])
    print("=" * 88)

    oscd_root = Path(cfg.oscd_root)
    if not oscd_root.exists():
        raise FileNotFoundError(
            f"OSCD root from checkpoint config does not exist: {oscd_root}"
        )

    scene_meta = module.discover_oscd_scenes(oscd_root)
    selected_scenes = sorted(set(dev_scenes + test_scenes))
    scene_cache = module.load_scene_cache(
        scene_meta, selected_scenes
    )

    save_json(
        {
            "created_at": datetime.now().isoformat(),
            "source_v2_2_run": str(run_dir),
            "source_file": str(source_path),
            "device": str(device),
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "methods": list(METHODS),
            "threshold_grid": THRESHOLDS.tolist(),
            "selection_clean_weight": SELECTION_CLEAN_WEIGHT,
            "selection_shift_weight": 1.0 - SELECTION_CLEAN_WEIGHT,
            "development_conditions": [
                "clean",
                *[
                    f"{c}_moderate"
                    for c in cfg.corruption_types
                ],
            ],
            "dev_scenes": dev_scenes,
            "official_test_scenes": test_scenes,
            "same_corruption_realisation_across_methods": True,
            "test_labels_used_for_threshold_selection": False,
            "retraining_performed": False,
            "bootstrap_repeats": BOOTSTRAP_REPEATS,
        },
        dirs["root"] / "calibration_protocol.json",
    )

    # Preserve the exact v2.2 source and this calibration source.
    shutil.copy2(
        source_path,
        dirs["source"] / source_path.name,
    )
    try:
        this_source = Path(__file__)
        if this_source.exists():
            shutil.copy2(
                this_source,
                dirs["source"] / this_source.name,
            )
    except Exception:
        pass

    dev_df, sweep_df, selected_df = run_development_sweep(
        module,
        cfg,
        scene_cache,
        dev_scenes,
        checkpoint_paths,
        device,
        dirs,
    )

    print("\nSelected thresholds (development scenes only):")
    print(selected_df.to_string(index=False))

    test_df = run_test_evaluation(
        module,
        cfg,
        scene_cache,
        test_scenes,
        checkpoint_paths,
        selected_df,
        device,
        dirs,
    )

    summary_df, paper_df = summarise_test(
        test_df, dirs
    )
    pair_df = calibrated_method_comparisons(
        test_df, dirs
    )
    gain_df = calibration_gain_comparisons(
        test_df, dirs
    )

    plot_threshold_sweep(sweep_df, selected_df, dirs)
    plot_paper_summary(paper_df, dirs)
    plot_calibration_effect(paper_df, dirs)
    make_brasilia_qualitative(
        module,
        cfg,
        scene_cache,
        test_scenes,
        checkpoint_paths,
        selected_df,
        device,
        dirs,
    )

    final = {
        "output_folder": str(dirs["root"]),
        "selected_thresholds": {
            row["method"]: float(row["selected_threshold"])
            for _, row in selected_df.iterrows()
        },
        "primary_result_file": str(
            dirs["results"]
            / "paper_facing_threshold_summary.csv"
        ),
        "paired_method_file": str(
            dirs["results"]
            / "paired_scene_bootstrap_calibrated_methods.csv"
        ),
        "calibration_gain_file": str(
            dirs["results"]
            / "paired_scene_bootstrap_calibration_gain.csv"
        ),
        "interpretation_boundary": (
            "Thresholds were selected only on development scenes and "
            "frozen before official-test evaluation."
        ),
    }
    save_json(final, dirs["root"] / "completed_calibration_summary.json")

    print("\n" + "=" * 88)
    print("CALIBRATION COMPLETE")
    print("Output folder:", dirs["root"])
    print("\nPaper-facing summary:")
    print(paper_df.to_string(index=False))
    print("=" * 88)

    return dirs["root"]


if __name__ == "__main__":
    run_threshold_calibration()
