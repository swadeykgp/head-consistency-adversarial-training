# -*- coding: utf-8 -*-
"""
CropRot external semantic-OOD evaluation using OSCD-trained models v2.9
=======================================================================

Purpose
-------
Evaluate the final OSCD-trained checkpoints on all six valid CropRot image
pairs without any CropRot training, adaptation, checkpoint selection,
threshold tuning, or hyperparameter tuning.

Methods
-------
standard, physaug, hcat, hybrid, pgdat

Primary reporting
-----------------
* Per-pair precision, recall, F1, IoU, kappa, balanced accuracy, and
  prediction prevalence.
* Scene-macro P/R/F1/K over all six CropRot pairs. These are the values
  intended for the CropRot block of the main paper table.
* Pooled-pixel metrics as a secondary diagnostic only.
* Descriptive paired scene differences and bootstrap intervals. Because
  CropRot contains only six pairs, these intervals must not be used to make
  strong generalisation or significance claims.
* Prediction masks and one qualitative panel per CropRot pair.

Scientific boundary
-------------------
* Every evaluated model is trained and selected only on OSCD.
* CropRot labels are used only once, after inference, to compute metrics.
* All six valid Iowa pairs listed in all.txt are evaluated.
* The invalid Occitanie directory is excluded because it is not listed in
  all.txt and contains unusable imagery/dimension mismatch.
* The fixed argmax decision rule (equivalent to threshold 0.5 for binary
  softmax) is used for every method.
"""

from __future__ import annotations

import dataclasses
import gc
import importlib.util
import json
import random
import re
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from tqdm.auto import tqdm


# =============================================================================
# 0. User settings
# =============================================================================

V26_PARENT_DIR = (
    "/content/drive/MyDrive/CD_Verify/"
    "SPAICE_HCAT_FINAL_FACTORIAL_V2_6"
)
V26_RUN_DIR_OVERRIDE: Optional[str] = None

PGD_PARENT_DIR = (
    "/content/drive/MyDrive/CD_Verify/"
    "SPAICE_HCAT_PGD_ADDON_V2_7"
)
PGD_RUN_DIR_OVERRIDE: Optional[str] = None

CROPROT_DIRECTORY = (
    "/content/drive/MyDrive/CD_Verify/crop_rotation"
)
CROPROT_ZIP = (
    "/content/drive/MyDrive/CD_Verify/crop_rotation.zip"
)
CROPROT_EXTRACT_DIR = "/content/croprot_external_ood_v2_9_dataset"

OUTPUT_PARENT = (
    "/content/drive/MyDrive/CD_Verify/"
    "SPAICE_CROPROT_EXTERNAL_OOD_V2_9"
)

SEED = 2489
BOOTSTRAP_REPEATS = 3000
EXPECTED_VALID_PAIRS = 6

METHOD_ORDER = (
    "standard",
    "physaug",
    "hcat",
    "hybrid",
    "pgdat",
)
DISPLAY_NAME = {
    "standard": "Standard",
    "physaug": "PhysAug",
    "hcat": "HCAT",
    "hybrid": "Hybrid",
    "pgdat": "PGD-AT",
}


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


def canonical_path(path: Path) -> str:
    try:
        return str(path.resolve())
    except Exception:
        return str(path)


def resolve_completed_v26_run() -> Path:
    if V26_RUN_DIR_OVERRIDE is not None:
        run = Path(V26_RUN_DIR_OVERRIDE)
        if not run.exists():
            raise FileNotFoundError(
                f"V26_RUN_DIR_OVERRIDE does not exist: {run}"
            )
        return run

    parent = Path(V26_PARENT_DIR)
    if not parent.exists():
        raise FileNotFoundError(
            f"v2.6 parent directory does not exist: {parent}"
        )

    candidates: List[Path] = []
    for run in parent.iterdir():
        if not run.is_dir():
            continue
        required = (
            run / "completed_final_factorial_summary.json",
            run / "final_trial_config.json",
            run / "final_factorial_protocol.json",
            run / "source",
            run / "checkpoints" / "standard_best.pt",
            run / "checkpoints" / "physaug_best.pt",
            run / "checkpoints" / "hcat_best.pt",
            run / "checkpoints" / "hybrid_best.pt",
        )
        if all(path.exists() for path in required):
            candidates.append(run)

    if not candidates:
        raise FileNotFoundError(
            "No completed v2.6 run with all four best checkpoints was found. "
            "Set V26_RUN_DIR_OVERRIDE explicitly if necessary."
        )

    candidates.sort(
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    print("[auto-detect] completed v2.6 run:", candidates[0])
    return candidates[0]


def _pgd_run_matches_v26(
    pgd_run: Path,
    v26_run: Path,
) -> bool:
    protocol_path = pgd_run / "pgd_addon_protocol.json"
    if not protocol_path.exists():
        return False
    try:
        protocol = json.loads(
            protocol_path.read_text(encoding="utf-8")
        )
    except Exception:
        return False

    source = protocol.get("source_v2_6_run")
    if source is None:
        return False

    source_path = Path(str(source))
    if canonical_path(source_path) == canonical_path(v26_run):
        return True
    return source_path.name == v26_run.name


def resolve_matching_pgd_run(v26_run: Path) -> Path:
    if PGD_RUN_DIR_OVERRIDE is not None:
        run = Path(PGD_RUN_DIR_OVERRIDE)
        if not run.exists():
            raise FileNotFoundError(
                f"PGD_RUN_DIR_OVERRIDE does not exist: {run}"
            )
        checkpoint = run / "checkpoints" / "pgdat_best.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(
                f"Missing PGD checkpoint: {checkpoint}"
            )
        if not _pgd_run_matches_v26(run, v26_run):
            print(
                "[warning] PGD override could not be verified as originating "
                "from the selected v2.6 run."
            )
        return run

    parent = Path(PGD_PARENT_DIR)
    if not parent.exists():
        raise FileNotFoundError(
            f"PGD parent directory does not exist: {parent}"
        )

    candidates: List[Path] = []
    for run in parent.iterdir():
        if not run.is_dir():
            continue
        required = (
            run / "completed_pgd_addon_summary.json",
            run / "pgd_addon_protocol.json",
            run / "checkpoints" / "pgdat_best.pt",
        )
        if not all(path.exists() for path in required):
            continue
        if _pgd_run_matches_v26(run, v26_run):
            candidates.append(run)

    if not candidates:
        raise FileNotFoundError(
            "No completed PGD add-on matching the selected v2.6 run was "
            "found. Set PGD_RUN_DIR_OVERRIDE explicitly if necessary."
        )

    candidates.sort(
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    print("[auto-detect] matching PGD run:", candidates[0])
    return candidates[0]


def resolve_source(run_dir: Path, token: str) -> Path:
    source_dir = run_dir / "source"
    patterns = (
        f"*{token}*executed*.py",
        f"*{token}*.py",
        "*.py",
    )
    for pattern in patterns:
        matches = sorted(source_dir.glob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"No importable source file found under {source_dir}"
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
            match.start()
            for match in re.finditer(re.escape(marker), raw)
        ]
        for start in reversed(positions):
            candidate = raw[start:]
            try:
                compile(candidate, str(source_path), "exec")
            except SyntaxError:
                continue
            repaired = Path("/tmp") / temporary_name
            repaired.write_text(
                "# Sanitized from Colab execution history.\n"
                + candidate,
                encoding="utf-8",
            )
            print("[source repair] importing:", repaired)
            return repaired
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
    raw = json.loads(path.read_text(encoding="utf-8"))
    valid = {
        field.name
        for field in dataclasses.fields(v26.Config)
    }
    kwargs = {
        key: value
        for key, value in raw.items()
        if key in valid
    }
    return v26.Config(**kwargs)


def create_dirs(
    v26_run: Path,
    pgd_run: Path,
) -> Dict[str, Path]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = (
        Path(OUTPUT_PARENT)
        / (
            f"external_ood_from_{v26_run.name}"
            f"_{pgd_run.name}_{stamp}"
        )
    )
    dirs = {
        "root": root,
        "results": root / "results",
        "figures": root / "figures",
        "masks": root / "prediction_masks",
        "source": root / "source",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def save_current_source(
    dirs: Mapping[str, Path],
) -> None:
    target = (
        dirs["source"]
        / "croprot_external_ood_oscd_v2_9_executed.py"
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
            and (
                "CropRot external semantic-OOD evaluation "
                "using OSCD-trained models v2.9"
            ) in cell
        ]
        if not matches:
            raise RuntimeError("Current v2.9 cell not found.")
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
# 2. CropRot resolution and audit
# =============================================================================

def contains_dataset_lists(path: Path) -> bool:
    return (
        (path / "all.txt").exists()
        or (
            (path / "train.txt").exists()
            and (path / "test.txt").exists()
        )
    )


def resolve_croprot_root() -> Path:
    directory = Path(CROPROT_DIRECTORY)
    if contains_dataset_lists(directory):
        return directory
    nested = directory / "crop_rotation"
    if contains_dataset_lists(nested):
        return nested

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

    if contains_dataset_lists(extract):
        return extract
    nested = extract / "crop_rotation"
    if contains_dataset_lists(nested):
        return nested
    raise RuntimeError(
        f"Extracted CropRot ZIP has no usable dataset lists under {extract}"
    )


def parse_scene_list(path: Path) -> List[str]:
    text = path.read_text(encoding="utf-8").strip()
    return [
        token.strip()
        for token in text.replace("\n", ",").split(",")
        if token.strip()
    ]


def resolve_all_valid_scenes(root: Path) -> List[str]:
    all_path = root / "all.txt"
    if all_path.exists():
        scenes = parse_scene_list(all_path)
    else:
        train = parse_scene_list(root / "train.txt")
        test = parse_scene_list(root / "test.txt")
        scenes = list(dict.fromkeys(train + test))

    scenes = list(dict.fromkeys(scenes))
    invalid_named = [
        scene
        for scene in scenes
        if "occitanie" in scene.lower()
    ]
    if invalid_named:
        raise RuntimeError(
            "The official CropRot scene list unexpectedly contains the "
            f"invalid Occitanie entry: {invalid_named}"
        )
    if len(scenes) != EXPECTED_VALID_PAIRS:
        raise RuntimeError(
            f"Expected {EXPECTED_VALID_PAIRS} valid CropRot pairs, "
            f"but found {len(scenes)} in the dataset lists: {scenes}"
        )
    return scenes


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
        if (
            not img1.exists()
            or not img2.exists()
            or not mask.exists()
        ):
            raise FileNotFoundError(
                f"Incomplete CropRot pair: {scene_dir}"
            )
        meta[scene] = {
            "scene_dir": str(scene_dir),
            "img1_dir": str(img1),
            "img2_dir": str(img2),
            "mask_file": str(mask),
        }
    return meta


def create_dataset_audit(
    v24,
    root: Path,
    scene_cache,
    scenes: Sequence[str],
) -> pd.DataFrame:
    rows = []
    b8a_index = v24.BAND_ORDER.index("B8A")
    for scene in scenes:
        data = scene_cache[scene]
        x1 = np.asarray(data["x1"])
        x2 = np.asarray(data["x2"])
        mask = np.asarray(data["mask"])
        rows.append(
            {
                "scene": scene,
                "year": int(scene.rsplit("_", 1)[-1]),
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
                "dataset_root": str(root),
            }
        )
    return pd.DataFrame(rows)


# =============================================================================
# 3. Metrics, evaluation, and summaries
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
        2.0 * precision * recall
        / max(precision + recall, 1e-12)
    )
    iou = tp / max(tp + fp + fn, 1)
    balanced = 0.5 * (recall + specificity)
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / max(total, 1)
    pe = (
        (tp + fp) * (tp + fn)
        + (tn + fp) * (tn + fn)
    ) / max(total * total, 1)
    kappa = (
        (accuracy - pe) / max(1.0 - pe, 1e-12)
    )
    return {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced),
        "change_precision": float(precision),
        "change_recall": float(recall),
        "specificity": float(specificity),
        "change_f1": float(f1),
        "change_iou": float(iou),
        "kappa": float(kappa),
    }


def save_mask(
    mask: np.ndarray,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(
        mask.astype(np.uint8) * 255
    ).save(path)


def evaluate_method(
    v24,
    v26,
    method: str,
    checkpoint: Path,
    cfg,
    scene_cache,
    scenes: Sequence[str],
    dirs: Mapping[str, Path],
    device: torch.device,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    model = v24.build_model(cfg).to(device)
    payload = torch_load(checkpoint, device)
    model.load_state_dict(payload["model_state"])
    model.eval()

    rows: List[Dict[str, object]] = []
    pooled_tp = pooled_tn = pooled_fp = pooled_fn = 0

    print(
        f"\n[evaluate external CropRot OOD] "
        f"{DISPLAY_NAME[method]}"
    )
    for scene in tqdm(scenes):
        data = scene_cache[scene]
        probs, pred = v26.predict_full_scene_recipe(
            v24,
            model,
            np.asarray(data["x1"]),
            np.asarray(data["x2"]),
            cfg,
            device,
            recipe=(),
            deterministic_key=(
                f"croprot_external_ood|{method}|{scene}|clean"
            ),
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
                "display_name": DISPLAY_NAME[method],
                "scene": scene,
                "year": int(scene.rsplit("_", 1)[-1]),
                "checkpoint": str(checkpoint),
                "checkpoint_epoch": int(
                    payload.get("epoch", -1)
                ),
                **metrics,
            }
        )

        pooled_tp += int(metrics["tp"])
        pooled_tn += int(metrics["tn"])
        pooled_fp += int(metrics["fp"])
        pooled_fn += int(metrics["fn"])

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

    pooled = confusion_metrics(
        pooled_tp,
        pooled_tn,
        pooled_fp,
        pooled_fn,
    )
    pooled.update(
        {
            "method": method,
            "display_name": DISPLAY_NAME[method],
            "pooled_tp": pooled_tp,
            "pooled_tn": pooled_tn,
            "pooled_fp": pooled_fp,
            "pooled_fn": pooled_fn,
            "checkpoint": str(checkpoint),
            "checkpoint_epoch": int(
                payload.get("epoch", -1)
            ),
        }
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return pd.DataFrame(rows), pooled


def macro_summary(
    scene_df: pd.DataFrame,
) -> pd.DataFrame:
    metric_columns = (
        "change_precision",
        "change_recall",
        "change_f1",
        "change_iou",
        "kappa",
        "balanced_accuracy",
        "accuracy",
        "specificity",
        "true_change_fraction",
        "pred_change_fraction",
    )
    rows = []
    for method in METHOD_ORDER:
        group = scene_df[
            scene_df["method"] == method
        ]
        if group.empty:
            continue
        row = {
            "method": method,
            "display_name": DISPLAY_NAME[method],
            "n_pairs": int(len(group)),
        }
        for metric in metric_columns:
            row[f"macro_{metric}"] = float(
                group[metric].mean()
            )
            row[f"min_{metric}"] = float(
                group[metric].min()
            )
            row[f"max_{metric}"] = float(
                group[metric].max()
            )
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_mean_ci(
    values: Sequence[float],
    repeats: int,
    seed: int,
) -> Tuple[float, float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    draws = np.empty(repeats, dtype=np.float64)
    for index in range(repeats):
        sample = rng.choice(
            array,
            size=array.size,
            replace=True,
        )
        draws[index] = sample.mean()
    return (
        float(array.mean()),
        float(np.quantile(draws, 0.025)),
        float(np.quantile(draws, 0.975)),
    )


def descriptive_macro_intervals(
    scene_df: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for method in METHOD_ORDER:
        group = scene_df[
            scene_df["method"] == method
        ]
        for metric in (
            "change_precision",
            "change_recall",
            "change_f1",
            "kappa",
        ):
            mean, low, high = bootstrap_mean_ci(
                group[metric].to_numpy(),
                BOOTSTRAP_REPEATS,
                SEED
                + sum(ord(char) for char in method + metric),
            )
            rows.append(
                {
                    "method": method,
                    "display_name": DISPLAY_NAME[method],
                    "metric": metric,
                    "mean": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "n_pairs": int(len(group)),
                    "interpretation": (
                        "descriptive scene bootstrap only; "
                        "n=6 is insufficient for a strong "
                        "generalisation or significance claim"
                    ),
                }
            )
    return pd.DataFrame(rows)


def paired_scene_differences(
    scene_df: pd.DataFrame,
) -> pd.DataFrame:
    comparisons = (
        ("hcat", "standard"),
        ("hcat", "physaug"),
        ("hybrid", "physaug"),
        ("physaug", "standard"),
        ("pgdat", "standard"),
    )
    rows = []
    for method_a, method_b in comparisons:
        a = scene_df[
            scene_df["method"] == method_a
        ][["scene", "change_f1"]]
        b = scene_df[
            scene_df["method"] == method_b
        ][["scene", "change_f1"]]
        merged = a.merge(
            b,
            on="scene",
            suffixes=("_a", "_b"),
            validate="one_to_one",
        )
        differences = (
            merged["change_f1_a"]
            - merged["change_f1_b"]
        ).to_numpy()
        mean, low, high = bootstrap_mean_ci(
            differences,
            BOOTSTRAP_REPEATS,
            SEED
            + sum(
                ord(char)
                for char in method_a + method_b
            ),
        )
        for _, row in merged.iterrows():
            rows.append(
                {
                    "scope": "pair",
                    "scene": row["scene"],
                    "method_a": method_a,
                    "method_b": method_b,
                    "change_f1_difference_a_minus_b": float(
                        row["change_f1_a"]
                        - row["change_f1_b"]
                    ),
                    "mean_difference": np.nan,
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                }
            )
        rows.append(
            {
                "scope": "six_pair_macro",
                "scene": "ALL_SIX_PAIRS",
                "method_a": method_a,
                "method_b": method_b,
                "change_f1_difference_a_minus_b": np.nan,
                "mean_difference": mean,
                "ci_low": low,
                "ci_high": high,
                "interpretation": (
                    "descriptive paired bootstrap only; "
                    "do not claim statistical generalisation from six pairs"
                ),
            }
        )
    return pd.DataFrame(rows)


def main_table_ready(
    macro_df: pd.DataFrame,
) -> pd.DataFrame:
    columns = {
        "macro_change_precision": "P",
        "macro_change_recall": "R",
        "macro_change_f1": "F1",
        "macro_kappa": "K",
    }
    table = macro_df[
        [
            "method",
            "display_name",
            *columns.keys(),
            "n_pairs",
        ]
    ].rename(columns=columns)
    method_rank = {
        method: index
        for index, method in enumerate(METHOD_ORDER)
    }
    table["_order"] = table["method"].map(method_rank)
    table = (
        table.sort_values("_order")
        .drop(columns="_order")
        .reset_index(drop=True)
    )
    return table


def write_latex_rows(
    table_df: pd.DataFrame,
    path: Path,
) -> None:
    lines = []
    for _, row in table_df.iterrows():
        lines.append(
            (
                f"{row['display_name']} "
                f"& {row['P']:.3f} "
                f"& {row['R']:.3f} "
                f"& {row['F1']:.3f} "
                f"& {row['K']:.3f} \\\\"
            )
        )
    path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


# =============================================================================
# 4. Figures
# =============================================================================

def save_macro_f1_figure(
    table_df: pd.DataFrame,
    path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.7))
    x = np.arange(len(table_df))
    ax.bar(
        x,
        table_df["F1"].to_numpy(),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        table_df["display_name"].tolist()
    )
    ax.set_ylabel("Scene-macro change F1")
    ax.set_title(
        "CropRot external semantic-shift probe\n"
        "(OSCD-trained models, all six pairs)"
    )
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_pairwise_f1_figure(
    scene_df: pd.DataFrame,
    path: Path,
) -> None:
    pivot = scene_df.pivot(
        index="scene",
        columns="method",
        values="change_f1",
    ).reindex(columns=list(METHOD_ORDER))
    labels = [
        scene.rsplit("_", 1)[-1]
        for scene in pivot.index
    ]
    x = np.arange(len(pivot))
    width = 0.15

    fig, ax = plt.subplots(figsize=(10.0, 5.0))
    for index, method in enumerate(METHOD_ORDER):
        offset = (
            index - (len(METHOD_ORDER) - 1) / 2
        ) * width
        ax.bar(
            x + offset,
            pivot[method].to_numpy(),
            width,
            label=DISPLAY_NAME[method],
        )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("CropRot year")
    ax.set_ylabel("Full-pair change F1")
    ax.set_title(
        "Per-pair CropRot performance of OSCD-trained models"
    )
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_qualitative_panels(
    v24,
    cfg,
    scene_cache,
    scenes: Sequence[str],
    dirs: Mapping[str, Path],
) -> None:
    for scene in scenes:
        data = scene_cache[scene]
        t1_rgb = v24.sentinel_rgb(
            torch.from_numpy(
                np.asarray(data["x1"])
            ).float()
        )
        t2_rgb = v24.sentinel_rgb(
            torch.from_numpy(
                np.asarray(data["x2"])
            ).float()
        )
        ground_truth = np.asarray(data["mask"])

        panels = [
            ("T1", t1_rgb, None),
            ("T2", t2_rgb, None),
            ("Ground truth", ground_truth, "gray"),
        ]
        for method in METHOD_ORDER:
            pred_path = (
                dirs["masks"]
                / method
                / f"{scene}_prediction.png"
            )
            pred = np.asarray(
                Image.open(pred_path)
            ) > 0
            panels.append(
                (DISPLAY_NAME[method], pred, "gray")
            )

        fig, axes = plt.subplots(
            2,
            4,
            figsize=(12.8, 6.8),
        )
        for ax, (title, image, cmap) in zip(
            axes.ravel(),
            panels,
        ):
            ax.imshow(image, cmap=cmap)
            ax.set_title(title)
            ax.axis("off")
        fig.suptitle(
            f"CropRot external OOD: {scene}",
            fontsize=13,
        )
        fig.tight_layout()
        fig.savefig(
            dirs["figures"]
            / f"external_ood_qualitative_{scene}.png",
            dpi=180,
            bbox_inches="tight",
        )
        plt.close(fig)


# =============================================================================
# 5. Main
# =============================================================================

def run_croprot_external_ood() -> Path:
    mount_drive()
    set_seed(SEED)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    v26_run = resolve_completed_v26_run()
    pgd_run = resolve_matching_pgd_run(v26_run)

    v26_source = resolve_source(v26_run, "v2_6")
    v26 = import_module_from_path(
        v26_source,
        "oscd_hcat_v26_for_croprot_external_ood",
        "oscd_hcat_v26_for_croprot_external_ood.py",
    )

    protocol = json.loads(
        (
            v26_run
            / "final_factorial_protocol.json"
        ).read_text(encoding="utf-8")
    )
    v24_run = Path(protocol["source_v2_4_run"])
    v24_source = v26.resolve_v24_source(v24_run)
    v24 = import_module_from_path(
        v24_source,
        "oscd_hcat_v24_for_croprot_external_ood",
        "oscd_hcat_v24_for_croprot_external_ood.py",
    )

    cfg = reconstruct_v26_config(
        v26,
        v26_run / "final_trial_config.json",
    )
    dirs = create_dirs(v26_run, pgd_run)
    save_current_source(dirs)
    shutil.copy2(
        v26_source,
        dirs["source"] / v26_source.name,
    )
    shutil.copy2(
        v24_source,
        dirs["source"] / v24_source.name,
    )

    root = resolve_croprot_root()
    scenes = resolve_all_valid_scenes(root)
    scene_meta = build_croprot_scene_meta(
        root,
        scenes,
    )

    print("=" * 96)
    print("CROPROT EXTERNAL SEMANTIC-OOD EVALUATION V2.9")
    print("Device:", device)
    print("OSCD v2.6 run:", v26_run)
    print("PGD add-on run:", pgd_run)
    print("CropRot root:", root)
    print("All evaluated pairs:", scenes)
    print("Output:", dirs["root"])
    print("\nNO CROPROT TRAINING OR MODEL SELECTION WILL OCCUR.")
    print("=" * 96)

    scene_cache = v24.load_scene_cache(
        scene_meta,
        scenes,
    )
    audit = create_dataset_audit(
        v24,
        root,
        scene_cache,
        scenes,
    )
    audit.to_csv(
        dirs["results"]
        / "croprot_external_ood_dataset_audit.csv",
        index=False,
    )
    print("\nDataset audit:")
    print(audit.to_string(index=False))

    checkpoints = {
        "standard": (
            v26_run
            / "checkpoints"
            / "standard_best.pt"
        ),
        "physaug": (
            v26_run
            / "checkpoints"
            / "physaug_best.pt"
        ),
        "hcat": (
            v26_run
            / "checkpoints"
            / "hcat_best.pt"
        ),
        "hybrid": (
            v26_run
            / "checkpoints"
            / "hybrid_best.pt"
        ),
        "pgdat": (
            pgd_run
            / "checkpoints"
            / "pgdat_best.pt"
        ),
    }
    missing = [
        str(path)
        for path in checkpoints.values()
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing final OSCD-trained checkpoints:\n"
            + "\n".join(missing)
        )

    scene_frames = []
    pooled_rows = []
    for method in METHOD_ORDER:
        scene_df, pooled = evaluate_method(
            v24,
            v26,
            method,
            checkpoints[method],
            cfg,
            scene_cache,
            scenes,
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
        / "croprot_external_ood_per_pair_metrics.csv",
        index=False,
    )

    macro_df = macro_summary(all_scene_df)
    macro_df.to_csv(
        dirs["results"]
        / "croprot_external_ood_macro_summary.csv",
        index=False,
    )

    pooled_df = pd.DataFrame(pooled_rows)
    pooled_df.to_csv(
        dirs["results"]
        / "croprot_external_ood_pooled_pixel_metrics.csv",
        index=False,
    )

    intervals_df = descriptive_macro_intervals(
        all_scene_df
    )
    intervals_df.to_csv(
        dirs["results"]
        / "croprot_external_ood_descriptive_bootstrap.csv",
        index=False,
    )

    paired_df = paired_scene_differences(all_scene_df)
    paired_df.to_csv(
        dirs["results"]
        / "croprot_external_ood_paired_differences.csv",
        index=False,
    )

    table_df = main_table_ready(macro_df)
    table_df.to_csv(
        dirs["results"]
        / "croprot_external_ood_main_table_values.csv",
        index=False,
    )
    write_latex_rows(
        table_df,
        dirs["results"]
        / "croprot_external_ood_latex_rows.txt",
    )

    save_macro_f1_figure(
        table_df,
        dirs["figures"]
        / "croprot_external_ood_macro_f1.png",
    )
    save_pairwise_f1_figure(
        all_scene_df,
        dirs["figures"]
        / "croprot_external_ood_pairwise_f1.png",
    )
    save_qualitative_panels(
        v24,
        cfg,
        scene_cache,
        scenes,
        dirs,
    )

    save_json(
        {
            "revision": "v2.9_croprot_external_ood",
            "source_oscd_v2_6_run": str(v26_run),
            "source_pgd_run": str(pgd_run),
            "source_v2_4_run": str(v24_run),
            "crop_rotation_root": str(root),
            "evaluated_pairs": scenes,
            "n_pairs": len(scenes),
            "methods": list(METHOD_ORDER),
            "crop_training": False,
            "crop_adaptation": False,
            "crop_checkpoint_selection": False,
            "crop_threshold_tuning": False,
            "crop_hyperparameter_tuning": False,
            "decision_rule": (
                "binary softmax argmax; equivalent to threshold 0.5"
            ),
            "primary_aggregation": (
                "unweighted macro mean of per-pair P/R/F1/K "
                "over all six valid CropRot pairs"
            ),
            "secondary_aggregation": (
                "pooled-pixel confusion metrics, reported only "
                "as a diagnostic because large scenes can dominate"
            ),
            "interpretation_boundary": (
                "Preliminary external semantic/temporal-shift probe. "
                "Six pairs are insufficient for strong generalisation "
                "or statistical-superiority claims."
            ),
            "excluded_occitanie": True,
            "exclusion_reason": (
                "not listed in all.txt and previously audited as "
                "having invalid imagery/dimension mismatch"
            ),
        },
        dirs["root"]
        / "croprot_external_ood_protocol.json",
    )

    save_json(
        {
            "output_folder": str(dirs["root"]),
            "paper_table_values": str(
                dirs["results"]
                / "croprot_external_ood_main_table_values.csv"
            ),
            "latex_rows": str(
                dirs["results"]
                / "croprot_external_ood_latex_rows.txt"
            ),
            "per_pair_metrics": str(
                dirs["results"]
                / "croprot_external_ood_per_pair_metrics.csv"
            ),
            "macro_summary": str(
                dirs["results"]
                / "croprot_external_ood_macro_summary.csv"
            ),
            "pooled_metrics": str(
                dirs["results"]
                / "croprot_external_ood_pooled_pixel_metrics.csv"
            ),
            "descriptive_intervals": str(
                dirs["results"]
                / "croprot_external_ood_descriptive_bootstrap.csv"
            ),
            "paired_differences": str(
                dirs["results"]
                / "croprot_external_ood_paired_differences.csv"
            ),
        },
        dirs["root"]
        / "completed_croprot_external_ood_summary.json",
    )

    print("\n" + "=" * 96)
    print("CROPROT EXTERNAL OOD EVALUATION COMPLETE")
    print("Output:", dirs["root"])
    print(
        "\nPaper-table values "
        "(scene-macro over all six pairs):"
    )
    print(
        table_df[
            [
                "display_name",
                "P",
                "R",
                "F1",
                "K",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )
    print("\nLaTeX-ready rows:")
    print(
        (
            dirs["results"]
            / "croprot_external_ood_latex_rows.txt"
        ).read_text(encoding="utf-8")
    )
    print(
        "Interpret cautiously: these six pairs form a "
        "preliminary semantic-shift probe, not a large-scale "
        "cross-domain benchmark."
    )
    print("=" * 96)
    return dirs["root"]


# =============================================================================
# 6. Lightweight local smoke test
# =============================================================================

def _smoke_test(
    v24_source: Optional[str] = None,
    v26_source: Optional[str] = None,
    local_zip: Optional[str] = None,
) -> None:
    if not v24_source or not v26_source or not local_zip:
        print(
            "[smoke] skipped: local v2.4 source, v2.6 source, "
            "and CropRot ZIP were not supplied"
        )
        return

    v24 = import_module_from_path(
        Path(v24_source),
        "croprot_external_ood_v24_smoke",
        "croprot_external_ood_v24_smoke.py",
    )
    v26 = import_module_from_path(
        Path(v26_source),
        "croprot_external_ood_v26_smoke",
        "croprot_external_ood_v26_smoke.py",
    )
    cfg = v26.Config()
    cfg.quick_start = True
    cfg.use_amp = False

    extract = Path("/tmp/croprot_external_ood_v2_9_smoke")
    if extract.exists():
        shutil.rmtree(extract)
    extract.mkdir(parents=True)
    with zipfile.ZipFile(local_zip, "r") as archive:
        archive.extractall(extract)
    root = extract / "crop_rotation"
    scenes = resolve_all_valid_scenes(root)
    meta = build_croprot_scene_meta(
        root,
        [scenes[0]],
    )
    cache = v24.load_scene_cache(
        meta,
        [scenes[0]],
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model = v24.build_model(cfg).to(device)
    x1 = np.asarray(cache[scenes[0]]["x1"])[:, :128, :128]
    x2 = np.asarray(cache[scenes[0]]["x2"])[:, :128, :128]
    x = torch.from_numpy(
        np.concatenate([x1, x2], axis=0)
    ).unsqueeze(0).float().to(device)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        pred = probs.argmax(dim=1)
    assert logits.shape == (1, 2, 128, 128)
    assert pred.shape == (1, 128, 128)
    assert len(scenes) == EXPECTED_VALID_PAIRS
    print(
        "[smoke] OK | "
        f"pairs={len(scenes)} "
        f"model={model.__class__.__name__} "
        f"params={v24.count_parameters(model):,} "
        f"logits={tuple(logits.shape)}"
    )


if __name__ == "__main__":
    run_croprot_external_ood()
