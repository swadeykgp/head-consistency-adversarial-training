# -*- coding: utf-8 -*-
"""
OSCD matched PGD-AT add-on v2.7
===============================

Train only one additional PGD adversarial-training branch, starting from the
same shared clean checkpoint and using the same architecture, dense patches,
scene split, checkpoint-selection protocol, and frozen physical-OOD test
matrix as the latest completed v2.6 factorial run.

This is an add-on: Standard, PhysAug, HCAT, and Hybrid are not retrained.

Primary PGD-AT configuration
----------------------------
* L-infinity epsilon: 0.02 in reflectance-like [0,1] input space
* 3 projected-gradient steps with random start
* epsilon ramp over the first 25% of branch training
* 0.5 clean supervised loss + 0.5 adversarial supervised loss
* attack objective: weighted pixelwise cross-entropy
* model-update objective: the same CE + Dice supervised loss used by v2.6
* 18 branch epochs by default
* checkpoint selection starts only after the epsilon ramp is complete

The trained PGD-AT model is evaluated under the exact frozen physical-shift
matrix from v2.6. This measures whether generic adversarial training transfers
to the deployment-oriented acquisition shifts, while also recording its
training cost.
"""

from __future__ import annotations

import copy
import dataclasses
import gc
import importlib.util
import json
import math
import os
import random
import re
import shutil
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm.auto import tqdm


# =============================================================================
# 0. User settings
# =============================================================================

V26_PARENT_DIR = (
    "/content/drive/MyDrive/CD_Verify/"
    "SPAICE_HCAT_FINAL_FACTORIAL_V2_6"
)
V26_RUN_DIR_OVERRIDE: Optional[str] = None

OUTPUT_PARENT = (
    "/content/drive/MyDrive/CD_Verify/"
    "SPAICE_HCAT_PGD_ADDON_V2_7"
)

PGD_EPSILON = 0.02
PGD_STEPS = 3
PGD_RANDOM_START = True
PGD_CLEAN_WEIGHT = 0.50
PGD_EPSILON_RAMP_FRACTION = 0.25
PGD_BRANCH_LR = 7.5e-5
PGD_WEIGHT_DECAY = 5e-4
PGD_GRAD_CLIP = 5.0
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

    candidates: List[Path] = []
    for p in parent.iterdir():
        if not p.is_dir():
            continue
        required = (
            p / "completed_final_factorial_summary.json",
            p / "final_trial_config.json",
            p / "scene_split.json",
            p / "frozen_official_test_condition_matrix.json",
            p / "results" / "official_test_all_scene_metrics.csv",
            p / "checkpoints" / "reused_v2_4_shared_clean_warm_start.pt",
            p / "source",
        )
        if all(x.exists() for x in required):
            candidates.append(p)

    if not candidates:
        raise FileNotFoundError(
            "No completed v2.6 run was found. Wait for the rerun to finish "
            "or set V26_RUN_DIR_OVERRIDE explicitly."
        )

    candidates.sort(
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    print("[auto-detect] completed v2.6 run:", candidates[0])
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
                "# Sanitized from Colab execution history.\n"
                + candidate,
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
    return v26.Config(**kwargs)


def create_dirs(v26_run: Path) -> Dict[str, Path]:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = (
        Path(OUTPUT_PARENT)
        / f"pgd_addon_for_{v26_run.name}_{stamp}"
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
    target = dirs["source"] / "oscd_pgd_addon_v2_7_executed.py"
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
            and "OSCD matched PGD-AT add-on v2.7" in cell
        ]
        if not matches:
            raise RuntimeError("Current v2.7 cell not found.")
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
# 2. PGD attack and matched training
# =============================================================================

def linear_ramp(
    epoch_index: int,
    total_epochs: int,
    fraction: float,
) -> float:
    ramp_epochs = max(
        1,
        int(math.ceil(total_epochs * fraction)),
    )
    return float(
        min(1.0, (epoch_index + 1) / ramp_epochs)
    )


def pgd_linf_attack(
    model: nn.Module,
    x: torch.Tensor,
    target: torch.Tensor,
    class_weights: torch.Tensor,
    epsilon: float,
    steps: int,
    random_start: bool,
    generator: torch.Generator,
) -> torch.Tensor:
    if epsilon <= 0 or steps <= 0:
        return x.detach()

    x0 = x.detach()
    if random_start:
        noise = torch.empty_like(x0).uniform_(
            -epsilon,
            epsilon,
            generator=generator,
        )
        adv = (x0 + noise).clamp(0.0, 1.0)
    else:
        adv = x0.clone()

    step_size = max(
        epsilon / max(steps - 0.5, 1.0),
        epsilon / steps,
    )
    was_training = model.training
    model.eval()

    for _ in range(steps):
        adv.requires_grad_(True)
        logits = model(adv)
        attack_loss = F.cross_entropy(
            logits,
            target,
            weight=class_weights,
        )
        gradient = torch.autograd.grad(
            attack_loss,
            adv,
            only_inputs=True,
        )[0]
        adv = adv.detach() + step_size * gradient.sign()
        adv = torch.maximum(
            torch.minimum(adv, x0 + epsilon),
            x0 - epsilon,
        )
        adv = adv.clamp(0.0, 1.0).detach()

    model.train(was_training)
    return adv


def train_pgd_epoch(
    v24,
    model: nn.Module,
    loader,
    optimizer,
    scaler,
    class_weights: torch.Tensor,
    cfg,
    device: torch.device,
    epoch_index: int,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    total_pixels = 0
    total_clean_loss = 0.0
    total_adv_loss = 0.0
    batches = 0
    tp = tn = fp = fn = 0
    start = time.time()

    epsilon = PGD_EPSILON * linear_ramp(
        epoch_index,
        cfg.branch_epochs,
        PGD_EPSILON_RAMP_FRACTION,
    )
    attack_generator = torch.Generator(
        device=device
    ).manual_seed(
        v24.cfg_seed_hash(
            SEED,
            "matched_pgdat",
            epoch_index,
        )
    )
    amp_enabled = bool(
        cfg.use_amp and device.type == "cuda"
    )

    for x, y, _scene in tqdm(
        loader,
        desc=f"train pgdat e{epoch_index + 1}",
        leave=False,
    ):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        # Attack construction remains in full precision.
        with torch.enable_grad():
            x_adv = pgd_linf_attack(
                model,
                x,
                y,
                class_weights,
                epsilon,
                PGD_STEPS,
                PGD_RANDOM_START,
                attack_generator,
            )

        ctx = (
            torch.amp.autocast(
                device_type="cuda",
                enabled=amp_enabled,
            )
            if device.type == "cuda"
            else nullcontext()
        )
        with ctx:
            clean_logits = model(x)
            adv_logits = model(x_adv)
            clean_loss, _ = (
                v24.supervised_segmentation_loss(
                    clean_logits,
                    y,
                    class_weights,
                    cfg.dice_weight,
                )
            )
            adv_loss, _ = (
                v24.supervised_segmentation_loss(
                    adv_logits,
                    y,
                    class_weights,
                    cfg.dice_weight,
                )
            )
            loss = (
                PGD_CLEAN_WEIGHT * clean_loss
                + (1.0 - PGD_CLEAN_WEIGHT) * adv_loss
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            PGD_GRAD_CLIP,
        )
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            pred = clean_logits.argmax(dim=1)
            yt = y.reshape(-1)
            yp = pred.reshape(-1)
            tp += int(((yt == 1) & (yp == 1)).sum())
            tn += int(((yt == 0) & (yp == 0)).sum())
            fp += int(((yt == 0) & (yp == 1)).sum())
            fn += int(((yt == 1) & (yp == 0)).sum())

        pixels = int(y.numel())
        total_pixels += pixels
        total_loss += float(loss.detach()) * pixels
        total_clean_loss += float(clean_loss.detach())
        total_adv_loss += float(adv_loss.detach())
        batches += 1

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = (
        2.0 * precision * recall
        / max(precision + recall, 1e-12)
    )
    specificity = tn / max(tn + fp, 1)

    return {
        "train_loss": total_loss / max(total_pixels, 1),
        "train_clean_supervised": (
            total_clean_loss / max(batches, 1)
        ),
        "train_adv_supervised": (
            total_adv_loss / max(batches, 1)
        ),
        "train_change_f1": float(f1),
        "train_change_recall": float(recall),
        "train_specificity": float(specificity),
        "pgd_epsilon": float(epsilon),
        "pgd_steps": int(PGD_STEPS),
        "epoch_seconds": float(time.time() - start),
    }


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer,
    scheduler,
    epoch: int,
    metrics: Mapping[str, object],
    cfg,
) -> None:
    torch.save(
        {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "epoch": int(epoch),
            "metrics": dict(metrics),
            "config": dataclasses.asdict(cfg),
            "method": "pgdat",
            "pgd": {
                "epsilon": PGD_EPSILON,
                "steps": PGD_STEPS,
                "random_start": PGD_RANDOM_START,
                "clean_weight": PGD_CLEAN_WEIGHT,
                "epsilon_ramp_fraction": (
                    PGD_EPSILON_RAMP_FRACTION
                ),
            },
        },
        path,
    )


def train_pgd_branch(
    v24,
    v26,
    warm_start: Path,
    cfg,
    loader,
    scene_cache,
    dev_scenes,
    class_weights,
    dirs,
    device,
) -> Tuple[Path, Path, pd.DataFrame, Dict[str, object]]:
    set_seed(SEED, cfg.deterministic_torch)

    model = v24.build_model(cfg).to(device)
    payload = torch_load(warm_start, device)
    model.load_state_dict(payload["model_state"])

    optimizer = AdamW(
        model.parameters(),
        lr=PGD_BRANCH_LR,
        weight_decay=PGD_WEIGHT_DECAY,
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

    best_path = dirs["checkpoints"] / "pgdat_best.pt"
    last_path = dirs["checkpoints"] / "pgdat_last.pt"
    best_score = -float("inf")
    best_epoch = 0
    history: List[Dict[str, float]] = []
    start = time.time()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(cfg.branch_epochs):
        row = train_pgd_epoch(
            v24,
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

        eligible = epoch + 1 >= cfg.selection_start_epoch
        scheduled = (
            (epoch + 1) % cfg.dev_selection_every == 0
            or epoch == cfg.branch_epochs - 1
        )
        if eligible and scheduled:
            dev = v26.evaluate_dev_selection(
                v24,
                model,
                scene_cache,
                dev_scenes,
                cfg,
                device,
            )
            scheduler.step(dev["dev_selection_score"])
            if dev["dev_selection_score"] > best_score:
                best_score = float(
                    dev["dev_selection_score"]
                )
                best_epoch = epoch + 1
                save_checkpoint(
                    best_path,
                    model,
                    optimizer,
                    scheduler,
                    epoch + 1,
                    dev,
                    cfg,
                )

        row.update(dev)
        row.update(
            {
                "epoch": epoch + 1,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        history.append(row)
        print(
            f"[pgdat] epoch={epoch + 1}/{cfg.branch_epochs} "
            f"eps={row['pgd_epsilon']:.4f} "
            f"trainF1={row['train_change_f1']:.4f} "
            f"devScore="
            f"{row['dev_selection_score'] if np.isfinite(row['dev_selection_score']) else float('nan'):.4f}"
        )

    if best_epoch == 0:
        dev = v26.evaluate_dev_selection(
            v24,
            model,
            scene_cache,
            dev_scenes,
            cfg,
            device,
        )
        best_epoch = len(history)
        best_score = float(dev["dev_selection_score"])
        save_checkpoint(
            best_path,
            model,
            optimizer,
            scheduler,
            best_epoch,
            dev,
            cfg,
        )

    save_checkpoint(
        last_path,
        model,
        optimizer,
        scheduler,
        len(history),
        history[-1],
        cfg,
    )

    history_df = pd.DataFrame(history)
    history_df.to_csv(
        dirs["results"] / "pgdat_history.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.plot(
        history_df["epoch"],
        history_df["train_change_f1"],
        marker="o",
        label="train patch change-F1",
    )
    selected = history_df.dropna(
        subset=["dev_selection_score"]
    )
    if not selected.empty:
        ax.plot(
            selected["epoch"],
            selected["dev_selection_score"],
            marker="s",
            label="dev robust selection score",
        )
    ax.set_xlabel("Branch epoch")
    ax.set_ylabel("Score")
    ax.set_title("Matched PGD-AT branch")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        dirs["figures"] / "pgdat_training_curve.png",
        dpi=180,
    )
    plt.close(fig)

    resource = {
        "method": "pgdat",
        "best_epoch": int(best_epoch),
        "best_dev_selection_score": float(best_score),
        "branch_seconds": float(time.time() - start),
        "peak_gpu_memory_mb": (
            float(
                torch.cuda.max_memory_allocated()
                / 1024**2
            )
            if torch.cuda.is_available()
            else 0.0
        ),
        "parameters": int(v24.count_parameters(model)),
        "training_forward_passes_per_batch": int(
            PGD_STEPS + 2
        ),
        "input_gradient_steps_per_batch": int(PGD_STEPS),
        "iterative_inner_maximisation": True,
        "pgd_epsilon": float(PGD_EPSILON),
        "pgd_steps": int(PGD_STEPS),
    }

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return best_path, last_path, history_df, resource


# =============================================================================
# 3. Combined summaries including PGD-AT
# =============================================================================

def generic_paired_comparisons(
    v24,
    all_scene_df: pd.DataFrame,
    repeats: int,
    seed: int,
) -> pd.DataFrame:
    methods = [
        method
        for method in (
            "pgdat",
            "hcat",
            "physaug",
            "hybrid",
            "standard",
        )
        if method in all_scene_df["method"].unique()
    ]
    pairs = [
        ("hcat", "pgdat"),
        ("physaug", "pgdat"),
        ("pgdat", "standard"),
        ("hcat", "physaug"),
    ]
    pairs = [
        pair
        for pair in pairs
        if pair[0] in methods and pair[1] in methods
    ]

    rows: List[Dict[str, object]] = []
    for condition in all_scene_df["condition"].unique():
        cdf = all_scene_df[
            all_scene_df["condition"] == condition
        ]
        for method_a, method_b in pairs:
            a = cdf[cdf["method"] == method_a][
                ["scene", "change_f1", "change_iou"]
            ]
            b = cdf[cdf["method"] == method_b][
                ["scene", "change_f1", "change_iou"]
            ]
            merged = a.merge(
                b,
                on="scene",
                suffixes=("_a", "_b"),
                validate="one_to_one",
            )
            for metric in ("change_f1", "change_iou"):
                mean, lo, hi, n = (
                    v24.paired_scene_bootstrap(
                        merged,
                        metric,
                        repeats,
                        v24.cfg_seed_hash(
                            seed,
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


def load_frozen_conditions(path: Path):
    with path.open("r", encoding="utf-8") as f:
        rows = json.load(f)
    conditions = []
    for row in rows:
        converted = dict(row)
        converted["recipe"] = tuple(
            tuple(step) for step in row["recipe"]
        )
        conditions.append(converted)
    return conditions


# =============================================================================
# 4. Main
# =============================================================================

def run_pgd_addon() -> Path:
    mount_drive()
    set_seed(SEED)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    source_run = resolve_completed_v26_run()
    v26_source = resolve_source(source_run, "v2_6")
    v26 = import_module_from_path(
        v26_source,
        "oscd_hcat_v26_for_pgd_addon",
        "oscd_hcat_v26_for_pgd_addon.py",
    )

    protocol_path = (
        source_run / "final_factorial_protocol.json"
    )
    with protocol_path.open("r", encoding="utf-8") as f:
        protocol = json.load(f)

    v24_run = Path(protocol["source_v2_4_run"])
    v24_source = v26.resolve_v24_source(v24_run)
    v24 = import_module_from_path(
        v24_source,
        "oscd_hcat_v24_for_pgd_addon",
        "oscd_hcat_v24_for_pgd_addon.py",
    )

    cfg = reconstruct_v26_config(
        v26,
        source_run / "final_trial_config.json",
    )
    dirs = create_dirs(source_run)
    save_current_source(dirs)
    shutil.copy2(v26_source, dirs["source"] / v26_source.name)
    shutil.copy2(v24_source, dirs["source"] / v24_source.name)

    print("=" * 92)
    print("MATCHED OSCD PGD-AT ADD-ON V2.7")
    print("Device:", device)
    print("Source v2.6 run:", source_run)
    print("Output:", dirs["root"])
    print(
        f"PGD: epsilon={PGD_EPSILON}, steps={PGD_STEPS}, "
        f"random_start={PGD_RANDOM_START}"
    )
    print("=" * 92)

    with (source_run / "scene_split.json").open(
        "r",
        encoding="utf-8",
    ) as f:
        split = json.load(f)
    train_scenes = list(split["train_scenes"])
    dev_scenes = list(split["dev_scenes"])
    test_scenes = list(split["test_scenes"])

    root = Path(cfg.oscd_root)
    scene_meta = v24.discover_oscd_scenes(root)
    selected_scenes = sorted(
        set(train_scenes + dev_scenes + test_scenes)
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

    warm_start = (
        source_run
        / "checkpoints"
        / "reused_v2_4_shared_clean_warm_start.pt"
    )
    loader = v24.make_train_loader(
        cfg,
        scene_cache,
        records,
    )

    best_path, last_path, history, resource = (
        train_pgd_branch(
            v24,
            v26,
            warm_start,
            cfg,
            loader,
            scene_cache,
            dev_scenes,
            class_weights,
            dirs,
            device,
        )
    )

    conditions = load_frozen_conditions(
        source_run
        / "frozen_official_test_condition_matrix.json"
    )
    with (
        source_run
        / "completed_final_factorial_summary.json"
    ).open("r", encoding="utf-8") as f:
        completed = json.load(f)
    showcase_name = str(
        completed["dev_selected_showcase"]
    )

    pgd_df = v26.evaluate_test_suite(
        v24,
        "pgdat",
        best_path,
        conditions,
        cfg,
        scene_cache,
        test_scenes,
        showcase_name,
        dirs,
        device,
    )
    pgd_df.to_csv(
        dirs["results"]
        / "pgdat_official_test_scene_metrics.csv",
        index=False,
    )

    existing = pd.read_csv(
        source_run
        / "results"
        / "official_test_all_scene_metrics.csv"
    )
    combined = pd.concat(
        [existing, pgd_df],
        ignore_index=True,
    )
    combined.to_csv(
        dirs["results"]
        / "combined_five_method_official_test_scene_metrics.csv",
        index=False,
    )

    summary = v26.bootstrap_summary(
        v24,
        combined,
        cfg,
    )
    summary.to_csv(
        dirs["results"]
        / "combined_five_method_robustness_summary.csv",
        index=False,
    )
    paper = v26.paper_facing_summary(
        summary,
        showcase_name,
    )
    paper.to_csv(
        dirs["results"]
        / "combined_five_method_paper_summary.csv",
        index=False,
    )
    paired = generic_paired_comparisons(
        v24,
        combined,
        cfg.bootstrap_repeats,
        cfg.seed,
    )
    paired.to_csv(
        dirs["results"]
        / "pgdat_paired_scene_bootstrap_differences.csv",
        index=False,
    )

    existing_resources_path = (
        source_run
        / "results"
        / "training_resource_summary.csv"
    )
    if existing_resources_path.exists():
        resources = pd.read_csv(existing_resources_path)
        resources = pd.concat(
            [resources, pd.DataFrame([resource])],
            ignore_index=True,
        )
    else:
        resources = pd.DataFrame([resource])
    resources.to_csv(
        dirs["results"]
        / "combined_training_resource_summary.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    plot_df = paper.set_index("method")
    available = [
        method
        for method in (
            "standard",
            "physaug",
            "hcat",
            "hybrid",
            "pgdat",
        )
        if method in plot_df.index
    ]
    x = np.arange(len(available))
    ax.bar(
        x,
        plot_df.loc[
            available,
            "clean_change_f1",
        ].to_numpy(),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(available)
    ax.set_ylabel("Clean full-scene change F1")
    ax.set_title("Matched five-method OSCD comparison")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(
        dirs["figures"]
        / "five_method_clean_f1.png",
        dpi=180,
    )
    plt.close(fig)

    save_json(
        {
            "source_v2_6_run": str(source_run),
            "pgd_epsilon": PGD_EPSILON,
            "pgd_steps": PGD_STEPS,
            "pgd_random_start": PGD_RANDOM_START,
            "pgd_clean_weight": PGD_CLEAN_WEIGHT,
            "epsilon_ramp_fraction": (
                PGD_EPSILON_RAMP_FRACTION
            ),
            "branch_epochs": cfg.branch_epochs,
            "same_warm_start_as_v2_6": True,
            "same_dense_records_as_v2_6_seed": True,
            "same_dev_selection_protocol_as_v2_6": True,
            "same_frozen_test_matrix_as_v2_6": True,
            "test_labels_used_for_training_or_selection": False,
            "interpretation": (
                "PGD-AT is evaluated on physical OOD shifts to test "
                "cross-threat transfer; this cell does not claim a full "
                "adversarial-robustness benchmark."
            ),
        },
        dirs["root"] / "pgd_addon_protocol.json",
    )
    save_json(
        {
            "output_folder": str(dirs["root"]),
            "pgd_best_checkpoint": str(best_path),
            "pgd_last_checkpoint": str(last_path),
            "combined_paper_summary": str(
                dirs["results"]
                / "combined_five_method_paper_summary.csv"
            ),
            "paired_comparisons": str(
                dirs["results"]
                / "pgdat_paired_scene_bootstrap_differences.csv"
            ),
            "resource_summary": str(
                dirs["results"]
                / "combined_training_resource_summary.csv"
            ),
        },
        dirs["root"] / "completed_pgd_addon_summary.json",
    )

    print("\n" + "=" * 92)
    print("PGD-AT ADD-ON COMPLETE")
    print("Output:", dirs["root"])
    print("\nFive-method paper-facing summary:")
    print(paper.to_string(index=False))
    print("=" * 92)
    return dirs["root"]


# =============================================================================
# 5. Local smoke test
# =============================================================================

def _smoke_test(
    v24_source: Optional[str] = None,
) -> None:
    if v24_source is None:
        print("[smoke] skipped: no local v2.4 source supplied")
        return

    source = Path(v24_source)
    v24 = import_module_from_path(
        source,
        "oscd_hcat_v24_pgd_smoke",
        "oscd_hcat_v24_pgd_smoke.py",
    )
    cfg = copy.deepcopy(v24.CFG)
    cfg.use_amp = False
    cfg.quick_start = True
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    model = v24.build_model(cfg).to(device)
    x = torch.rand(2, 26, 128, 128, device=device)
    y = torch.randint(0, 2, (2, 128, 128), device=device)
    weights = torch.tensor([1.0, 2.0], device=device)
    gen = torch.Generator(device=device).manual_seed(7)
    adv = pgd_linf_attack(
        model,
        x,
        y,
        weights,
        epsilon=0.02,
        steps=3,
        random_start=True,
        generator=gen,
    )
    assert adv.shape == x.shape
    assert float((adv - x).abs().max()) <= 0.02001
    logits = model(adv)
    loss, _ = v24.supervised_segmentation_loss(
        logits,
        y,
        weights,
        cfg.dice_weight,
    )
    assert torch.isfinite(loss)
    print(
        "[smoke] OK | "
        f"params={v24.count_parameters(model):,} "
        f"max_delta={float((adv-x).abs().max()):.5f} "
        f"loss={float(loss.detach()):.4f}"
    )


if __name__ == "__main__":
    run_pgd_addon()
