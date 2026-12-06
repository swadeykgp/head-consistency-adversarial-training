# -*- coding: utf-8 -*-
"""
Established OSCD models: resumable matched fine-tuning suite v3.2
=================================================================

This script starts from the exact checkpoints that passed the completed v3.1
baseline audit and runs four matched five-epoch adaptations for each of:

    EncDec-LiRPA, AttU-Net, FALCONet-MHA

Branches:

    Clean-FT, PhysAug, HCAT, PGD-AT

Scientific controls
-------------------
* The exact checkpoint paths are read from the completed baseline audit.
* All original OSCD training scenes are used.
* Historical 128x128 patches with stride 63 are retained.
* Historical weighted cross-entropy, horizontal flip, and 90-degree rotations
  are retained.
* Within each architecture, every branch receives the same patch records,
  epoch-wise shuffle, augmentation, optimiser, learning-rate schedule, and
  number of updates.
* PhysAug and HCAT receive the same deterministic coherent full-scene shift in
  every scene and epoch. Shifts are applied before whole-date standardisation.
* PGD-AT uses 3-step L-infinity attacks in raw reflectance-like [0,1] space,
  followed by fixed clean full-date preprocessing statistics.
* Fixed final-epoch checkpoints are used. OSCD test and CropRot are never used
  for training, tuning, or checkpoint selection.
* Training and evaluation are resumable at epoch, branch, and condition level.

The script imports the exact v3.1 source saved inside the completed baseline
run, avoiding a second independent copy of the model and evaluation code.
"""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import importlib.util
import json
import math
import random
import shutil
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ExponentialLR
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


# =============================================================================
# 0. Configuration
# =============================================================================

@dataclass
class FineTuneConfig:
    baseline_audit_parent: str = (
        "/content/drive/MyDrive/CD_Verify/"
        "SPAICE_ESTABLISHED_BASELINE_AUDIT_V3_1"
    )
    baseline_audit_run_override: Optional[str] = None
    baseline_source_override: Optional[str] = None

    output_parent: str = (
        "/content/drive/MyDrive/CD_Verify/"
        "SPAICE_ESTABLISHED_MATCHED_FINETUNE_V3_2"
    )
    run_tag: str = "matched_finetune_seed2489"

    patch_size: int = 128
    train_stride: int = 63
    batch_size_encdec: int = 8
    batch_size_attunet: int = 2
    batch_size_falconet: int = 8
    num_workers: int = 0

    epochs: int = 5
    learning_rate: float = 5e-5
    weight_decay: float = 1e-4
    scheduler_gamma: float = 0.95
    gradient_clip_norm: float = 5.0
    use_amp: bool = True

    # Historical weighted-cross-entropy convention.
    fp_modifier: float = 10.0

    physaug_clean_weight: float = 0.50
    hcat_lambda: float = 0.35
    hcat_tau: float = 0.10
    pgd_clean_weight: float = 0.50

    pgd_epsilon: float = 0.02
    pgd_steps: int = 3
    pgd_random_start: bool = True
    pgd_ramp_fraction: float = 0.25
    perturbation_ramp_fraction: float = 0.25

    methods: Tuple[str, ...] = (
        "cleanft",
        "physaug",
        "hcat",
        "pgdat",
    )
    architectures: Tuple[str, ...] = (
        "encdec",
        "attunet",
        "falconet",
    )

    seed: int = 2489
    deterministic_torch: bool = True
    save_epoch_checkpoints: bool = True
    save_prediction_masks: bool = False
    bootstrap_repeats: int = 3000

    def batch_size(self, architecture: str) -> int:
        return int(getattr(self, f"batch_size_{architecture}"))


CFG = FineTuneConfig()

METHOD_DISPLAY = {
    "vanilla": "Vanilla",
    "cleanft": "Clean-FT",
    "physaug": "PhysAug",
    "hcat": "HCAT",
    "pgdat": "PGD-AT",
}

CORRUPTIONS = (
    "drift",
    "illumination",
    "calibration",
    "blur",
)


# =============================================================================
# 1. General utilities and baseline-source import
# =============================================================================

def mount_drive() -> None:
    try:
        from google.colab import drive  # type: ignore
        drive.mount("/content/drive")
    except Exception as exc:
        print(f"[Drive] mount skipped: {exc}")


def stable_seed(*parts: object) -> int:
    text = "|".join(str(part) for part in parts)
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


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


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, indent=2, default=json_default),
        encoding="utf-8",
    )


def torch_load(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def resolve_completed_baseline_audit(cfg: FineTuneConfig) -> Path:
    if cfg.baseline_audit_run_override is not None:
        run = Path(cfg.baseline_audit_run_override)
        required = (
            run / "results" / "clean_reproduction_gate.csv",
            run / "results" / "strict_checkpoint_audit.csv",
            run / "results" / "all_per_scene_metrics.csv",
        )
        if not all(path.exists() for path in required):
            raise FileNotFoundError(f"Incomplete baseline audit: {run}")
        return run

    parent = Path(cfg.baseline_audit_parent)
    if not parent.exists():
        raise FileNotFoundError(f"Baseline audit parent missing: {parent}")

    candidates = []
    for run in parent.iterdir():
        if not run.is_dir():
            continue
        required = (
            run / "results" / "clean_reproduction_gate.csv",
            run / "results" / "strict_checkpoint_audit.csv",
            run / "results" / "all_per_scene_metrics.csv",
            run / "completed_established_baseline_audit.json",
        )
        if all(path.exists() for path in required):
            candidates.append(run)
    if not candidates:
        raise FileNotFoundError("No completed v3.1 baseline audit found.")
    candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0]


def resolve_baseline_source(
    audit_run: Path,
    cfg: FineTuneConfig,
) -> Path:
    if cfg.baseline_source_override is not None:
        path = Path(cfg.baseline_source_override)
        if not path.exists():
            raise FileNotFoundError(f"Baseline source override missing: {path}")
        return path

    source_dir = audit_run / "source"
    patterns = (
        "*baseline_audit_v3_1*executed*.py",
        "*baseline_audit_v3_1*.py",
        "*.py",
    )
    for pattern in patterns:
        matches = sorted(source_dir.glob(pattern))
        if matches:
            return matches[0]

    fallbacks = (
        Path("./oscd_established_models_baseline_audit_v3_1.py"),
        Path("/content/oscd_established_models_baseline_audit_v3_1.py"),
    )
    for path in fallbacks:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"No v3.1 source found under {source_dir}. "
        "Set CFG.baseline_source_override."
    )


def import_module_from_path(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def verify_baseline_gate(audit_run: Path) -> pd.DataFrame:
    gate = pd.read_csv(audit_run / "results" / "clean_reproduction_gate.csv")
    required = {"encdec", "attunet", "falconet"}
    if set(gate["model"]) != required:
        raise RuntimeError("Baseline gate does not contain the three models.")
    if not gate["passed"].astype(bool).all():
        raise RuntimeError("At least one baseline clean gate failed.")
    return gate


def audited_checkpoint_map(audit_run: Path) -> Dict[str, Path]:
    audit = pd.read_csv(audit_run / "results" / "strict_checkpoint_audit.csv")
    result = {}
    for architecture in CFG.architectures:
        row = audit[audit["model"] == architecture]
        if len(row) != 1:
            raise RuntimeError(f"Cannot resolve checkpoint for {architecture}.")
        path = Path(str(row.iloc[0]["checkpoint"]))
        if not path.exists():
            raise FileNotFoundError(f"Audited checkpoint missing: {path}")
        result[architecture] = path
    return result


def create_dirs(cfg: FineTuneConfig) -> Dict[str, Path]:
    root = Path(cfg.output_parent) / cfg.run_tag
    dirs = {
        "root": root,
        "checkpoints": root / "checkpoints",
        "results": root / "results",
        "records": root / "records",
        "figures": root / "figures",
        "predictions": root / "prediction_masks",
        "source": root / "source",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    try:
        if "__file__" in globals() and Path(__file__).exists():
            shutil.copy2(
                Path(__file__),
                dirs["source"] / "oscd_established_matched_finetune_v3_2_executed.py",
            )
    except Exception as exc:
        (dirs["source"] / "source_snapshot_error.txt").write_text(
            str(exc), encoding="utf-8"
        )
    return dirs


# =============================================================================
# 2. Historical training cache and exact patch records
# =============================================================================

@dataclass(frozen=True)
class PatchRecord:
    scene: str
    top: int
    left: int
    index: int


@dataclass
class SceneData:
    raw_t1: np.ndarray
    raw_t2: np.ndarray
    clean_t1: np.ndarray
    clean_t2: np.ndarray
    mask: np.ndarray
    mean_t1: float
    std_t1: float
    mean_t2: float
    std_t2: float


class HistoricalTrainingCache:
    def __init__(
        self,
        base,
        oscd_root: Path,
        scenes: Sequence[str],
        cfg: FineTuneConfig,
    ):
        self.base = base
        self.root = oscd_root
        self.scenes = list(scenes)
        self.cfg = cfg
        self.clean: Dict[str, SceneData] = {}
        self.shifted_epoch: Optional[int] = None
        self.shifted: Dict[str, Tuple[np.ndarray, np.ndarray, str, float]] = {}

        for scene in tqdm(self.scenes, desc="Loading OSCD training scenes"):
            t1_original, t2_original, mask = base.read_scene_raw(self.root / scene)
            raw_t1 = base.raw_to_reflectance_like(t1_original).astype(np.float32)
            raw_t2 = base.raw_to_reflectance_like(t2_original).astype(np.float32)
            self.clean[scene] = SceneData(
                raw_t1=raw_t1,
                raw_t2=raw_t2,
                clean_t1=base.whole_date_standardise(raw_t1),
                clean_t2=base.whole_date_standardise(raw_t2),
                mask=mask.astype(np.uint8),
                mean_t1=float(raw_t1.mean()),
                std_t1=float(raw_t1.std()),
                mean_t2=float(raw_t2.mean()),
                std_t2=float(raw_t2.std()),
            )

    def patch_records(self) -> List[PatchRecord]:
        records: List[PatchRecord] = []
        patch = self.cfg.patch_size
        stride = self.cfg.train_stride
        index = 0
        for scene in self.scenes:
            height, width = self.clean[scene].mask.shape
            n_rows = int(math.ceil((height - patch + 1) / stride))
            n_cols = int(math.ceil((width - patch + 1) / stride))
            for row in range(n_rows):
                for col in range(n_cols):
                    top = stride * row
                    left = stride * col
                    if top + patch > height or left + patch > width:
                        continue
                    records.append(PatchRecord(scene, top, left, index))
                    index += 1
        if not records:
            raise RuntimeError("No historical training patches were built.")
        return records

    def class_weights(self) -> torch.Tensor:
        total = 0
        changed = 0
        for scene in self.scenes:
            mask = self.clean[scene].mask
            total += int(mask.size)
            changed += int(mask.sum())
        fraction = changed / max(total, 1)
        return torch.tensor(
            [
                self.cfg.fp_modifier * 2.0 * fraction,
                2.0 * (1.0 - fraction),
            ],
            dtype=torch.float32,
        )

    def prepare_shifted_epoch(self, epoch_index: int) -> None:
        if self.shifted_epoch == epoch_index:
            return
        self.shifted = {}
        ramp_epochs = max(
            1,
            int(math.ceil(self.cfg.epochs * self.cfg.perturbation_ramp_fraction)),
        )
        amplitude = min(1.0, (epoch_index + 1) / ramp_epochs)

        for scene in self.scenes:
            data = self.clean[scene]
            choice_rng = np.random.default_rng(
                stable_seed(self.cfg.seed, "shift_choice", epoch_index, scene)
            )
            corruption = CORRUPTIONS[int(choice_rng.integers(0, len(CORRUPTIONS)))]
            multiplier = self.base.challenge_scale(self.base.CFG, corruption)
            shifted_dates = []
            for date_name, raw in (("t1", data.raw_t1), ("t2", data.raw_t2)):
                rng = np.random.default_rng(
                    stable_seed(
                        self.cfg.seed,
                        "full_scene_shift",
                        epoch_index,
                        scene,
                        date_name,
                        corruption,
                    )
                )
                full = self.base.apply_single_shift(
                    raw,
                    corruption,
                    "stress",
                    multiplier,
                    rng,
                )
                blended = (
                    raw + float(amplitude) * (full - raw)
                ).clip(0.0, 1.0).astype(np.float32)
                shifted_dates.append(self.base.whole_date_standardise(blended))
            self.shifted[scene] = (
                shifted_dates[0],
                shifted_dates[1],
                corruption,
                float(amplitude),
            )
        self.shifted_epoch = epoch_index


def deterministic_geometry(
    seed: int,
    epoch_index: int,
    record_index: int,
) -> Tuple[bool, int]:
    rng = np.random.default_rng(
        stable_seed(seed, "historical_geometry", epoch_index, record_index)
    )
    return bool(rng.random() > 0.5), int(rng.integers(0, 4))


def transform_tensor(
    tensor: torch.Tensor,
    horizontal_flip: bool,
    rotations: int,
) -> torch.Tensor:
    if horizontal_flip:
        tensor = torch.flip(tensor, dims=(-1,))
    if rotations:
        tensor = torch.rot90(tensor, rotations, dims=(-2, -1))
    return tensor.contiguous()


class HistoricalFineTuneDataset(Dataset):
    def __init__(
        self,
        cache: HistoricalTrainingCache,
        records: Sequence[PatchRecord],
        cfg: FineTuneConfig,
    ):
        self.cache = cache
        self.records = list(records)
        self.cfg = cfg
        self.epoch_index = 0
        self.need_shifted = False

    def set_epoch(self, epoch_index: int, need_shifted: bool) -> None:
        self.epoch_index = int(epoch_index)
        self.need_shifted = bool(need_shifted)
        if self.need_shifted:
            self.cache.prepare_shifted_epoch(self.epoch_index)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, item: int):
        record = self.records[item]
        data = self.cache.clean[record.scene]
        p = self.cfg.patch_size
        y0, x0 = record.top, record.left
        y1, x1 = y0 + p, x0 + p

        def chw(array: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(
                array[y0:y1, x0:x1].transpose(2, 0, 1)
            ).float()

        clean_t1 = chw(data.clean_t1)
        clean_t2 = chw(data.clean_t2)
        raw_t1 = chw(data.raw_t1)
        raw_t2 = chw(data.raw_t2)
        target = torch.from_numpy(data.mask[y0:y1, x0:x1]).long()

        if self.need_shifted:
            shifted_t1_full, shifted_t2_full, corruption, amplitude = (
                self.cache.shifted[record.scene]
            )
            shifted_t1 = chw(shifted_t1_full)
            shifted_t2 = chw(shifted_t2_full)
        else:
            shifted_t1 = clean_t1.clone()
            shifted_t2 = clean_t2.clone()
            corruption = "none"
            amplitude = 0.0

        flip, rotations = deterministic_geometry(
            self.cfg.seed,
            self.epoch_index,
            record.index,
        )
        clean_t1 = transform_tensor(clean_t1, flip, rotations)
        clean_t2 = transform_tensor(clean_t2, flip, rotations)
        shifted_t1 = transform_tensor(shifted_t1, flip, rotations)
        shifted_t2 = transform_tensor(shifted_t2, flip, rotations)
        raw_t1 = transform_tensor(raw_t1, flip, rotations)
        raw_t2 = transform_tensor(raw_t2, flip, rotations)
        target = transform_tensor(
            target.unsqueeze(0).float(), flip, rotations
        ).squeeze(0).long()

        return {
            "clean_t1": clean_t1,
            "clean_t2": clean_t2,
            "shifted_t1": shifted_t1,
            "shifted_t2": shifted_t2,
            "raw_t1": raw_t1,
            "raw_t2": raw_t2,
            "target": target,
            "stats": torch.tensor(
                [data.mean_t1, data.std_t1, data.mean_t2, data.std_t2],
                dtype=torch.float32,
            ),
            "scene": record.scene,
            "record_index": record.index,
            "corruption": corruption,
            "amplitude": float(amplitude),
        }


def make_loader(
    dataset: HistoricalFineTuneDataset,
    architecture: str,
    epoch_index: int,
    need_shifted: bool,
    cfg: FineTuneConfig,
) -> DataLoader:
    dataset.set_epoch(epoch_index, need_shifted)
    generator = torch.Generator().manual_seed(
        stable_seed(cfg.seed, "matched_patch_order", epoch_index)
    )
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size(architecture),
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=generator,
    )


# =============================================================================
# 3. Matched objectives
# =============================================================================

def hcat_hinge(
    shifted_logits: torch.Tensor,
    clean_logits: torch.Tensor,
    tau: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    clean_prediction = clean_logits.detach().argmax(dim=1)
    other = 1 - clean_prediction
    selected = torch.gather(
        shifted_logits,
        1,
        clean_prediction.unsqueeze(1),
    ).squeeze(1)
    alternative = torch.gather(
        shifted_logits,
        1,
        other.unsqueeze(1),
    ).squeeze(1)
    margin = selected - alternative
    loss = F.relu(float(tau) - margin).mean()
    with torch.no_grad():
        shifted_prediction = shifted_logits.argmax(dim=1)
        flip_rate = (shifted_prediction != clean_prediction).float().mean()
        active = (margin < float(tau)).float().mean()
    return loss, {
        "hcat_hinge": float(loss.detach()),
        "clean_shift_flip_rate": float(flip_rate),
        "hinge_active_fraction": float(active),
    }


def normalise_raw_pair(
    raw_t1: torch.Tensor,
    raw_t2: torch.Tensor,
    stats: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    mean1 = stats[:, 0].view(-1, 1, 1, 1)
    std1 = stats[:, 1].view(-1, 1, 1, 1).clamp_min(1e-8)
    mean2 = stats[:, 2].view(-1, 1, 1, 1)
    std2 = stats[:, 3].view(-1, 1, 1, 1).clamp_min(1e-8)
    return (raw_t1 - mean1) / std1, (raw_t2 - mean2) / std2


def pgd_attack_raw(
    model: nn.Module,
    raw_t1: torch.Tensor,
    raw_t2: torch.Tensor,
    stats: torch.Tensor,
    target: torch.Tensor,
    criterion: nn.Module,
    epsilon: float,
    steps: int,
    random_start: bool,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    clean = torch.cat([raw_t1, raw_t2], dim=1).detach()
    generator = torch.Generator(device=clean.device).manual_seed(seed)
    if random_start:
        noise = torch.empty_like(clean).uniform_(
            -epsilon,
            epsilon,
            generator=generator,
        )
        adversarial = (clean + noise).clamp(0.0, 1.0)
    else:
        adversarial = clean.clone()

    step_size = max(
        epsilon / max(steps - 0.5, 1.0),
        epsilon / max(steps, 1),
    )
    was_training = model.training
    model.eval()
    for _ in range(steps):
        adversarial.requires_grad_(True)
        t1, t2 = normalise_raw_pair(
            adversarial[:, :13],
            adversarial[:, 13:],
            stats,
        )
        loss = criterion(model(t1, t2), target)
        gradient = torch.autograd.grad(loss, adversarial, only_inputs=True)[0]
        adversarial = adversarial.detach() + step_size * gradient.sign()
        adversarial = torch.maximum(
            torch.minimum(adversarial, clean + epsilon),
            clean - epsilon,
        ).clamp(0.0, 1.0).detach()
    model.train(was_training)
    return adversarial[:, :13], adversarial[:, 13:]


def pgd_epsilon(epoch_index: int, cfg: FineTuneConfig) -> float:
    ramp_epochs = max(1, int(math.ceil(cfg.epochs * cfg.pgd_ramp_fraction)))
    return cfg.pgd_epsilon * min(1.0, (epoch_index + 1) / ramp_epochs)


def train_epoch(
    base,
    architecture: str,
    method: str,
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    criterion: nn.Module,
    cfg: FineTuneConfig,
    device: torch.device,
    epoch_index: int,
) -> Dict[str, float]:
    model.train()
    amp_enabled = bool(cfg.use_amp and device.type == "cuda")
    totals: Dict[str, float] = {}
    batches = 0
    tp = tn = fp = fn = 0
    start = time.time()

    for batch_index, batch in enumerate(
        tqdm(
            loader,
            desc=f"{architecture}:{method}:e{epoch_index + 1}",
            leave=False,
        )
    ):
        clean_t1 = batch["clean_t1"].to(device, non_blocking=True)
        clean_t2 = batch["clean_t2"].to(device, non_blocking=True)
        shifted_t1 = batch["shifted_t1"].to(device, non_blocking=True)
        shifted_t2 = batch["shifted_t2"].to(device, non_blocking=True)
        raw_t1 = batch["raw_t1"].to(device, non_blocking=True)
        raw_t2 = batch["raw_t2"].to(device, non_blocking=True)
        target = batch["target"].to(device, non_blocking=True)
        stats = batch["stats"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if method == "pgdat":
            epsilon = pgd_epsilon(epoch_index, cfg)
            with torch.enable_grad():
                adv_t1, adv_t2 = pgd_attack_raw(
                    model,
                    raw_t1,
                    raw_t2,
                    stats,
                    target,
                    criterion,
                    epsilon,
                    cfg.pgd_steps,
                    cfg.pgd_random_start,
                    stable_seed(
                        cfg.seed,
                        architecture,
                        method,
                        epoch_index,
                        batch_index,
                    ),
                )
            adv_t1, adv_t2 = normalise_raw_pair(adv_t1, adv_t2, stats)
            context = (
                torch.amp.autocast("cuda", enabled=amp_enabled)
                if device.type == "cuda"
                else nullcontext()
            )
            with context:
                clean_logits = model(clean_t1, clean_t2)
                adv_logits = model(adv_t1, adv_t2)
                clean_loss = criterion(clean_logits, target)
                adv_loss = criterion(adv_logits, target)
                loss = (
                    cfg.pgd_clean_weight * clean_loss
                    + (1.0 - cfg.pgd_clean_weight) * adv_loss
                )
            logs = {
                "clean_supervised": float(clean_loss.detach()),
                "adv_supervised": float(adv_loss.detach()),
                "pgd_epsilon": float(epsilon),
            }
        else:
            context = (
                torch.amp.autocast("cuda", enabled=amp_enabled)
                if device.type == "cuda"
                else nullcontext()
            )
            with context:
                clean_logits = model(clean_t1, clean_t2)
                clean_loss = criterion(clean_logits, target)
                if method == "cleanft":
                    loss = clean_loss
                    logs = {"clean_supervised": float(clean_loss.detach())}
                elif method == "physaug":
                    shifted_logits = model(shifted_t1, shifted_t2)
                    shifted_loss = criterion(shifted_logits, target)
                    loss = (
                        cfg.physaug_clean_weight * clean_loss
                        + (1.0 - cfg.physaug_clean_weight) * shifted_loss
                    )
                    logs = {
                        "clean_supervised": float(clean_loss.detach()),
                        "shifted_supervised": float(shifted_loss.detach()),
                    }
                elif method == "hcat":
                    shifted_logits = model(shifted_t1, shifted_t2)
                    consistency, hcat_logs = hcat_hinge(
                        shifted_logits,
                        clean_logits,
                        cfg.hcat_tau,
                    )
                    loss = clean_loss + cfg.hcat_lambda * consistency
                    logs = {
                        "clean_supervised": float(clean_loss.detach()),
                        **hcat_logs,
                    }
                else:
                    raise ValueError(f"Unknown method: {method}")

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            cfg.gradient_clip_norm,
        )
        scaler.step(optimizer)
        scaler.update()

        with torch.no_grad():
            prediction = clean_logits.argmax(dim=1)
            for y, pred in zip(target, prediction):
                bt, bn, bf, bm = base.confusion_counts(
                    y.detach().cpu().numpy(),
                    pred.detach().cpu().numpy(),
                )
                tp += bt
                tn += bn
                fp += bf
                fn += bm

        totals["loss"] = totals.get("loss", 0.0) + float(loss.detach())
        for key, value in logs.items():
            totals[key] = totals.get(key, 0.0) + float(value)
        batches += 1

    metrics = base.metrics_from_counts(tp, tn, fp, fn)
    return {
        "epoch": epoch_index + 1,
        "architecture": architecture,
        "method": method,
        "train_loss": totals["loss"] / max(batches, 1),
        "train_precision": metrics["precision"],
        "train_recall": metrics["recall"],
        "train_f1": metrics["f1"],
        "train_kappa": metrics["kappa"],
        "epoch_seconds": float(time.time() - start),
        **{
            key: value / max(batches, 1)
            for key, value in totals.items()
            if key != "loss"
        },
    }


# =============================================================================
# 4. Epoch-resumable branch training
# =============================================================================

def branch_paths(
    dirs: Mapping[str, Path],
    architecture: str,
    method: str,
) -> Dict[str, Path]:
    root = dirs["checkpoints"] / architecture / method
    root.mkdir(parents=True, exist_ok=True)
    return {
        "root": root,
        "latest": root / "latest.pt",
        "final": root / "final.pt",
        "history": dirs["results"] / f"{architecture}_{method}_history.csv",
        "resource": dirs["results"] / f"{architecture}_{method}_resource.json",
    }


def train_branch(
    base,
    architecture: str,
    method: str,
    source_checkpoint: Path,
    dataset: HistoricalFineTuneDataset,
    class_weights: torch.Tensor,
    cfg: FineTuneConfig,
    dirs: Mapping[str, Path],
    device: torch.device,
) -> Tuple[Path, Dict[str, object]]:
    paths = branch_paths(dirs, architecture, method)
    if paths["final"].exists() and paths["resource"].exists():
        print(f"[resume] complete: {architecture}/{method}")
        return paths["final"], json.loads(
            paths["resource"].read_text(encoding="utf-8")
        )

    model, _ = base.load_model_strict(
        architecture,
        source_checkpoint,
        device,
    )
    optimizer = Adam(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    scheduler = ExponentialLR(optimizer, gamma=cfg.scheduler_gamma)
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=bool(cfg.use_amp and device.type == "cuda"),
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    history: List[Dict[str, float]] = []
    start_epoch = 0
    cumulative_seconds = 0.0
    if paths["latest"].exists():
        payload = torch_load(paths["latest"], device)
        model.load_state_dict(payload["model_state"], strict=True)
        optimizer.load_state_dict(payload["optimizer_state"])
        scheduler.load_state_dict(payload["scheduler_state"])
        history = list(payload.get("history", []))
        start_epoch = int(payload["completed_epoch"])
        cumulative_seconds = float(payload.get("cumulative_seconds", 0.0))
        print(
            f"[resume] {architecture}/{method}: "
            f"epoch {start_epoch}/{cfg.epochs}"
        )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    invocation_start = time.time()

    for epoch_index in range(start_epoch, cfg.epochs):
        loader = make_loader(
            dataset,
            architecture,
            epoch_index,
            method in ("physaug", "hcat"),
            cfg,
        )
        row = train_epoch(
            base,
            architecture,
            method,
            model,
            loader,
            optimizer,
            scaler,
            criterion,
            cfg,
            device,
            epoch_index,
        )
        row["learning_rate"] = optimizer.param_groups[0]["lr"]
        history.append(row)
        scheduler.step()
        cumulative_seconds += row["epoch_seconds"]

        payload = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "completed_epoch": epoch_index + 1,
            "architecture": architecture,
            "method": method,
            "source_checkpoint": str(source_checkpoint),
            "history": history,
            "cumulative_seconds": cumulative_seconds,
            "fine_tune_config": asdict(cfg),
            "checkpoint_policy": "fixed final epoch",
        }
        torch.save(payload, paths["latest"])
        if cfg.save_epoch_checkpoints:
            torch.save(
                payload,
                paths["root"] / f"epoch_{epoch_index + 1:02d}.pt",
            )
        pd.DataFrame(history).to_csv(paths["history"], index=False)
        print(
            f"[{architecture}/{method}] "
            f"epoch={epoch_index + 1}/{cfg.epochs} "
            f"F1={row['train_f1']:.4f} "
            f"loss={row['train_loss']:.4f}"
        )

    final_payload = torch_load(paths["latest"], device)
    torch.save(final_payload, paths["final"])
    resource = {
        "architecture": architecture,
        "architecture_display": base.DISPLAY_NAME[architecture],
        "method": method,
        "method_display": METHOD_DISPLAY[method],
        "source_checkpoint": str(source_checkpoint),
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size(architecture),
        "fine_tune_seconds": float(cumulative_seconds),
        "wall_seconds_this_invocation": float(time.time() - invocation_start),
        "peak_gpu_memory_mb": (
            float(torch.cuda.max_memory_allocated() / 1024**2)
            if torch.cuda.is_available()
            else 0.0
        ),
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "fixed_final_epoch": True,
        "test_used_for_selection": False,
        "croprot_used_for_selection": False,
    }
    save_json(resource, paths["resource"])

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return paths["final"], resource


# =============================================================================
# 5. Condition-resumable evaluation
# =============================================================================

def load_finetuned_model(
    base,
    architecture: str,
    checkpoint: Path,
    device: torch.device,
) -> nn.Module:
    model = base.build_model(architecture).to(device)
    payload = torch_load(checkpoint, device)
    model.load_state_dict(payload["model_state"], strict=True)
    return model.eval()


def evaluate_condition(
    base,
    architecture: str,
    method: str,
    model: nn.Module,
    dataset_name: str,
    root: Path,
    scenes: Sequence[str],
    condition: str,
    regime: str,
    recipe,
    cfg: FineTuneConfig,
    dirs: Mapping[str, Path],
    device: torch.device,
) -> Tuple[pd.DataFrame, Dict[str, object]]:
    rows = []
    pooled_tp = pooled_tn = pooled_fp = pooled_fn = 0
    for scene in tqdm(
        scenes,
        desc=f"{architecture}:{method}|{dataset_name}|{condition}",
    ):
        t1_raw, t2_raw, mask = base.read_scene_raw(root / scene)
        t1, t2 = base.apply_recipe_to_pair(
            t1_raw,
            t2_raw,
            recipe,
            dataset_name,
            scene,
            condition,
            base.CFG,
        )
        _, prediction = base.predict_scene(
            model,
            t1,
            t2,
            base.CFG,
            device,
        )
        tp, tn, fp, fn = base.confusion_counts(mask, prediction)
        metrics = base.metrics_from_counts(tp, tn, fp, fn)
        rows.append(
            {
                "architecture": architecture,
                "architecture_display": base.DISPLAY_NAME[architecture],
                "method": method,
                "method_display": METHOD_DISPLAY[method],
                "dataset": dataset_name,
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
        if cfg.save_prediction_masks and condition in {
            "clean",
            "composite_radiometric",
            "composite_optical",
        }:
            base.save_mask(
                prediction,
                dirs["predictions"]
                / dataset_name
                / architecture
                / method
                / condition
                / f"{scene}.png",
            )

    scene_df = pd.DataFrame(rows)
    pooled = base.metrics_from_counts(
        pooled_tp,
        pooled_tn,
        pooled_fp,
        pooled_fn,
    )
    summary = {
        "architecture": architecture,
        "architecture_display": base.DISPLAY_NAME[architecture],
        "method": method,
        "method_display": METHOD_DISPLAY[method],
        "dataset": dataset_name,
        "condition": condition,
        "regime": regime,
        "n_scenes": len(scene_df),
        **{f"pooled_{key}": value for key, value in pooled.items()},
        **{
            f"macro_{metric}": float(scene_df[metric].mean())
            for metric in (
                "precision",
                "recall",
                "f1",
                "kappa",
                "iou",
                "balanced_accuracy",
            )
        },
        "pooled_tp": pooled_tp,
        "pooled_tn": pooled_tn,
        "pooled_fp": pooled_fp,
        "pooled_fn": pooled_fn,
    }
    return scene_df, summary


def evaluate_variant(
    base,
    architecture: str,
    method: str,
    checkpoint: Path,
    oscd_root: Path,
    oscd_scenes: Sequence[str],
    croprot_root: Path,
    croprot_scenes: Sequence[str],
    cfg: FineTuneConfig,
    dirs: Mapping[str, Path],
    device: torch.device,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    variant_dir = dirs["results"] / "evaluation" / architecture / method
    variant_dir.mkdir(parents=True, exist_ok=True)
    model = load_finetuned_model(base, architecture, checkpoint, device)
    scene_frames = []
    summary_rows = []

    for condition, regime, recipe in base.full_oscd_condition_matrix(base.CFG):
        scene_path = variant_dir / f"oscd_{condition}_scenes.csv"
        summary_path = variant_dir / f"oscd_{condition}_summary.json"
        if scene_path.exists() and summary_path.exists():
            scene_df = pd.read_csv(scene_path)
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        else:
            scene_df, summary = evaluate_condition(
                base,
                architecture,
                method,
                model,
                "oscd",
                oscd_root,
                oscd_scenes,
                condition,
                regime,
                recipe,
                cfg,
                dirs,
                device,
            )
            scene_df.to_csv(scene_path, index=False)
            save_json(summary, summary_path)
        scene_frames.append(scene_df)
        summary_rows.append(summary)

    crop_scene_path = variant_dir / "croprot_clean_scenes.csv"
    crop_summary_path = variant_dir / "croprot_clean_summary.json"
    if crop_scene_path.exists() and crop_summary_path.exists():
        crop_scene = pd.read_csv(crop_scene_path)
        crop_summary = json.loads(crop_summary_path.read_text(encoding="utf-8"))
    else:
        crop_scene, crop_summary = evaluate_condition(
            base,
            architecture,
            method,
            model,
            "croprot",
            croprot_root,
            croprot_scenes,
            "clean",
            "semantic_ood",
            (),
            cfg,
            dirs,
            device,
        )
        crop_scene.to_csv(crop_scene_path, index=False)
        save_json(crop_summary, crop_summary_path)
    scene_frames.append(crop_scene)
    summary_rows.append(crop_summary)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pd.concat(scene_frames, ignore_index=True), pd.DataFrame(summary_rows)


def convert_vanilla_rows(audit_run: Path) -> pd.DataFrame:
    source = pd.read_csv(audit_run / "results" / "all_per_scene_metrics.csv")
    result = source.rename(
        columns={
            "model": "architecture",
            "display_name": "architecture_display",
        }
    ).copy()
    result.insert(2, "method", "vanilla")
    result.insert(3, "method_display", METHOD_DISPLAY["vanilla"])
    return result[
        [
            "architecture",
            "architecture_display",
            "method",
            "method_display",
            "dataset",
            "scene",
            "condition",
            "regime",
            "tp",
            "tn",
            "fp",
            "fn",
            "true_change_fraction",
            "pred_change_fraction",
            "precision",
            "recall",
            "f1",
            "kappa",
            "iou",
            "accuracy",
            "balanced_accuracy",
            "specificity",
        ]
    ]


# =============================================================================
# 6. Aggregation and paper-ready outputs
# =============================================================================

def aggregate_regimes(base, scene_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grouping = (
        "architecture",
        "architecture_display",
        "method",
        "method_display",
        "dataset",
        "regime",
    )
    for keys, group in scene_df.groupby(list(grouping), sort=False):
        tp = int(group["tp"].sum())
        tn = int(group["tn"].sum())
        fp = int(group["fp"].sum())
        fn = int(group["fn"].sum())
        pooled = base.metrics_from_counts(tp, tn, fp, fn)
        row = dict(zip(grouping, keys))
        row["n_scene_conditions"] = len(group)
        row.update({f"pooled_{key}": value for key, value in pooled.items()})
        for metric in (
            "precision",
            "recall",
            "f1",
            "kappa",
            "iou",
            "balanced_accuracy",
        ):
            row[f"macro_{metric}"] = float(group[metric].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def build_tables(
    base,
    regime_df: pd.DataFrame,
    dirs: Mapping[str, Path],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    method_order = ("vanilla", "cleanft", "physaug", "hcat", "pgdat")
    main_rows = []
    severity_rows = []
    for architecture in CFG.architectures:
        for method in method_order:
            clean = regime_df[
                (regime_df["architecture"] == architecture)
                & (regime_df["method"] == method)
                & (regime_df["dataset"] == "oscd")
                & (regime_df["regime"] == "clean")
            ].iloc[0]
            activated = regime_df[
                (regime_df["architecture"] == architecture)
                & (regime_df["method"] == method)
                & (regime_df["dataset"] == "oscd")
                & (regime_df["regime"] == "activated")
            ].iloc[0]
            crop = regime_df[
                (regime_df["architecture"] == architecture)
                & (regime_df["method"] == method)
                & (regime_df["dataset"] == "croprot")
                & (regime_df["regime"] == "semantic_ood")
            ].iloc[0]
            model = base.build_model(architecture)
            parameters = int(sum(p.numel() for p in model.parameters()))
            del model
            main_rows.append(
                {
                    "architecture": architecture,
                    "architecture_display": base.DISPLAY_NAME[architecture],
                    "method": method,
                    "method_display": METHOD_DISPLAY[method],
                    "clean_P": clean["pooled_precision"],
                    "clean_R": clean["pooled_recall"],
                    "clean_F1": clean["pooled_f1"],
                    "clean_K": clean["pooled_kappa"],
                    "activated_P": activated["pooled_precision"],
                    "activated_R": activated["pooled_recall"],
                    "activated_F1": activated["pooled_f1"],
                    "activated_K": activated["pooled_kappa"],
                    "crop_P": crop["pooled_precision"],
                    "crop_R": crop["pooled_recall"],
                    "crop_F1": crop["pooled_f1"],
                    "crop_K": crop["pooled_kappa"],
                    "parameters": parameters,
                }
            )
            subset = regime_df[
                (regime_df["architecture"] == architecture)
                & (regime_df["method"] == method)
                & (regime_df["dataset"] == "oscd")
            ].set_index("regime")
            severity_rows.append(
                {
                    "architecture": architecture,
                    "architecture_display": base.DISPLAY_NAME[architecture],
                    "method": method,
                    "method_display": METHOD_DISPLAY[method],
                    "clean": subset.loc["clean", "pooled_f1"],
                    "ordinary": subset.loc["ordinary", "pooled_f1"],
                    "activated": subset.loc["activated", "pooled_f1"],
                    "extrapolated": subset.loc[
                        "extrapolated", "pooled_f1"
                    ],
                    "composite": subset.loc["composite", "pooled_f1"],
                }
            )

    main = pd.DataFrame(main_rows)
    severity = pd.DataFrame(severity_rows)
    main.to_csv(
        dirs["results"] / "matched_main_table_values_pooled.csv",
        index=False,
    )
    severity.to_csv(
        dirs["results"] / "matched_severity_progression_pooled.csv",
        index=False,
    )

    lines = []
    for _, row in main.iterrows():
        lines.append(
            f"{row['architecture_display']}--{row['method_display']} "
            f"& {row['clean_P']:.3f} & {row['clean_R']:.3f} "
            f"& {row['clean_F1']:.3f} & {row['clean_K']:.3f} "
            f"& {row['activated_P']:.3f} & {row['activated_R']:.3f} "
            f"& {row['activated_F1']:.3f} & {row['activated_K']:.3f} "
            f"& {row['crop_P']:.3f} & {row['crop_R']:.3f} "
            f"& {row['crop_F1']:.3f} & {row['crop_K']:.3f} \\\\"
        )
    (dirs["results"] / "matched_main_table_latex_rows.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    return main, severity


def paired_bootstrap(
    scene_df: pd.DataFrame,
    cfg: FineTuneConfig,
    dirs: Mapping[str, Path],
) -> pd.DataFrame:
    comparisons = (
        ("hcat", "cleanft"),
        ("hcat", "physaug"),
        ("hcat", "pgdat"),
        ("physaug", "cleanft"),
    )
    regimes = (
        "clean",
        "ordinary",
        "activated",
        "extrapolated",
        "composite",
        "semantic_ood",
    )
    rows = []
    rng = np.random.default_rng(cfg.seed)
    for architecture in cfg.architectures:
        for method_a, method_b in comparisons:
            for regime in regimes:
                dataset = "croprot" if regime == "semantic_ood" else "oscd"
                a = (
                    scene_df[
                        (scene_df["architecture"] == architecture)
                        & (scene_df["method"] == method_a)
                        & (scene_df["dataset"] == dataset)
                        & (scene_df["regime"] == regime)
                    ]
                    .groupby("scene", as_index=False)["f1"]
                    .mean()
                    .rename(columns={"f1": "a"})
                )
                b = (
                    scene_df[
                        (scene_df["architecture"] == architecture)
                        & (scene_df["method"] == method_b)
                        & (scene_df["dataset"] == dataset)
                        & (scene_df["regime"] == regime)
                    ]
                    .groupby("scene", as_index=False)["f1"]
                    .mean()
                    .rename(columns={"f1": "b"})
                )
                merged = a.merge(b, on="scene", validate="one_to_one")
                if merged.empty:
                    continue
                differences = (merged["a"] - merged["b"]).to_numpy(float)
                n = len(differences)
                draws = np.empty(cfg.bootstrap_repeats, dtype=float)
                for repeat in range(cfg.bootstrap_repeats):
                    indices = rng.integers(0, n, size=n)
                    draws[repeat] = differences[indices].mean()
                rows.append(
                    {
                        "architecture": architecture,
                        "method_a": method_a,
                        "method_b": method_b,
                        "dataset": dataset,
                        "regime": regime,
                        "n_scenes": n,
                        "mean_f1_difference": float(differences.mean()),
                        "ci_low": float(np.quantile(draws, 0.025)),
                        "ci_high": float(np.quantile(draws, 0.975)),
                        "interpretation": (
                            "paired scene bootstrap; OSCD n=10 and "
                            "CropRot n=6 require cautious interpretation"
                        ),
                    }
                )
    result = pd.DataFrame(rows)
    result.to_csv(
        dirs["results"] / "matched_paired_scene_bootstrap.csv",
        index=False,
    )
    return result


def save_severity_figures(
    base,
    severity: pd.DataFrame,
    dirs: Mapping[str, Path],
) -> None:
    regimes = ("clean", "ordinary", "activated", "extrapolated", "composite")
    for architecture in CFG.architectures:
        subset = severity[severity["architecture"] == architecture]
        fig, ax = plt.subplots(figsize=(8.0, 4.8))
        x = np.arange(len(regimes))
        for _, row in subset.iterrows():
            ax.plot(
                x,
                [row[regime] for regime in regimes],
                marker="o",
                label=row["method_display"],
            )
        ax.set_xticks(x)
        ax.set_xticklabels(
            ["Clean", "Ordinary", "Activated", "Extrapolated", "Composite"]
        )
        ax.set_ylabel("Legacy pooled change F1")
        ax.set_title(f"{base.DISPLAY_NAME[architecture]} matched fine-tuning")
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=3)
        fig.tight_layout()
        fig.savefig(
            dirs["figures"] / f"{architecture}_matched_severity.png",
            dpi=180,
        )
        plt.close(fig)


# =============================================================================
# 7. Main
# =============================================================================

def run_matched_finetune(cfg: FineTuneConfig = CFG) -> Path:
    mount_drive()
    set_seed(cfg.seed, cfg.deterministic_torch)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    audit_run = resolve_completed_baseline_audit(cfg)
    baseline_source = resolve_baseline_source(audit_run, cfg)
    base = import_module_from_path(
        baseline_source,
        "oscd_baseline_v31_for_matched_finetune",
    )
    gate = verify_baseline_gate(audit_run)
    checkpoints = audited_checkpoint_map(audit_run)
    dirs = create_dirs(cfg)

    oscd_root = base.resolve_oscd_root(base.CFG)
    croprot_root = base.resolve_croprot_root(base.CFG)
    train_scenes = base.parse_scene_list(oscd_root / "train.txt")
    oscd_test_scenes = base.resolve_scene_names(oscd_root, "oscd")
    croprot_scenes = base.resolve_scene_names(croprot_root, "croprot")

    print("=" * 104)
    print("ESTABLISHED MODEL MATCHED FINE-TUNING SUITE V3.2")
    print("Device:", device)
    print("Baseline audit:", audit_run)
    print("Imported baseline source:", baseline_source)
    print("OSCD root:", oscd_root)
    print("Training scenes:", train_scenes)
    print("Output:", dirs["root"])
    print("=" * 104)

    cache = HistoricalTrainingCache(base, oscd_root, train_scenes, cfg)
    records = cache.patch_records()
    pd.DataFrame([dataclasses.asdict(record) for record in records]).to_csv(
        dirs["records"] / "historical_train_patch_records.csv",
        index=False,
    )
    class_weights = cache.class_weights()
    save_json(
        {
            "patch_count": len(records),
            "patch_size": cfg.patch_size,
            "stride": cfg.train_stride,
            "train_scenes": train_scenes,
            "class_weights": class_weights.tolist(),
            "fp_modifier": cfg.fp_modifier,
        },
        dirs["records"] / "historical_training_protocol.json",
    )
    dataset = HistoricalFineTuneDataset(cache, records, cfg)

    final_checkpoints: Dict[Tuple[str, str], Path] = {}
    resources = []
    for architecture in cfg.architectures:
        for method in cfg.methods:
            print("\n" + "=" * 88)
            print(
                "Fine-tuning:",
                base.DISPLAY_NAME[architecture],
                "/",
                METHOD_DISPLAY[method],
            )
            checkpoint, resource = train_branch(
                base,
                architecture,
                method,
                checkpoints[architecture],
                dataset,
                class_weights,
                cfg,
                dirs,
                device,
            )
            final_checkpoints[(architecture, method)] = checkpoint
            resources.append(resource)
    pd.DataFrame(resources).to_csv(
        dirs["results"] / "matched_training_resource_summary.csv",
        index=False,
    )

    scene_frames = [convert_vanilla_rows(audit_run)]
    condition_frames = []
    for architecture in cfg.architectures:
        for method in cfg.methods:
            scene_df, condition_df = evaluate_variant(
                base,
                architecture,
                method,
                final_checkpoints[(architecture, method)],
                oscd_root,
                oscd_test_scenes,
                croprot_root,
                croprot_scenes,
                cfg,
                dirs,
                device,
            )
            scene_frames.append(scene_df)
            condition_frames.append(condition_df)

    all_scene_df = pd.concat(scene_frames, ignore_index=True)
    all_scene_df.to_csv(
        dirs["results"] / "matched_all_per_scene_metrics.csv",
        index=False,
    )
    pd.concat(condition_frames, ignore_index=True).to_csv(
        dirs["results"] / "matched_finetuned_condition_summary.csv",
        index=False,
    )

    regime_df = aggregate_regimes(base, all_scene_df)
    regime_df.to_csv(
        dirs["results"] / "matched_regime_summary_pooled_and_macro.csv",
        index=False,
    )
    main_table, severity = build_tables(base, regime_df, dirs)
    intervals = paired_bootstrap(all_scene_df, cfg, dirs)
    save_severity_figures(base, severity, dirs)

    save_json(
        {
            "revision": "v3.2_established_matched_finetune",
            "baseline_audit": str(audit_run),
            "baseline_source": str(baseline_source),
            "baseline_gate": gate.to_dict(orient="records"),
            "audited_checkpoints": {
                key: str(value) for key, value in checkpoints.items()
            },
            "fine_tune_config": asdict(cfg),
            "training_patch_count": len(records),
            "train_scenes": train_scenes,
            "oscd_test_scenes": oscd_test_scenes,
            "croprot_scenes": croprot_scenes,
            "checkpoint_policy": "fixed final epoch",
            "test_used_for_training_or_selection": False,
            "croprot_used_for_training_or_selection": False,
            "matched_controls": [
                "same audited initialization within architecture",
                "same patch records",
                "same epoch-wise patch shuffle",
                "same deterministic flip and rotation",
                "same optimiser, scheduler, epochs, and learning rate",
                "PhysAug and HCAT share identical full-scene shifts",
            ],
            "pgd_threat": (
                "3-step L-infinity PGD in raw reflectance-like [0,1] space "
                "with fixed clean whole-date preprocessing statistics"
            ),
            "interpretation_boundary": (
                "OSCD paired analysis has ten scenes; CropRot remains a "
                "preliminary six-pair external probe."
            ),
        },
        dirs["root"] / "matched_finetune_protocol.json",
    )
    save_json(
        {
            "output_folder": str(dirs["root"]),
            "main_table": str(
                dirs["results"] / "matched_main_table_values_pooled.csv"
            ),
            "latex_rows": str(
                dirs["results"] / "matched_main_table_latex_rows.txt"
            ),
            "severity": str(
                dirs["results"] / "matched_severity_progression_pooled.csv"
            ),
            "all_per_scene": str(
                dirs["results"] / "matched_all_per_scene_metrics.csv"
            ),
            "regime_summary": str(
                dirs["results"] / "matched_regime_summary_pooled_and_macro.csv"
            ),
            "paired_bootstrap": str(
                dirs["results"] / "matched_paired_scene_bootstrap.csv"
            ),
            "resources": str(
                dirs["results"] / "matched_training_resource_summary.csv"
            ),
        },
        dirs["root"] / "completed_matched_finetune_summary.json",
    )

    print("\n" + "=" * 104)
    print("MATCHED FINE-TUNING SUITE COMPLETE")
    print("Output:", dirs["root"])
    print("\nMain table:")
    print(
        main_table.to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )
    print("\nHCAT minus PhysAug intervals:")
    print(
        intervals[
            (intervals["method_a"] == "hcat")
            & (intervals["method_b"] == "physaug")
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )
    print("=" * 104)
    return dirs["root"]


# =============================================================================
# 8. Lightweight smoke test
# =============================================================================

def _smoke_test(
    baseline_source: str,
) -> None:
    base = import_module_from_path(
        Path(baseline_source),
        "oscd_baseline_v31_matched_smoke",
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = base.build_model("encdec").to(device)
    clean_t1 = torch.randn(1, 13, 128, 128, device=device)
    clean_t2 = torch.randn(1, 13, 128, 128, device=device)
    shifted_t1 = clean_t1 + 0.01 * torch.randn_like(clean_t1)
    shifted_t2 = clean_t2 + 0.01 * torch.randn_like(clean_t2)
    target = torch.randint(0, 2, (1, 128, 128), device=device)

    clean_logits = model(clean_t1, clean_t2)
    shifted_logits = model(shifted_t1, shifted_t2)
    hcat, logs = hcat_hinge(shifted_logits, clean_logits, 0.1)
    assert torch.isfinite(hcat)
    assert "clean_shift_flip_rate" in logs

    raw_t1 = torch.rand(1, 13, 128, 128, device=device)
    raw_t2 = torch.rand(1, 13, 128, 128, device=device)
    stats = torch.tensor([[0.5, 0.2, 0.45, 0.25]], device=device)
    criterion = nn.CrossEntropyLoss()
    adv_t1, adv_t2 = pgd_attack_raw(
        model,
        raw_t1,
        raw_t2,
        stats,
        target,
        criterion,
        epsilon=0.02,
        steps=1,
        random_start=True,
        seed=5,
    )
    maximum = max(
        float((adv_t1 - raw_t1).abs().max()),
        float((adv_t2 - raw_t2).abs().max()),
    )
    assert maximum <= 0.020001
    assert clean_logits.shape == (1, 2, 128, 128)
    print(
        "[smoke] OK | "
        f"hcat={float(hcat.detach()):.6f} | "
        f"pgd_max={maximum:.6f} | "
        f"params={sum(p.numel() for p in model.parameters()):,}"
    )


if __name__ == "__main__":
    run_matched_finetune()
