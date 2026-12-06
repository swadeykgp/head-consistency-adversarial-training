# -*- coding: utf-8 -*-
"""
SYSU-CD large-scale HCAT replication v3.0
=========================================

Dense segmentation experiment on the standard SYSU-CD 12k/4k/4k split.
Methods: Standard, PhysAug, HCAT, Hybrid, and matched 3-step PGD-AT.

Scientific role:
  * addresses evaluation scale and cross-dataset replication;
  * uses RGB aerial imagery, so it does not validate multispectral or
    Sentinel-2-specific sensor realism;
  * transfers the OSCD-selected shift severities unchanged, avoiding any
    SYSU test-set or corruption-strength tuning.

The run is resumable from a fixed Google Drive output folder.
"""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import math
import random
import re
import shutil
import time
import zipfile
from contextlib import nullcontext
from dataclasses import asdict, dataclass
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
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm


# =============================================================================
# 0. Configuration
# =============================================================================

@dataclass
class Config:
    sysu_zip_path: str = "/content/drive/MyDrive/datasets/SYSU-CD/SYSU-CD.zip"
    local_zip_path: str = "/content/SYSU-CD.zip"
    local_extract_root: str = "/content/SYSU-CD"
    output_root: str = (
        "/content/drive/MyDrive/CD_Verify/"
        "SPAICE_SYSU_SCALE_VALIDATION_V3_0/"
        "sysu_hcat_scale_v3_0_seed2489"
    )

    seed: int = 2489
    expected_train: int = 12000
    expected_val: int = 4000
    expected_test: int = 4000
    allow_flat_fallback_split: bool = False

    train_batch_size: int = 16
    eval_batch_size: int = 32
    num_workers: int = 2
    use_amp: bool = True

    warmup_epochs: int = 10
    branch_epochs: int = 18
    warmup_lr: float = 3e-4
    branch_lr: float = 7.5e-5
    weight_decay: float = 5e-4
    grad_clip: float = 5.0
    dice_weight: float = 0.20
    max_change_weight: float = 20.0

    model_base: int = 8
    hcat_lambda: float = 0.35
    hybrid_lambda: float = 0.35
    hcat_tau: float = 0.10
    physaug_clean_weight: float = 0.50
    perturbation_ramp_fraction: float = 0.25

    pgd_epsilon: float = 0.02
    pgd_steps: int = 3
    pgd_clean_weight: float = 0.50
    pgd_ramp_fraction: float = 0.25

    # Frozen values selected on OSCD development scenes.
    challenge_scale_drift: float = 1.50
    challenge_scale_illumination: float = 2.50
    challenge_scale_calibration: float = 2.50
    challenge_scale_blur: float = 2.50
    extrapolation_multiplier: float = 1.25

    selection_images: int = 1024
    selection_start_epoch: int = 6
    selection_every: int = 2
    selection_clean_weight: float = 0.25
    selection_activated_weight: float = 0.50
    selection_composite_weight: float = 0.25

    bootstrap_repeats: int = 3000
    qualitative_examples: int = 8
    reset_run: bool = False

    methods: Tuple[str, ...] = (
        "standard", "physaug", "hcat", "hybrid", "pgdat"
    )
    corruptions: Tuple[str, ...] = (
        "drift", "illumination", "calibration", "blur"
    )

    def scale(self, corruption: str) -> float:
        return float(getattr(self, f"challenge_scale_{corruption}"))


CFG = Config()

DISPLAY = {
    "standard": "Standard",
    "physaug": "PhysAug",
    "hcat": "HCAT",
    "hybrid": "Hybrid",
    "pgdat": "PGD-AT",
}

EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

SEVERITY = {
    "mild": {
        "drift": 0.010, "illumination": 0.05,
        "gain": 0.020, "offset": 0.005, "blur_sigma": 0.50,
    },
    "moderate": {
        "drift": 0.025, "illumination": 0.10,
        "gain": 0.040, "offset": 0.010, "blur_sigma": 0.80,
    },
    "stress": {
        "drift": 0.050, "illumination": 0.18,
        "gain": 0.080, "offset": 0.020, "blur_sigma": 1.20,
    },
}

Recipe = Tuple[Tuple[str, str, float], ...]


# =============================================================================
# 1. Utilities
# =============================================================================

def mount_drive() -> None:
    try:
        from google.colab import drive  # type: ignore
        drive.mount("/content/drive")
    except Exception as exc:
        print("[Drive] mount skipped:", exc)


def hseed(*parts: object) -> int:
    text = "|".join(map(str, parts))
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass


def seed_worker(worker_id: int) -> None:
    value = torch.initial_seed() % (2**32)
    random.seed(value)
    np.random.seed(value)


def save_json(obj, path: Path) -> None:
    def default(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        raise TypeError(type(value))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=default), encoding="utf-8")


def torch_load(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def create_dirs(cfg: Config) -> Dict[str, Path]:
    root = Path(cfg.output_root)
    if cfg.reset_run and root.exists():
        shutil.rmtree(root)
    dirs = {
        "root": root,
        "checkpoints": root / "checkpoints",
        "results": root / "results",
        "figures": root / "figures",
        "examples": root / "qualitative_examples",
        "records": root / "records",
        "source": root / "source",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    try:
        if "__file__" in globals() and Path(__file__).exists():
            shutil.copy2(Path(__file__), dirs["source"] / Path(__file__).name)
    except Exception:
        pass
    return dirs


# =============================================================================
# 2. Dataset discovery
# =============================================================================

@dataclass(frozen=True)
class Record:
    sample_id: str
    t1: str
    t2: str
    mask: str
    split: str


def prepare_zip(cfg: Config) -> Path:
    source = Path(cfg.sysu_zip_path)
    local = Path(cfg.local_zip_path)
    root = Path(cfg.local_extract_root)
    if not source.exists():
        raise FileNotFoundError(source)
    if not local.exists() or local.stat().st_size != source.stat().st_size:
        if local.exists():
            local.unlink()
        print("[SYSU] copying ZIP to /content")
        shutil.copy2(source, local)
    with zipfile.ZipFile(local) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"Bad ZIP member: {bad}")
    marker = root / ".sysu_v3_extract_complete"
    if not marker.exists():
        if root.exists():
            shutil.rmtree(root)
        root.mkdir(parents=True)
        print("[SYSU] extracting ZIP")
        with zipfile.ZipFile(local) as archive:
            archive.extractall(root)
        marker.write_text("complete\n")
    return root


def files(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted(
        [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTS],
        key=lambda p: p.name,
    )


def norm_stem(path: Path) -> str:
    stem = path.stem.lower()
    for pattern in (
        r"([_\-\s](t1|t2|time1|time2|a|b|label|mask|gt|cm))$",
        r"([_\-\s](before|after|im1|im2|image1|image2))$",
    ):
        stem = re.sub(pattern, "", stem)
    return stem


def match_dirs(t1_dir: Path, t2_dir: Path, mask_dir: Path, split: str) -> List[Record]:
    lists = [files(t1_dir), files(t2_dir), files(mask_dir)]
    maps = [{norm_stem(p): p for p in items} for items in lists]
    common = sorted(set(maps[0]) & set(maps[1]) & set(maps[2]))
    if common:
        records = [
            Record(key, str(maps[0][key]), str(maps[1][key]), str(maps[2][key]), split)
            for key in common
        ]
    else:
        counts = [len(x) for x in lists]
        if len(set(counts)) != 1 or counts[0] == 0:
            raise RuntimeError(f"Unsafe SYSU alignment: {counts}")
        print(f"[warning] sorted alignment used for {split}")
        records = [
            Record(f"{split}_{i:06d}", str(lists[0][i]), str(lists[1][i]),
                   str(lists[2][i]), split)
            for i in range(counts[0])
        ]
    if len(records) != min(map(len, lists)):
        raise RuntimeError(f"Unmatched files in {split}")
    return records


def dirs_under(root: Path) -> List[Path]:
    return [root] + [p for p in root.rglob("*") if p.is_dir()]


def role_dir(root: Path, aliases: Sequence[str]) -> Optional[Path]:
    candidates = []
    for path in dirs_under(root):
        n = len(files(path))
        if n == 0:
            continue
        name = path.name.lower()
        score = 3 if name in aliases else (1 if any(a in name for a in aliases) else 0)
        if score:
            depth = len(path.relative_to(root).parts)
            candidates.append((score, n, -depth, str(path), path))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][-1]


SPLIT_ALIASES = {
    "train": ("train", "training"),
    "val": ("val", "valid", "validation"),
    "test": ("test", "testing"),
}
T1_ALIASES = ("time1", "t1", "a", "before", "im1", "image1")
T2_ALIASES = ("time2", "t2", "b", "after", "im2", "image2")
M_ALIASES = ("label", "labels", "mask", "masks", "gt", "change", "cm")


def split_triplet(root: Path, split: str) -> Optional[Tuple[Path, Path, Path]]:
    aliases = SPLIT_ALIASES[split]
    candidates = []
    for path in dirs_under(root):
        name = path.name.lower()
        score = 3 if name in aliases else (1 if any(a in name for a in aliases) else 0)
        if not score:
            continue
        t1, t2, mask = role_dir(path, T1_ALIASES), role_dir(path, T2_ALIASES), role_dir(path, M_ALIASES)
        if t1 and t2 and mask:
            candidates.append((score, min(len(files(t1)), len(files(t2)), len(files(mask))),
                               -len(path.relative_to(root).parts), str(path), (t1, t2, mask)))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][-1]


def resolve_splits(root: Path, cfg: Config) -> Tuple[Dict[str, List[Record]], Dict[str, object]]:
    triplets = {split: split_triplet(root, split) for split in SPLIT_ALIASES}
    if all(triplets.values()):
        manifests = {
            split: match_dirs(*triplets[split], split)  # type: ignore[arg-type]
            for split in ("train", "val", "test")
        }
        protocol = {
            "mode": "archive-provided train/val/test directories",
            "directories": {
                split: [str(p) for p in triplets[split]]  # type: ignore[union-attr]
                for split in triplets
            },
        }
    else:
        if not cfg.allow_flat_fallback_split:
            raise RuntimeError(
                "Could not discover train/val/test directories. "
                "Do not silently create a new split. Inspect the ZIP layout, "
                "or explicitly set allow_flat_fallback_split=True."
            )
        t1, t2, mask = role_dir(root, T1_ALIASES), role_dir(root, T2_ALIASES), role_dir(root, M_ALIASES)
        if not (t1 and t2 and mask):
            raise RuntimeError("Could not discover flat T1/T2/mask folders.")
        all_records = match_dirs(t1, t2, mask, "all")
        expected = cfg.expected_train + cfg.expected_val + cfg.expected_test
        if len(all_records) != expected:
            raise RuntimeError(f"Expected {expected} flat records, found {len(all_records)}")
        order = np.random.default_rng(cfg.seed).permutation(expected)
        bounds = (cfg.expected_train, cfg.expected_train + cfg.expected_val)
        manifests = {}
        for split, idxs in {
            "train": order[:bounds[0]],
            "val": order[bounds[0]:bounds[1]],
            "test": order[bounds[1]:],
        }.items():
            manifests[split] = [
                dataclasses.replace(all_records[int(i)], split=split) for i in idxs
            ]
        protocol = {
            "mode": "deterministic 60/20/20 fallback",
            "warning": "Standard sizes, but not necessarily the provider's exact assignment.",
            "seed": cfg.seed,
        }

    counts = {split: len(records) for split, records in manifests.items()}
    required = {"train": cfg.expected_train, "val": cfg.expected_val, "test": cfg.expected_test}
    if counts != required:
        raise RuntimeError(f"Expected standard SYSU counts {required}; found {counts}")
    sets = {
        split: {(r.t1, r.t2, r.mask) for r in records}
        for split, records in manifests.items()
    }
    overlap = {
        "train_val": len(sets["train"] & sets["val"]),
        "train_test": len(sets["train"] & sets["test"]),
        "val_test": len(sets["val"] & sets["test"]),
    }
    if any(overlap.values()):
        raise RuntimeError(f"Split leakage: {overlap}")
    protocol.update({"counts": counts, "path_overlap": overlap})
    return manifests, protocol


# =============================================================================
# 3. Dataset and loaders
# =============================================================================

def load_rgb(path: str) -> torch.Tensor:
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1)).contiguous()


def load_mask(path: str) -> torch.Tensor:
    arr = np.asarray(Image.open(path))
    if arr.ndim == 3:
        arr = arr[..., 0]
    return torch.from_numpy((arr > 0).astype(np.int64)).contiguous()


class SYSUDense(Dataset):
    def __init__(self, records: Sequence[Record], augment: bool, seed: int):
        self.records = list(records)
        self.augment = augment
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        r = self.records[index]
        t1, t2, y = load_rgb(r.t1), load_rgb(r.t2), load_mask(r.mask)
        if t1.shape[-2:] != t2.shape[-2:] or t1.shape[-2:] != y.shape[-2:]:
            raise RuntimeError(f"Shape mismatch: {r.sample_id}")
        if self.augment:
            rng = np.random.default_rng(hseed(self.seed, "aug", self.epoch, index))
            if rng.integers(0, 2):
                t1, t2, y = torch.flip(t1, (-1,)), torch.flip(t2, (-1,)), torch.flip(y, (-1,))
            if rng.integers(0, 2):
                t1, t2, y = torch.flip(t1, (-2,)), torch.flip(t2, (-2,)), torch.flip(y, (-2,))
            k = int(rng.integers(0, 4))
            if k:
                t1, t2, y = torch.rot90(t1, k, (-2, -1)), torch.rot90(t2, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
        return torch.cat([t1, t2], 0).float(), y.long(), r.sample_id


def make_loader(dataset: SYSUDense, batch_size: int, shuffle: bool, cfg: Config, epoch: int = 0) -> DataLoader:
    dataset.set_epoch(epoch)
    generator = torch.Generator().manual_seed(hseed(cfg.seed, "loader", epoch, shuffle))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=cfg.num_workers > 0,
        worker_init_fn=seed_worker,
        generator=generator,
        drop_last=False,
    )


def class_weights(records: Sequence[Record], cfg: Config, dirs: Mapping[str, Path]) -> torch.Tensor:
    path = dirs["results"] / "class_weight_audit.json"
    if path.exists():
        return torch.tensor(json.loads(path.read_text())["weights"], dtype=torch.float32)
    changed = total = 0
    for record in tqdm(records, desc="Scanning train masks"):
        mask = load_mask(record.mask)
        changed += int(mask.sum())
        total += mask.numel()
    unchanged = total - changed
    weight = min(unchanged / max(changed, 1), cfg.max_change_weight)
    result = torch.tensor([1.0, weight], dtype=torch.float32)
    save_json({
        "changed": changed,
        "unchanged": unchanged,
        "changed_fraction": changed / max(total, 1),
        "weights": result.tolist(),
    }, path)
    return result


# =============================================================================
# 4. Model
# =============================================================================

class DoubleConv(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True),
        )
    def forward(self, x): return self.net(x)


class Down(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=2, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True),
            nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(True),
        )
    def forward(self, x): return self.net(x)


class Up(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.up = nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(cin, cout, 3, padding=1))
        self.conv = DoubleConv(cin, cout)
    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
        return self.conv(torch.cat([skip, x], 1))


class RGBEncDec(nn.Module):
    def __init__(self, base: int = 8):
        super().__init__()
        self.inc = DoubleConv(6, base)
        self.d1, self.d2 = Down(base, base*2), Down(base*2, base*4)
        self.d3, self.d4 = Down(base*4, base*8), Down(base*8, base*16)
        self.u1, self.u2 = Up(base*16, base*8), Up(base*8, base*4)
        self.u3, self.u4 = Up(base*4, base*2), Up(base*2, base)
        self.out = nn.Conv2d(base, 2, 1)
    def forward(self, x):
        e1 = self.inc(x); e2 = self.d1(e1); e3 = self.d2(e2); e4 = self.d3(e3); e5 = self.d4(e4)
        return self.out(self.u4(self.u3(self.u2(self.u1(e5, e4), e3), e2), e1))


def build_model(cfg: Config) -> nn.Module:
    return RGBEncDec(cfg.model_base)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def conv_macs(model: nn.Module, device: torch.device) -> int:
    total = 0
    handles = []
    def hook(module, inputs, output):
        nonlocal total
        b, cout, h, w = output.shape
        kh, kw = module.kernel_size
        total += b * cout * h * w * (module.in_channels // module.groups) * kh * kw
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(hook))
    with torch.no_grad():
        model(torch.zeros(1, 6, 256, 256, device=device))
    for handle in handles:
        handle.remove()
    return int(total)


# =============================================================================
# 5. Controlled shifts
# =============================================================================

def blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return x
    radius = max(1, math.ceil(3*sigma))
    coords = torch.arange(-radius, radius+1, device=x.device, dtype=x.dtype)
    k1 = torch.exp(-(coords**2)/(2*sigma**2)); k1 /= k1.sum()
    kernel = torch.outer(k1, k1)[None, None].repeat(x.shape[1], 1, 1, 1)
    return F.conv2d(x, kernel, padding=radius, groups=x.shape[1])


def perturb(x: torch.Tensor, corruption: str, severity: str, generator: torch.Generator) -> torch.Tensor:
    pars = SEVERITY[severity]
    dtype = x.dtype
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        z = x.detach().float().reshape(x.shape[0], 2, 3, x.shape[-2], x.shape[-1]).clone()
        b, _, _, h, w = z.shape
        for t in (0, 1):
            q = z[:, t]
            if corruption == "drift":
                low = torch.rand((b,1,4,4), device=x.device, generator=generator)*2-1
                field = F.interpolate(low, (h,w), mode="bicubic", align_corners=False)
                field /= field.abs().amax((-2,-1), keepdim=True).clamp_min(1e-6)
                scale = 0.7 + 0.3*torch.rand((b,3,1,1), device=x.device, generator=generator)
                q = q + pars["drift"]*scale*field
            elif corruption == "illumination":
                low = torch.rand((b,1,4,4), device=x.device, generator=generator)
                field = F.interpolate(low, (h,w), mode="bicubic", align_corners=False)
                field -= field.amin((-2,-1), keepdim=True)
                field /= field.amax((-2,-1), keepdim=True).clamp_min(1e-6)
                q = q*(1-pars["illumination"]*field)
            elif corruption == "calibration":
                gains = 1 + (2*torch.rand((b,3,1,1), device=x.device, generator=generator)-1)*pars["gain"]
                offsets = (2*torch.rand((b,3,1,1), device=x.device, generator=generator)-1)*pars["offset"]
                q = gains*q + offsets
            elif corruption == "blur":
                q = blur(q, pars["blur_sigma"])
            else:
                raise ValueError(corruption)
            z[:, t] = q.clamp(0,1)
        return z.reshape_as(x).to(dtype)


def apply_recipe(x: torch.Tensor, recipe: Recipe, key: str, cfg: Config) -> torch.Tensor:
    out = x
    for step, (corruption, severity, multiplier) in enumerate(recipe):
        generator = torch.Generator(device=x.device).manual_seed(
            hseed(cfg.seed, key, step, corruption, severity, multiplier)
        )
        full = perturb(out, corruption, severity, generator)
        out = (out + float(multiplier)*(full-out)).clamp(0,1)
    return out


def activated(cfg: Config, corruption: str, multiplier: float = 1.0) -> Recipe:
    return ((corruption, "stress", cfg.scale(corruption)*multiplier),)


def composite(cfg: Config, family: str) -> Recipe:
    names = ("drift", "calibration") if family == "radiometric" else ("illumination", "blur")
    return tuple((name, "stress", cfg.scale(name)) for name in names)


def ramp(epoch: int, total: int, fraction: float) -> float:
    n = max(1, math.ceil(total*fraction))
    return min(1.0, (epoch+1)/n)


# =============================================================================
# 6. Losses and metrics
# =============================================================================

def supervised_loss(logits, target, weights, dice_weight):
    ce = F.cross_entropy(logits, target, weight=weights)
    p = torch.softmax(logits, 1)[:,1]; y = (target==1).float()
    inter = (p*y).sum((-2,-1)); denom = p.sum((-2,-1)) + y.sum((-2,-1))
    dice = 1 - ((2*inter+1e-6)/(denom+1e-6)).mean()
    return ce + dice_weight*dice


def hcat_loss(shifted_logits, clean_prediction, tau):
    other = 1-clean_prediction
    zc = torch.gather(shifted_logits, 1, clean_prediction[:,None]).squeeze(1)
    zo = torch.gather(shifted_logits, 1, other[:,None]).squeeze(1)
    return F.relu(tau-(zc-zo)).mean()


def metrics(tp, tn, fp, fn):
    p = tp/max(tp+fp,1); r = tp/max(tp+fn,1); s = tn/max(tn+fp,1)
    f1 = 2*p*r/max(p+r,1e-12); iou = tp/max(tp+fp+fn,1)
    total = tp+tn+fp+fn; acc = (tp+tn)/max(total,1)
    pe = ((tp+fp)*(tp+fn)+(tn+fp)*(tn+fn))/max(total*total,1)
    k = (acc-pe)/max(1-pe,1e-12)
    return {"P":p, "R":r, "F1":f1, "K":k, "IoU":iou, "BA":0.5*(r+s)}


def batch_confusions(y, pred):
    result=[]
    for a,b in zip(y,pred):
        result.append((
            int(((a==1)&(b==1)).sum()), int(((a==0)&(b==0)).sum()),
            int(((a==0)&(b==1)).sum()), int(((a==1)&(b==0)).sum())
        ))
    return result


# =============================================================================
# 7. Training
# =============================================================================

def pgd_attack(model, x, y, weights, epsilon, steps, generator):
    x0=x.detach()
    adv=(x0+torch.empty_like(x0).uniform_(-epsilon,epsilon,generator=generator)).clamp(0,1)
    step=max(epsilon/max(steps-0.5,1), epsilon/steps)
    state=model.training; model.eval()
    for _ in range(steps):
        adv.requires_grad_(True)
        loss=F.cross_entropy(model(adv),y,weight=weights)
        grad=torch.autograd.grad(loss,adv)[0]
        adv=(adv.detach()+step*grad.sign())
        adv=torch.maximum(torch.minimum(adv,x0+epsilon),x0-epsilon).clamp(0,1).detach()
    model.train(state)
    return adv


def train_epoch(method, model, loader, optimizer, scaler, weights, cfg, device, epoch):
    model.train(); amp=cfg.use_amp and device.type=="cuda"; start=time.time()
    total_loss=total_pixels=0; tp=tn=fp=fn=0
    shift_gen=torch.Generator(device=device).manual_seed(hseed(cfg.seed,"shift",epoch))
    pgd_gen=torch.Generator(device=device).manual_seed(hseed(cfg.seed,"pgd",epoch))
    for batch_index,(x,y,_) in enumerate(tqdm(loader,desc=f"{method} e{epoch+1}",leave=False)):
        x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        if method=="pgdat":
            eps=cfg.pgd_epsilon*ramp(epoch,cfg.branch_epochs,cfg.pgd_ramp_fraction)
            with torch.enable_grad():
                xa=pgd_attack(model,x,y,weights,eps,cfg.pgd_steps,pgd_gen)
            ctx=torch.amp.autocast("cuda",enabled=amp) if device.type=="cuda" else nullcontext()
            with ctx:
                lc=model(x); la=model(xa)
                loss=cfg.pgd_clean_weight*supervised_loss(lc,y,weights,cfg.dice_weight)+(1-cfg.pgd_clean_weight)*supervised_loss(la,y,weights,cfg.dice_weight)
                logits=lc
        else:
            ctx=torch.amp.autocast("cuda",enabled=amp) if device.type=="cuda" else nullcontext()
            with ctx:
                clean=model(x); clean_sup=supervised_loss(clean,y,weights,cfg.dice_weight)
                if method=="standard":
                    loss=clean_sup; logits=clean
                else:
                    ci=int(torch.randint(0,len(cfg.corruptions),(1,),device=device,generator=shift_gen))
                    corr=cfg.corruptions[ci]
                    full=apply_recipe(x,activated(cfg,corr),f"train|{epoch}|batch={batch_index}",cfg)
                    a=ramp(epoch,cfg.branch_epochs,cfg.perturbation_ramp_fraction)
                    xs=(x+a*(full-x)).clamp(0,1)
                    shifted=model(xs)
                    shifted_sup=supervised_loss(shifted,y,weights,cfg.dice_weight)
                    consistency=hcat_loss(shifted,clean.detach().argmax(1),cfg.hcat_tau)
                    if method=="physaug":
                        loss=cfg.physaug_clean_weight*clean_sup+(1-cfg.physaug_clean_weight)*shifted_sup
                    elif method=="hcat":
                        loss=clean_sup+cfg.hcat_lambda*consistency
                    elif method=="hybrid":
                        base=cfg.physaug_clean_weight*clean_sup+(1-cfg.physaug_clean_weight)*shifted_sup
                        loss=base+cfg.hybrid_lambda*consistency
                    else:
                        raise ValueError(method)
                    logits=clean
        scaler.scale(loss).backward(); scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.grad_clip)
        scaler.step(optimizer); scaler.update()
        with torch.no_grad():
            for c in batch_confusions(y,logits.argmax(1)):
                tp+=c[0];tn+=c[1];fp+=c[2];fn+=c[3]
        total_loss+=float(loss.detach())*y.numel(); total_pixels+=y.numel()
    return {"loss":total_loss/max(total_pixels,1),"F1":metrics(tp,tn,fp,fn)["F1"],"seconds":time.time()-start}


@torch.no_grad()
def evaluate(model, loader, device, cfg, recipe: Recipe=(), condition="clean"):
    model.eval(); amp=cfg.use_amp and device.type=="cuda"
    rows=[]; pt=pn=pf=pm=0
    for bi,(x,y,names) in enumerate(loader):
        x=x.to(device,non_blocking=True); y=y.to(device,non_blocking=True)
        if recipe:
            x=apply_recipe(x,recipe,f"eval|{condition}|{bi}",cfg)
        ctx=torch.amp.autocast("cuda",enabled=amp) if device.type=="cuda" else nullcontext()
        with ctx: pred=model(x).argmax(1)
        for name,(tp,tn,fp,fn) in zip(names,batch_confusions(y,pred)):
            row={"sample_id":str(name),"condition":condition,"tp":tp,"tn":tn,"fp":fp,"fn":fn}
            row.update(metrics(tp,tn,fp,fn)); rows.append(row)
            pt+=tp;pn+=tn;pf+=fp;pm+=fn
    df=pd.DataFrame(rows)
    summary={f"macro_{col}":float(df[col].mean()) for col in ("P","R","F1","K","IoU","BA")}
    summary.update({f"pooled_{k}":v for k,v in metrics(pt,pn,pf,pm).items()})
    return summary,df


def dev_score(model, loader, cfg, device):
    clean,_=evaluate(model,loader,device,cfg,(), "dev_clean")
    av=[]
    for corr in cfg.corruptions:
        s,_=evaluate(model,loader,device,cfg,activated(cfg,corr),f"dev_{corr}")
        av.append(s["macro_F1"])
    cv=[]
    for family in ("radiometric","optical"):
        s,_=evaluate(model,loader,device,cfg,composite(cfg,family),f"dev_comp_{family}")
        cv.append(s["macro_F1"])
    c=float(clean["macro_F1"]); a=float(np.mean(av)); q=float(np.mean(cv))
    score=cfg.selection_clean_weight*c+cfg.selection_activated_weight*a+cfg.selection_composite_weight*q
    return {"clean":c,"activated":a,"composite":q,"score":score}


def save_checkpoint(path,model,epoch,method,cfg,extra):
    torch.save({"model_state":model.state_dict(),"epoch":epoch,"method":method,"config":asdict(cfg),"extra":extra},path)


def train_warmup(cfg,train_ds,selection_loader,weights,dirs,device):
    path=dirs["checkpoints"]/ "shared_warmup.pt"; hist_path=dirs["results"]/ "warmup_history.csv"
    if path.exists() and hist_path.exists():
        print("[resume] warmup"); return path
    set_seed(cfg.seed); model=build_model(cfg).to(device)
    opt=AdamW(model.parameters(),lr=cfg.warmup_lr,weight_decay=cfg.weight_decay)
    scaler=torch.amp.GradScaler("cuda",enabled=cfg.use_amp and device.type=="cuda")
    history=[]
    for epoch in range(cfg.warmup_epochs):
        loader=make_loader(train_ds,cfg.train_batch_size,True,cfg,epoch)
        row=train_epoch("standard",model,loader,opt,scaler,weights,cfg,device,epoch)
        clean,_=evaluate(model,selection_loader,device,cfg,(),f"warmup_{epoch+1}")
        row.update({"epoch":epoch+1,"dev_clean_F1":clean["macro_F1"]});history.append(row)
        print(f"[warmup] {epoch+1}/{cfg.warmup_epochs} train={row['F1']:.4f} dev={clean['macro_F1']:.4f}")
    save_checkpoint(path,model,cfg.warmup_epochs,"warmup",cfg,history[-1])
    pd.DataFrame(history).to_csv(hist_path,index=False)
    del model;gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return path


def train_branch(method,warmup,cfg,train_ds,selection_loader,weights,dirs,device):
    best=dirs["checkpoints"]/f"{method}_best.pt"; hist_path=dirs["results"]/f"{method}_history.csv"; res_path=dirs["results"]/f"{method}_resource.json"
    if best.exists() and hist_path.exists() and res_path.exists():
        print("[resume]",method);return best,json.loads(res_path.read_text())
    set_seed(cfg.seed);model=build_model(cfg).to(device);model.load_state_dict(torch_load(warmup,device)["model_state"])
    opt=AdamW(model.parameters(),lr=cfg.branch_lr,weight_decay=cfg.weight_decay)
    sched=ReduceLROnPlateau(opt,mode="max",factor=0.5,patience=2,min_lr=1e-6)
    scaler=torch.amp.GradScaler("cuda",enabled=cfg.use_amp and device.type=="cuda")
    history=[];best_score=-1;best_epoch=0;start=time.time()
    if torch.cuda.is_available():torch.cuda.reset_peak_memory_stats()
    for epoch in range(cfg.branch_epochs):
        loader=make_loader(train_ds,cfg.train_batch_size,True,cfg,epoch)
        row=train_epoch(method,model,loader,opt,scaler,weights,cfg,device,epoch)
        dev={"clean":np.nan,"activated":np.nan,"composite":np.nan,"score":np.nan}
        if epoch+1>=cfg.selection_start_epoch and ((epoch+1)%cfg.selection_every==0 or epoch+1==cfg.branch_epochs):
            dev=dev_score(model,selection_loader,cfg,device);sched.step(dev["score"])
            if dev["score"]>best_score:
                best_score=dev["score"];best_epoch=epoch+1
                save_checkpoint(best,model,best_epoch,method,cfg,dev)
        row.update({"epoch":epoch+1,"dev_clean":dev["clean"],"dev_activated":dev["activated"],"dev_composite":dev["composite"],"dev_score":dev["score"]})
        history.append(row);print(f"[{method}] {epoch+1}/{cfg.branch_epochs} train={row['F1']:.4f} score={dev['score']:.4f}")
    if best_epoch==0:
        dev=dev_score(model,selection_loader,cfg,device);best_epoch=cfg.branch_epochs;best_score=dev["score"];save_checkpoint(best,model,best_epoch,method,cfg,dev)
    pd.DataFrame(history).to_csv(hist_path,index=False)
    resource={"method":method,"best_epoch":best_epoch,"best_dev_score":best_score,"branch_seconds":time.time()-start,
              "peak_gpu_mb":torch.cuda.max_memory_allocated()/1024**2 if torch.cuda.is_available() else 0,
              "parameters":parameter_count(model),"forward_passes":cfg.pgd_steps+2 if method=="pgdat" else (1 if method=="standard" else 2)}
    save_json(resource,res_path)
    del model;gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
    return best,resource


# =============================================================================
# 8. Test matrix and summaries
# =============================================================================

def conditions(cfg):
    result=[("clean","clean",())]
    for sev in ("mild","moderate"):
        for corr in cfg.corruptions:
            result.append((f"{corr}_{sev}","ordinary",((corr,sev,1.0),)))
    for corr in cfg.corruptions:
        result.append((f"{corr}_activated","activated",activated(cfg,corr)))
    for corr in cfg.corruptions:
        result.append((f"{corr}_extrapolated","extrapolated",activated(cfg,corr,cfg.extrapolation_multiplier)))
    result += [("composite_radiometric","composite",composite(cfg,"radiometric")),
               ("composite_optical","composite",composite(cfg,"optical"))]
    return result


def test_all(checkpoints,cfg,test_loader,dirs,device):
    sp=dirs["results"]/ "sysu_condition_summary.csv"; pp=dirs["results"]/ "sysu_per_image_metrics.csv"
    if sp.exists() and pp.exists():
        print("[resume] test matrix");return pd.read_csv(sp),pd.read_csv(pp)
    summaries=[];frames=[]
    for method in cfg.methods:
        model=build_model(cfg).to(device);payload=torch_load(checkpoints[method],device);model.load_state_dict(payload["model_state"])
        for condition,regime,recipe in conditions(cfg):
            print("[test]",DISPLAY[method],condition)
            summary,df=evaluate(model,test_loader,device,cfg,recipe,condition)
            summary.update({"method":method,"display":DISPLAY[method],"condition":condition,"regime":regime,"epoch":payload.get("epoch",-1)})
            df.insert(0,"method",method);df.insert(1,"regime",regime);frames.append(df);summaries.append(summary)
        del model;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    s=pd.DataFrame(summaries);p=pd.concat(frames,ignore_index=True);s.to_csv(sp,index=False);p.to_csv(pp,index=False);return s,p


def aggregate(per_image,cfg,resources,dirs,device):
    rows=[]
    for method in cfg.methods:
        md=per_image[per_image.method==method]
        for regime in ("clean","ordinary","activated","extrapolated","composite"):
            g=md[md.regime==regime]
            rows.append({"method":method,"display":DISPLAY[method],"regime":regime,
                         **{col:float(g[col].mean()) for col in ("P","R","F1","K","IoU","BA")}})
        condition_means=md[md.regime!="clean"].groupby("condition").F1.mean()
        rows.append({"method":method,"display":DISPLAY[method],"regime":"worst","P":np.nan,"R":np.nan,
                     "F1":float(condition_means.min()),"K":np.nan,"IoU":np.nan,"BA":np.nan})
    regimes=pd.DataFrame(rows);regimes.to_csv(dirs["results"]/ "sysu_regime_summary.csv",index=False)
    model=build_model(cfg).to(device);params=parameter_count(model);macs=conv_macs(model,device);del model
    main=[];severity=[]
    for method in cfg.methods:
        m=regimes[regimes.method==method].set_index("regime");r=next(x for x in resources if x["method"]==method)
        main.append({"method":method,"display":DISPLAY[method],
                     "clean_P":m.loc["clean","P"],"clean_R":m.loc["clean","R"],"clean_F1":m.loc["clean","F1"],"clean_K":m.loc["clean","K"],
                     "activated_P":m.loc["activated","P"],"activated_R":m.loc["activated","R"],"activated_F1":m.loc["activated","F1"],"activated_K":m.loc["activated","K"],
                     "parameters":params,"MACs_256":macs,"branch_seconds":r["branch_seconds"],"best_epoch":r["best_epoch"]})
        severity.append({"method":method,"display":DISPLAY[method],**{name:m.loc[name,"F1"] for name in ("clean","ordinary","activated","extrapolated","composite","worst")}})
    main=pd.DataFrame(main);severity=pd.DataFrame(severity)
    main.to_csv(dirs["results"]/ "sysu_main_table_values.csv",index=False)
    severity.to_csv(dirs["results"]/ "sysu_severity_values.csv",index=False)
    lines=[f"{row.display} & {row.clean_P:.3f} & {row.clean_R:.3f} & {row.clean_F1:.3f} & {row.clean_K:.3f} & {row.activated_P:.3f} & {row.activated_R:.3f} & {row.activated_F1:.3f} & {row.activated_K:.3f} \\\\" for row in main.itertuples()]
    (dirs["results"]/ "sysu_latex_rows.txt").write_text("\n".join(lines)+"\n")
    return regimes,main,severity


def bootstrap(per_image,cfg,dirs):
    rows=[];rng=np.random.default_rng(cfg.seed)
    for a,b in (("hcat","physaug"),("hcat","standard"),("hybrid","physaug"),("pgdat","standard")):
        for regime in ("clean","ordinary","activated","extrapolated","composite"):
            da=per_image[(per_image.method==a)&(per_image.regime==regime)].groupby("sample_id").F1.mean()
            db=per_image[(per_image.method==b)&(per_image.regime==regime)].groupby("sample_id").F1.mean()
            merged=pd.concat([da.rename("a"),db.rename("b")],axis=1).dropna();d=(merged.a-merged.b).to_numpy()
            draws=np.empty(cfg.bootstrap_repeats)
            for i in range(cfg.bootstrap_repeats):
                draws[i]=d[rng.integers(0,len(d),len(d))].mean()
            rows.append({"method_a":a,"method_b":b,"regime":regime,"n":len(d),"mean":d.mean(),
                         "ci_low":np.quantile(draws,.025),"ci_high":np.quantile(draws,.975)})
    result=pd.DataFrame(rows);result.to_csv(dirs["results"]/ "sysu_paired_bootstrap.csv",index=False);return result


def severity_plot(table,dirs):
    names=("clean","ordinary","activated","extrapolated","composite")
    fig,ax=plt.subplots(figsize=(8,4.8));x=np.arange(len(names))
    for row in table.itertuples():
        ax.plot(x,[getattr(row,n) for n in names],marker="o",label=row.display)
    ax.set_xticks(x);ax.set_xticklabels(["Clean","Ordinary","Activated","Extrapolated","Composite"])
    ax.set_ylabel("Scene-macro change F1");ax.set_title("SYSU-CD robustness replication")
    ax.grid(True,alpha=.3);ax.legend(ncol=3);fig.tight_layout();fig.savefig(dirs["figures"]/ "severity_progression.png",dpi=180);plt.close(fig)


# =============================================================================
# 9. Main
# =============================================================================

def run(cfg: Config = CFG) -> Path:
    mount_drive();set_seed(cfg.seed);device=torch.device("cuda" if torch.cuda.is_available() else "cpu");dirs=create_dirs(cfg)
    print("="*96);print("SYSU-CD LARGE-SCALE HCAT REPLICATION V3.0");print("Device:",device);print("Output:",dirs["root"]);print("="*96)
    root=prepare_zip(cfg);manifests,protocol=resolve_splits(root,cfg);save_json(protocol,dirs["results"]/ "split_protocol.json")
    pd.DataFrame([dataclasses.asdict(r) for split in ("train","val","test") for r in manifests[split]]).to_csv(dirs["records"]/ "manifest.csv",index=False)
    order=np.random.default_rng(cfg.seed).permutation(len(manifests["val"]))
    selection=[manifests["val"][int(i)] for i in order[:cfg.selection_images]]
    save_json({"selection_ids":[r.sample_id for r in selection],"test_used":False},dirs["records"]/ "selection_subset.json")
    train_ds=SYSUDense(manifests["train"],True,cfg.seed);selection_ds=SYSUDense(selection,False,cfg.seed);test_ds=SYSUDense(manifests["test"],False,cfg.seed)
    selection_loader=make_loader(selection_ds,cfg.eval_batch_size,False,cfg);test_loader=make_loader(test_ds,cfg.eval_batch_size,False,cfg)
    weights=class_weights(manifests["train"],cfg,dirs).to(device)
    warmup=train_warmup(cfg,train_ds,selection_loader,weights,dirs,device)
    checkpoints={};resources=[]
    for method in cfg.methods:
        ckpt,res=train_branch(method,warmup,cfg,train_ds,selection_loader,weights,dirs,device);checkpoints[method]=ckpt;resources.append(res)
    pd.DataFrame(resources).to_csv(dirs["results"]/ "training_resources.csv",index=False)
    _,per_image=test_all(checkpoints,cfg,test_loader,dirs,device)
    regimes,main,severity=aggregate(per_image,cfg,resources,dirs,device)
    intervals=bootstrap(per_image,cfg,dirs);severity_plot(severity,dirs)
    save_json({
        "dataset_role":"large RGB replication addressing evaluation scale",
        "standard_split":protocol,
        "frozen_OSCD_scales":{c:cfg.scale(c) for c in cfg.corruptions},
        "test_pairs":len(manifests["test"]),
        "test_used_for_training_selection_or_tuning":False,
        "not_claimed":["multispectral validation","Sentinel-2 sensor realism","natural domain-shift validation"],
        "primary_metrics":"scene-macro P/R/F1/K over all 4,000 test pairs",
    },dirs["results"]/ "experiment_protocol.json")
    save_json({"main_table":str(dirs["results"]/ "sysu_main_table_values.csv"),
               "severity_table":str(dirs["results"]/ "sysu_severity_values.csv"),
               "latex_rows":str(dirs["results"]/ "sysu_latex_rows.txt"),
               "paired_bootstrap":str(dirs["results"]/ "sysu_paired_bootstrap.csv")},
              dirs["root"]/ "completed_sysu_validation.json")
    print("\nMain table:\n",main.to_string(index=False));print("\nSeverity:\n",severity.to_string(index=False))
    print("\nHCAT vs PhysAug:\n",intervals[(intervals.method_a=="hcat")&(intervals.method_b=="physaug")].to_string(index=False))
    return dirs["root"]


# =============================================================================
# 10. Synthetic smoke test
# =============================================================================

def _smoke_test() -> None:
    root=Path("/tmp/sysu_v3_smoke");shutil.rmtree(root,ignore_errors=True)
    rng=np.random.default_rng(7)
    counts={"train":4,"val":3,"test":2}
    for split,n in counts.items():
        for role in ("time1","time2","label"):(root/split/role).mkdir(parents=True,exist_ok=True)
        for i in range(n):
            a=rng.integers(0,256,(64,64,3),dtype=np.uint8);b=a.copy();mask=np.zeros((64,64),np.uint8)
            mask[10:30,20:40]=1;b[10:30,20:40]=np.clip(b[10:30,20:40].astype(int)+35,0,255)
            Image.fromarray(a).save(root/split/"time1"/f"{i}.png");Image.fromarray(b.astype(np.uint8)).save(root/split/"time2"/f"{i}.png");Image.fromarray(mask*255).save(root/split/"label"/f"{i}.png")
    cfg=Config(expected_train=4,expected_val=3,expected_test=2,num_workers=0,train_batch_size=2,eval_batch_size=2,
               warmup_epochs=1,branch_epochs=1,selection_images=1,selection_start_epoch=1,selection_every=1,use_amp=False,bootstrap_repeats=10)
    manifests,protocol=resolve_splits(root,cfg);assert protocol["counts"]==counts
    ds=SYSUDense(manifests["train"],True,cfg.seed);loader=make_loader(ds,2,True,cfg);x,y,names=next(iter(loader))
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu");model=build_model(cfg).to(device);x=x.to(device);y=y.to(device)
    weights=torch.tensor([1.,2.],device=device);opt=AdamW(model.parameters(),lr=1e-4);scaler=torch.amp.GradScaler("cuda",enabled=False)
    for method in cfg.methods:
        row=train_epoch(method,model,[(x,y,names)],opt,scaler,weights,cfg,device,0);assert np.isfinite(row["loss"])
    shifted=apply_recipe(x,activated(cfg,"drift"),"smoke",cfg);assert shifted.shape==x.shape
    print(f"[smoke] OK | counts={counts} batch={tuple(x.shape)} params={parameter_count(model):,}")




# =============================================================================
# 11. Reduced 12,000-pair training-subset replication v3.1
# =============================================================================

@dataclass
class ReducedConfig:
    """
    Scale-oriented replication on the available SYSU-CD training subset.

    This is deliberately NOT labelled as the official SYSU-CD benchmark
    protocol. The archive contains only 12,000 pairs under train/time1,
    train/time2, and train/label. A deterministic 7,200/2,400/2,400 internal
    split is therefore used.

    Sequential gate:
      1. train Standard;
      2. freeze it and evaluate clean held-out performance;
      3. train PhysAug and HCAT only if the clean gate passes.
    """

    # Dataset and output.
    sysu_zip_path: str = (
        "/content/drive/MyDrive/datasets/SYSU-CD/SYSU-CD.zip"
    )
    local_zip_path: str = "/content/SYSU-CD.zip"
    local_extract_root: str = "/content/SYSU-CD"
    output_root: str = (
        "/content/drive/MyDrive/CD_Verify/"
        "SPAICE_SYSU_REDUCED_VALIDATION_V3_1/"
        "sysu_reduced_7200_2400_2400_seed2489"
    )

    seed: int = 2489
    available_pairs: int = 12000
    train_pairs: int = 7200
    val_pairs: int = 2400
    test_pairs: int = 2400

    # Training.
    train_batch_size: int = 16
    eval_batch_size: int = 32
    num_workers: int = 2
    use_amp: bool = True

    standard_epochs: int = 12
    robust_epochs: int = 6
    standard_lr: float = 3e-4
    branch_lr: float = 7.5e-5
    weight_decay: float = 5e-4
    grad_clip: float = 5.0
    dice_weight: float = 0.20
    max_change_weight: float = 20.0
    model_base: int = 8

    # A fixed validation subset keeps repeated robust selection affordable.
    selection_images: int = 512
    selection_clean_weight: float = 0.25
    selection_activated_weight: float = 0.50
    selection_composite_weight: float = 0.25

    # Healthy-baseline gate, evaluated once on all 2,400 held-out pairs.
    gate_min_macro_f1: float = 0.45
    gate_min_pooled_f1: float = 0.50
    gate_min_pooled_recall: float = 0.25
    stop_if_gate_fails: bool = True

    # Matched robustness branches.
    hcat_lambda: float = 0.35
    hcat_tau: float = 0.10
    physaug_clean_weight: float = 0.50
    perturbation_ramp_fraction: float = 0.25

    # Retained only because shared utilities reference these fields.
    hybrid_lambda: float = 0.35
    pgd_epsilon: float = 0.02
    pgd_steps: int = 3
    pgd_clean_weight: float = 0.50
    pgd_ramp_fraction: float = 0.25

    # Frozen OSCD-selected acquisition-shift scales.
    challenge_scale_drift: float = 1.50
    challenge_scale_illumination: float = 2.50
    challenge_scale_calibration: float = 2.50
    challenge_scale_blur: float = 2.50
    extrapolation_multiplier: float = 1.25

    bootstrap_repeats: int = 3000
    reset_run: bool = False

    methods: Tuple[str, ...] = (
        "standard",
        "physaug",
        "hcat",
    )
    corruptions: Tuple[str, ...] = (
        "drift",
        "illumination",
        "calibration",
        "blur",
    )

    # Default reduced evaluation: clean + four activated families + two
    # composed shifts. Set True later to add ordinary and extrapolated sweeps.
    run_full_severity_matrix: bool = False

    @property
    def branch_epochs(self) -> int:
        # Shared train_epoch() uses this for the shift ramp.
        return int(self.robust_epochs)

    def scale(self, corruption: str) -> float:
        return float(
            getattr(self, f"challenge_scale_{corruption}")
        )


RCFG = ReducedConfig()


# =============================================================================
# 12. Training-only archive discovery and deterministic internal split
# =============================================================================

def resolve_training_subset_split(
    root: Path,
    cfg: ReducedConfig,
) -> Tuple[
    Dict[str, List[Record]],
    Dict[str, object],
]:
    """
    Resolve:
        root/train/time1
        root/train/time2
        root/train/label

    and create a deterministic pair-level 60/20/20 split.
    """
    source_root = root / "train"
    if not source_root.exists():
        # Tolerate one extra archive wrapper directory.
        candidates = [
            path
            for path in root.rglob("train")
            if path.is_dir()
        ]
        valid = []
        for path in candidates:
            if (
                role_dir(path, T1_ALIASES)
                and role_dir(path, T2_ALIASES)
                and role_dir(path, M_ALIASES)
            ):
                valid.append(path)
        if len(valid) != 1:
            raise RuntimeError(
                "Could not identify exactly one training-only SYSU root. "
                f"Candidates: {valid}"
            )
        source_root = valid[0]

    t1_dir = role_dir(
        source_root,
        T1_ALIASES,
    )
    t2_dir = role_dir(
        source_root,
        T2_ALIASES,
    )
    mask_dir = role_dir(
        source_root,
        M_ALIASES,
    )
    if not (
        t1_dir
        and t2_dir
        and mask_dir
    ):
        raise RuntimeError(
            "Expected train/time1, train/time2, and train/label "
            f"under {source_root}."
        )

    all_records = match_dirs(
        t1_dir,
        t2_dir,
        mask_dir,
        "available_training_subset",
    )
    if len(all_records) != cfg.available_pairs:
        raise RuntimeError(
            f"Expected {cfg.available_pairs} available pairs, "
            f"found {len(all_records)}."
        )

    requested = (
        cfg.train_pairs
        + cfg.val_pairs
        + cfg.test_pairs
    )
    if requested != cfg.available_pairs:
        raise ValueError(
            "Internal split sizes do not sum to the available pair count: "
            f"{requested} != {cfg.available_pairs}."
        )

    order = np.random.default_rng(
        cfg.seed
    ).permutation(
        cfg.available_pairs
    )
    train_end = cfg.train_pairs
    val_end = (
        cfg.train_pairs
        + cfg.val_pairs
    )
    index_map = {
        "train": order[:train_end],
        "val": order[train_end:val_end],
        "test": order[val_end:],
    }
    manifests = {
        split: [
            dataclasses.replace(
                all_records[int(index)],
                split=split,
            )
            for index in indices
        ]
        for split, indices
        in index_map.items()
    }

    sets = {
        split: {
            (
                record.t1,
                record.t2,
                record.mask,
            )
            for record in records
        }
        for split, records
        in manifests.items()
    }
    overlaps = {
        "train_val": len(
            sets["train"]
            & sets["val"]
        ),
        "train_test": len(
            sets["train"]
            & sets["test"]
        ),
        "val_test": len(
            sets["val"]
            & sets["test"]
        ),
    }
    if any(overlaps.values()):
        raise RuntimeError(
            f"Internal split leakage detected: {overlaps}"
        )

    protocol = {
        "dataset_release_available": (
            "SYSU-CD archive containing only the 12,000-pair "
            "training subset"
        ),
        "source_root": str(source_root),
        "source_directories": {
            "time1": str(t1_dir),
            "time2": str(t2_dir),
            "label": str(mask_dir),
        },
        "split_mode": (
            "deterministic pair-level 60/20/20 internal split"
        ),
        "seed": cfg.seed,
        "counts": {
            split: len(records)
            for split, records
            in manifests.items()
        },
        "path_overlap": overlaps,
        "official_SYSU_test_partition_used": False,
        "scientific_boundary": (
            "Scale-oriented replication only. Pair-level splitting "
            "cannot exclude similarity between crops from related source "
            "regions when source-scene identifiers are unavailable."
        ),
    }
    return manifests, protocol


# =============================================================================
# 13. Standard-first resumable training and clean gate
# =============================================================================

def standard_paths(
    dirs: Mapping[str, Path],
) -> Dict[str, Path]:
    return {
        "best": (
            dirs["checkpoints"]
            / "standard_best.pt"
        ),
        "latest": (
            dirs["checkpoints"]
            / "standard_latest.pt"
        ),
        "history": (
            dirs["results"]
            / "standard_history.csv"
        ),
        "resource": (
            dirs["results"]
            / "standard_resource.json"
        ),
        "gate": (
            dirs["results"]
            / "standard_clean_gate.json"
        ),
        "gate_csv": (
            dirs["results"]
            / "standard_clean_gate.csv"
        ),
        "test_scenes": (
            dirs["results"]
            / "standard_clean_test_per_image.csv"
        ),
    }


def train_standard_first(
    cfg: ReducedConfig,
    train_ds: SYSUDense,
    selection_loader: DataLoader,
    test_loader: DataLoader,
    weights: torch.Tensor,
    dirs: Mapping[str, Path],
    device: torch.device,
) -> Tuple[
    Path,
    Dict[str, object],
    Dict[str, object],
]:
    paths = standard_paths(
        dirs
    )

    if (
        paths["best"].exists()
        and paths["resource"].exists()
        and paths["gate"].exists()
    ):
        resource = json.loads(
            paths["resource"].read_text(
                encoding="utf-8"
            )
        )
        gate = json.loads(
            paths["gate"].read_text(
                encoding="utf-8"
            )
        )
        print(
            "[resume] completed Standard model and clean gate"
        )
        return (
            paths["best"],
            resource,
            gate,
        )

    set_seed(cfg.seed)
    model = build_model(
        cfg
    ).to(device)
    optimizer = AdamW(
        model.parameters(),
        lr=cfg.standard_lr,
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
            cfg.use_amp
            and device.type == "cuda"
        ),
    )

    history: List[Dict[str, float]] = []
    start_epoch = 0
    best_dev_f1 = -float("inf")
    best_epoch = 0
    cumulative_seconds = 0.0

    if paths["latest"].exists():
        payload = torch_load(
            paths["latest"],
            device,
        )
        model.load_state_dict(
            payload["model_state"]
        )
        optimizer.load_state_dict(
            payload["optimizer_state"]
        )
        scheduler.load_state_dict(
            payload["scheduler_state"]
        )
        history = list(
            payload.get("history", [])
        )
        start_epoch = int(
            payload["completed_epoch"]
        )
        best_dev_f1 = float(
            payload.get(
                "best_dev_f1",
                -float("inf"),
            )
        )
        best_epoch = int(
            payload.get(
                "best_epoch",
                0,
            )
        )
        cumulative_seconds = float(
            payload.get(
                "cumulative_seconds",
                0.0,
            )
        )
        print(
            f"[resume] Standard from epoch "
            f"{start_epoch}/{cfg.standard_epochs}"
        )

    wall_start = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(
        start_epoch,
        cfg.standard_epochs,
    ):
        loader = make_loader(
            train_ds,
            cfg.train_batch_size,
            True,
            cfg,
            epoch,
        )
        row = train_epoch(
            "standard",
            model,
            loader,
            optimizer,
            scaler,
            weights,
            cfg,
            device,
            epoch,
        )
        dev_summary, _ = evaluate(
            model,
            selection_loader,
            device,
            cfg,
            (),
            f"standard_dev_clean_e{epoch + 1}",
        )
        dev_f1 = float(
            dev_summary["macro_F1"]
        )
        scheduler.step(
            dev_f1
        )
        row.update(
            {
                "epoch": epoch + 1,
                "dev_macro_F1": dev_f1,
                "dev_pooled_F1": float(
                    dev_summary[
                        "pooled_F1"
                    ]
                ),
                "learning_rate": optimizer.param_groups[
                    0
                ]["lr"],
            }
        )
        history.append(row)
        cumulative_seconds += float(
            row["seconds"]
        )

        if dev_f1 > best_dev_f1:
            best_dev_f1 = dev_f1
            best_epoch = epoch + 1
            save_checkpoint(
                paths["best"],
                model,
                best_epoch,
                "standard",
                cfg,
                {
                    "dev_macro_F1": dev_f1,
                    "dev_pooled_F1": float(
                        dev_summary[
                            "pooled_F1"
                        ]
                    ),
                    "checkpoint_policy": (
                        "best clean F1 on the fixed internal "
                        "validation subset"
                    ),
                },
            )

        latest = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "completed_epoch": epoch + 1,
            "best_dev_f1": best_dev_f1,
            "best_epoch": best_epoch,
            "history": history,
            "cumulative_seconds": cumulative_seconds,
            "config": asdict(cfg),
        }
        torch.save(
            latest,
            paths["latest"],
        )
        pd.DataFrame(history).to_csv(
            paths["history"],
            index=False,
        )
        print(
            f"[Standard] {epoch + 1}/{cfg.standard_epochs} "
            f"trainF1={row['F1']:.4f} "
            f"devMacroF1={dev_f1:.4f}"
        )

    # Frozen clean held-out gate.
    best_payload = torch_load(
        paths["best"],
        device,
    )
    model.load_state_dict(
        best_payload["model_state"]
    )
    clean_summary, clean_per_image = evaluate(
        model,
        test_loader,
        device,
        cfg,
        (),
        "standard_clean_gate",
    )
    clean_per_image.to_csv(
        paths["test_scenes"],
        index=False,
    )

    gate = {
        "passed": bool(
            clean_summary["macro_F1"]
            >= cfg.gate_min_macro_f1
            and clean_summary["pooled_F1"]
            >= cfg.gate_min_pooled_f1
            and clean_summary["pooled_R"]
            >= cfg.gate_min_pooled_recall
        ),
        "macro_F1": float(
            clean_summary["macro_F1"]
        ),
        "pooled_P": float(
            clean_summary["pooled_P"]
        ),
        "pooled_R": float(
            clean_summary["pooled_R"]
        ),
        "pooled_F1": float(
            clean_summary["pooled_F1"]
        ),
        "pooled_K": float(
            clean_summary["pooled_K"]
        ),
        "required_macro_F1": (
            cfg.gate_min_macro_f1
        ),
        "required_pooled_F1": (
            cfg.gate_min_pooled_f1
        ),
        "required_pooled_recall": (
            cfg.gate_min_pooled_recall
        ),
        "heldout_pairs": int(
            len(test_loader.dataset)
        ),
        "decision": (
            "Proceed to PhysAug and HCAT"
            if (
                clean_summary["macro_F1"]
                >= cfg.gate_min_macro_f1
                and clean_summary["pooled_F1"]
                >= cfg.gate_min_pooled_f1
                and clean_summary["pooled_R"]
                >= cfg.gate_min_pooled_recall
            )
            else (
                "Stop after Standard; baseline is not "
                "healthy enough for robust comparison"
            )
        ),
    }
    save_json(
        gate,
        paths["gate"],
    )
    pd.DataFrame(
        [gate]
    ).to_csv(
        paths["gate_csv"],
        index=False,
    )

    resource = {
        "method": "standard",
        "display": DISPLAY["standard"],
        "best_epoch": best_epoch,
        "best_dev_macro_F1": best_dev_f1,
        "branch_seconds": float(
            cumulative_seconds
        ),
        "wall_seconds_this_invocation": float(
            time.time() - wall_start
        ),
        "peak_gpu_mb": (
            float(
                torch.cuda.max_memory_allocated()
                / 1024**2
            )
            if torch.cuda.is_available()
            else 0.0
        ),
        "parameters": parameter_count(
            model
        ),
        "forward_passes": 1,
    }
    save_json(
        resource,
        paths["resource"],
    )

    print(
        "\nSTANDARD CLEAN GATE"
    )
    print(
        pd.DataFrame([gate]).to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.6f}"
            ),
        )
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (
        paths["best"],
        resource,
        gate,
    )


# =============================================================================
# 14. Matched resumable PhysAug/HCAT fine-tuning
# =============================================================================

def robust_branch_paths(
    method: str,
    dirs: Mapping[str, Path],
) -> Dict[str, Path]:
    return {
        "best": (
            dirs["checkpoints"]
            / f"{method}_best.pt"
        ),
        "latest": (
            dirs["checkpoints"]
            / f"{method}_latest.pt"
        ),
        "history": (
            dirs["results"]
            / f"{method}_history.csv"
        ),
        "resource": (
            dirs["results"]
            / f"{method}_resource.json"
        ),
    }


def train_reduced_robust_branch(
    method: str,
    standard_checkpoint: Path,
    cfg: ReducedConfig,
    train_ds: SYSUDense,
    selection_loader: DataLoader,
    weights: torch.Tensor,
    dirs: Mapping[str, Path],
    device: torch.device,
) -> Tuple[
    Path,
    Dict[str, object],
]:
    if method not in (
        "physaug",
        "hcat",
    ):
        raise ValueError(
            f"Unsupported reduced branch: {method}"
        )

    paths = robust_branch_paths(
        method,
        dirs,
    )
    if (
        paths["best"].exists()
        and paths["resource"].exists()
    ):
        print(
            f"[resume] completed {DISPLAY[method]} branch"
        )
        return (
            paths["best"],
            json.loads(
                paths["resource"].read_text(
                    encoding="utf-8"
                )
            ),
        )

    set_seed(cfg.seed)
    model = build_model(
        cfg
    ).to(device)
    model.load_state_dict(
        torch_load(
            standard_checkpoint,
            device,
        )["model_state"]
    )
    optimizer = AdamW(
        model.parameters(),
        lr=cfg.branch_lr,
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
            cfg.use_amp
            and device.type == "cuda"
        ),
    )

    history: List[Dict[str, float]] = []
    start_epoch = 0
    best_score = -float("inf")
    best_epoch = 0
    cumulative_seconds = 0.0

    if paths["latest"].exists():
        payload = torch_load(
            paths["latest"],
            device,
        )
        model.load_state_dict(
            payload["model_state"]
        )
        optimizer.load_state_dict(
            payload["optimizer_state"]
        )
        scheduler.load_state_dict(
            payload["scheduler_state"]
        )
        history = list(
            payload.get("history", [])
        )
        start_epoch = int(
            payload["completed_epoch"]
        )
        best_score = float(
            payload.get(
                "best_score",
                -float("inf"),
            )
        )
        best_epoch = int(
            payload.get(
                "best_epoch",
                0,
            )
        )
        cumulative_seconds = float(
            payload.get(
                "cumulative_seconds",
                0.0,
            )
        )
        print(
            f"[resume] {DISPLAY[method]} from epoch "
            f"{start_epoch}/{cfg.robust_epochs}"
        )

    wall_start = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(
        start_epoch,
        cfg.robust_epochs,
    ):
        # Same epoch seed gives PhysAug and HCAT identical patch order,
        # geometry, corruption-family draws, and perturbation fields.
        loader = make_loader(
            train_ds,
            cfg.train_batch_size,
            True,
            cfg,
            epoch,
        )
        row = train_epoch(
            method,
            model,
            loader,
            optimizer,
            scaler,
            weights,
            cfg,
            device,
            epoch,
        )
        dev = dev_score(
            model,
            selection_loader,
            cfg,
            device,
        )
        scheduler.step(
            dev["score"]
        )
        row.update(
            {
                "epoch": epoch + 1,
                "dev_clean": dev["clean"],
                "dev_activated": dev["activated"],
                "dev_composite": dev["composite"],
                "dev_score": dev["score"],
                "learning_rate": optimizer.param_groups[
                    0
                ]["lr"],
            }
        )
        history.append(row)
        cumulative_seconds += float(
            row["seconds"]
        )

        if dev["score"] > best_score:
            best_score = float(
                dev["score"]
            )
            best_epoch = epoch + 1
            save_checkpoint(
                paths["best"],
                model,
                best_epoch,
                method,
                cfg,
                {
                    **dev,
                    "source_standard_checkpoint": str(
                        standard_checkpoint
                    ),
                    "checkpoint_policy": (
                        "best fixed validation score; no held-out "
                        "test or external data used"
                    ),
                },
            )

        latest = {
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "completed_epoch": epoch + 1,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "history": history,
            "cumulative_seconds": cumulative_seconds,
            "source_standard_checkpoint": str(
                standard_checkpoint
            ),
            "config": asdict(cfg),
        }
        torch.save(
            latest,
            paths["latest"],
        )
        pd.DataFrame(history).to_csv(
            paths["history"],
            index=False,
        )
        print(
            f"[{DISPLAY[method]}] "
            f"{epoch + 1}/{cfg.robust_epochs} "
            f"trainF1={row['F1']:.4f} "
            f"devScore={dev['score']:.4f}"
        )

    resource = {
        "method": method,
        "display": DISPLAY[method],
        "best_epoch": best_epoch,
        "best_dev_score": best_score,
        "branch_seconds": float(
            cumulative_seconds
        ),
        "wall_seconds_this_invocation": float(
            time.time() - wall_start
        ),
        "peak_gpu_mb": (
            float(
                torch.cuda.max_memory_allocated()
                / 1024**2
            )
            if torch.cuda.is_available()
            else 0.0
        ),
        "parameters": parameter_count(
            model
        ),
        "forward_passes": 2,
        "source_standard_checkpoint": str(
            standard_checkpoint
        ),
    }
    save_json(
        resource,
        paths["resource"],
    )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return (
        paths["best"],
        resource,
    )


# =============================================================================
# 15. Reduced frozen test matrix and reporting
# =============================================================================

def reduced_conditions(
    cfg: ReducedConfig,
) -> List[
    Tuple[str, str, Recipe]
]:
    if cfg.run_full_severity_matrix:
        return conditions(cfg)

    result = [
        (
            "clean",
            "clean",
            (),
        )
    ]
    for corruption in cfg.corruptions:
        result.append(
            (
                f"{corruption}_activated",
                "activated",
                activated(
                    cfg,
                    corruption,
                ),
            )
        )
    result.extend(
        [
            (
                "composite_radiometric",
                "composite",
                composite(
                    cfg,
                    "radiometric",
                ),
            ),
            (
                "composite_optical",
                "composite",
                composite(
                    cfg,
                    "optical",
                ),
            ),
        ]
    )
    return result


def evaluate_reduced_matrix(
    checkpoints: Mapping[str, Path],
    cfg: ReducedConfig,
    test_loader: DataLoader,
    dirs: Mapping[str, Path],
    device: torch.device,
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    summary_path = (
        dirs["results"]
        / "reduced_condition_summary.csv"
    )
    per_image_path = (
        dirs["results"]
        / "reduced_per_image_metrics.csv"
    )
    if (
        summary_path.exists()
        and per_image_path.exists()
    ):
        print(
            "[resume] completed reduced test matrix"
        )
        return (
            pd.read_csv(summary_path),
            pd.read_csv(per_image_path),
        )

    summaries = []
    frames = []
    for method in cfg.methods:
        model = build_model(
            cfg
        ).to(device)
        payload = torch_load(
            checkpoints[method],
            device,
        )
        model.load_state_dict(
            payload["model_state"]
        )
        model.eval()

        for condition, regime, recipe in reduced_conditions(
            cfg
        ):
            print(
                "[held-out test]",
                DISPLAY[method],
                "|",
                condition,
            )
            summary, frame = evaluate(
                model,
                test_loader,
                device,
                cfg,
                recipe,
                condition,
            )
            summary.update(
                {
                    "method": method,
                    "display": DISPLAY[method],
                    "condition": condition,
                    "regime": regime,
                    "checkpoint_epoch": payload.get(
                        "epoch",
                        payload.get(
                            "completed_epoch",
                            -1,
                        ),
                    ),
                }
            )
            frame.insert(
                0,
                "method",
                method,
            )
            frame.insert(
                1,
                "display",
                DISPLAY[method],
            )
            frame.insert(
                2,
                "regime",
                regime,
            )
            summaries.append(
                summary
            )
            frames.append(
                frame
            )

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary_df = pd.DataFrame(
        summaries
    )
    per_image_df = pd.concat(
        frames,
        ignore_index=True,
    )
    summary_df.to_csv(
        summary_path,
        index=False,
    )
    per_image_df.to_csv(
        per_image_path,
        index=False,
    )
    return (
        summary_df,
        per_image_df,
    )


def aggregate_reduced_results(
    per_image: pd.DataFrame,
    resources: Sequence[
        Mapping[str, object]
    ],
    cfg: ReducedConfig,
    dirs: Mapping[str, Path],
    device: torch.device,
) -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
]:
    rows = []
    for method in cfg.methods:
        method_df = per_image[
            per_image["method"]
            == method
        ]
        for regime in sorted(
            method_df["regime"].unique()
        ):
            group = method_df[
                method_df["regime"]
                == regime
            ]
            tp = int(
                group["tp"].sum()
            )
            tn = int(
                group["tn"].sum()
            )
            fp = int(
                group["fp"].sum()
            )
            fn = int(
                group["fn"].sum()
            )
            pooled = metrics(
                tp,
                tn,
                fp,
                fn,
            )
            rows.append(
                {
                    "method": method,
                    "display": DISPLAY[method],
                    "regime": regime,
                    "n_pair_conditions": len(group),
                    **{
                        f"macro_{column}": float(
                            group[column].mean()
                        )
                        for column in (
                            "P",
                            "R",
                            "F1",
                            "K",
                            "IoU",
                            "BA",
                        )
                    },
                    **{
                        f"pooled_{key}": value
                        for key, value
                        in pooled.items()
                    },
                }
            )

    regime_df = pd.DataFrame(
        rows
    )
    regime_df.to_csv(
        dirs["results"]
        / "reduced_regime_summary.csv",
        index=False,
    )

    model = build_model(
        cfg
    ).to(device)
    parameters = parameter_count(
        model
    )
    macs = conv_macs(
        model,
        device,
    )
    del model

    resource_df = pd.DataFrame(
        resources
    )
    main_rows = []
    for method in cfg.methods:
        clean = regime_df[
            (regime_df["method"] == method)
            & (regime_df["regime"] == "clean")
        ].iloc[0]
        activated_row = regime_df[
            (regime_df["method"] == method)
            & (regime_df["regime"] == "activated")
        ].iloc[0]
        composite_row = regime_df[
            (regime_df["method"] == method)
            & (regime_df["regime"] == "composite")
        ].iloc[0]
        resource = resource_df[
            resource_df["method"]
            == method
        ].iloc[0]
        main_rows.append(
            {
                "method": method,
                "display": DISPLAY[method],
                "clean_macro_P": clean["macro_P"],
                "clean_macro_R": clean["macro_R"],
                "clean_macro_F1": clean["macro_F1"],
                "clean_macro_K": clean["macro_K"],
                "clean_pooled_F1": clean["pooled_F1"],
                "activated_macro_P": activated_row["macro_P"],
                "activated_macro_R": activated_row["macro_R"],
                "activated_macro_F1": activated_row["macro_F1"],
                "activated_macro_K": activated_row["macro_K"],
                "activated_pooled_F1": activated_row["pooled_F1"],
                "composite_macro_F1": composite_row["macro_F1"],
                "composite_pooled_F1": composite_row["pooled_F1"],
                "parameters": parameters,
                "MACs_256": macs,
                "training_seconds": resource["branch_seconds"],
                "best_epoch": resource["best_epoch"],
            }
        )

    main_df = pd.DataFrame(
        main_rows
    )
    main_df.to_csv(
        dirs["results"]
        / "reduced_main_table_values.csv",
        index=False,
    )

    lines = []
    for row in main_df.itertuples():
        lines.append(
            (
                f"{row.display} "
                f"& {row.clean_macro_P:.3f} "
                f"& {row.clean_macro_R:.3f} "
                f"& {row.clean_macro_F1:.3f} "
                f"& {row.clean_macro_K:.3f} "
                f"& {row.activated_macro_P:.3f} "
                f"& {row.activated_macro_R:.3f} "
                f"& {row.activated_macro_F1:.3f} "
                f"& {row.activated_macro_K:.3f} \\\\"
            )
        )
    (
        dirs["results"]
        / "reduced_main_table_latex_rows.txt"
    ).write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    return (
        regime_df,
        main_df,
    )


def reduced_bootstrap(
    per_image: pd.DataFrame,
    cfg: ReducedConfig,
    dirs: Mapping[str, Path],
) -> pd.DataFrame:
    rows = []
    rng = np.random.default_rng(
        cfg.seed
    )
    for method_a, method_b in (
        ("hcat", "physaug"),
        ("hcat", "standard"),
        ("physaug", "standard"),
    ):
        for regime in (
            "clean",
            "activated",
            "composite",
        ):
            a = (
                per_image[
                    (per_image["method"] == method_a)
                    & (per_image["regime"] == regime)
                ]
                .groupby(
                    "sample_id"
                )["F1"]
                .mean()
                .rename("a")
            )
            b = (
                per_image[
                    (per_image["method"] == method_b)
                    & (per_image["regime"] == regime)
                ]
                .groupby(
                    "sample_id"
                )["F1"]
                .mean()
                .rename("b")
            )
            merged = pd.concat(
                [a, b],
                axis=1,
            ).dropna()
            differences = (
                merged["a"]
                - merged["b"]
            ).to_numpy(
                dtype=np.float64
            )
            draws = np.empty(
                cfg.bootstrap_repeats,
                dtype=np.float64,
            )
            for repeat in range(
                cfg.bootstrap_repeats
            ):
                indices = rng.integers(
                    0,
                    len(differences),
                    size=len(differences),
                )
                draws[repeat] = (
                    differences[
                        indices
                    ].mean()
                )
            rows.append(
                {
                    "method_a": method_a,
                    "method_b": method_b,
                    "regime": regime,
                    "heldout_pairs": len(
                        differences
                    ),
                    "mean_macro_F1_difference": float(
                        differences.mean()
                    ),
                    "ci_low": float(
                        np.quantile(
                            draws,
                            0.025,
                        )
                    ),
                    "ci_high": float(
                        np.quantile(
                            draws,
                            0.975,
                        )
                    ),
                }
            )

    result = pd.DataFrame(
        rows
    )
    result.to_csv(
        dirs["results"]
        / "reduced_paired_bootstrap.csv",
        index=False,
    )
    return result


def save_reduced_plot(
    main_df: pd.DataFrame,
    dirs: Mapping[str, Path],
) -> None:
    labels = main_df["display"].tolist()
    x = np.arange(
        len(labels)
    )
    width = 0.34

    fig, ax = plt.subplots(
        figsize=(7.6, 4.8)
    )
    ax.bar(
        x - width / 2,
        main_df[
            "clean_macro_F1"
        ].to_numpy(),
        width,
        label="Clean",
    )
    ax.bar(
        x + width / 2,
        main_df[
            "activated_macro_F1"
        ].to_numpy(),
        width,
        label="Activated",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        labels
    )
    ax.set_ylabel(
        "Held-out pair-macro change F1"
    )
    ax.set_title(
        "SYSU-CD training-subset scale replication"
    )
    ax.grid(
        True,
        axis="y",
        alpha=0.3,
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(
        dirs["figures"]
        / "reduced_clean_activated_comparison.png",
        dpi=180,
    )
    plt.close(fig)


# =============================================================================
# 16. Reduced main entry point
# =============================================================================

def run_reduced_sysu(
    cfg: ReducedConfig = RCFG,
) -> Path:
    mount_drive()
    set_seed(
        cfg.seed
    )
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    dirs = create_dirs(
        cfg
    )

    print("=" * 100)
    print(
        "SYSU-CD REDUCED TRAINING-SUBSET REPLICATION V3.1"
    )
    print("Device:", device)
    print("Output:", dirs["root"])
    print(
        "Protocol: available 12,000-pair training subset -> "
        "7,200/2,400/2,400 deterministic internal split"
    )
    print(
        "Sequence: Standard -> clean gate -> PhysAug + HCAT"
    )
    print("=" * 100)

    root = prepare_zip(
        cfg
    )
    manifests, split_protocol = (
        resolve_training_subset_split(
            root,
            cfg,
        )
    )
    save_json(
        split_protocol,
        dirs["results"]
        / "reduced_split_protocol.json",
    )

    manifest_df = pd.DataFrame(
        [
            dataclasses.asdict(record)
            for split in (
                "train",
                "val",
                "test",
            )
            for record in manifests[split]
        ]
    )
    manifest_df.to_csv(
        dirs["records"]
        / "reduced_manifest.csv",
        index=False,
    )

    # Fixed validation subset, never test.
    order = np.random.default_rng(
        cfg.seed
    ).permutation(
        len(manifests["val"])
    )
    selection_count = min(
        cfg.selection_images,
        len(manifests["val"]),
    )
    selection_records = [
        manifests["val"][int(index)]
        for index
        in order[:selection_count]
    ]
    save_json(
        {
            "selection_ids": [
                record.sample_id
                for record
                in selection_records
            ],
            "selection_pairs": len(
                selection_records
            ),
            "test_used": False,
        },
        dirs["records"]
        / "reduced_selection_subset.json",
    )

    train_ds = SYSUDense(
        manifests["train"],
        augment=True,
        seed=cfg.seed,
    )
    selection_ds = SYSUDense(
        selection_records,
        augment=False,
        seed=cfg.seed,
    )
    test_ds = SYSUDense(
        manifests["test"],
        augment=False,
        seed=cfg.seed,
    )

    selection_loader = make_loader(
        selection_ds,
        cfg.eval_batch_size,
        False,
        cfg,
    )
    test_loader = make_loader(
        test_ds,
        cfg.eval_batch_size,
        False,
        cfg,
    )
    weights = class_weights(
        manifests["train"],
        cfg,
        dirs,
    ).to(device)

    standard_checkpoint, standard_resource, gate = (
        train_standard_first(
            cfg,
            train_ds,
            selection_loader,
            test_loader,
            weights,
            dirs,
            device,
        )
    )

    if not bool(
        gate["passed"]
    ):
        save_json(
            {
                "status": (
                    "stopped_after_standard_clean_gate"
                ),
                "gate": gate,
                "output_folder": str(
                    dirs["root"]
                ),
                "scientific_reason": (
                    "A weak held-out Standard model would not "
                    "provide a trustworthy robustness comparison."
                ),
            },
            dirs["root"]
            / "stopped_after_standard_gate.json",
        )
        print(
            "\nThe Standard clean gate failed. "
            "PhysAug and HCAT were not started."
        )
        if cfg.stop_if_gate_fails:
            return dirs["root"]

    checkpoints = {
        "standard": standard_checkpoint
    }
    resources = [
        standard_resource
    ]

    for method in (
        "physaug",
        "hcat",
    ):
        print(
            "\n" + "=" * 80
        )
        print(
            "Matched fine-tuning:",
            DISPLAY[method],
        )
        checkpoint, resource = (
            train_reduced_robust_branch(
                method,
                standard_checkpoint,
                cfg,
                train_ds,
                selection_loader,
                weights,
                dirs,
                device,
            )
        )
        checkpoints[method] = checkpoint
        resources.append(
            resource
        )

    pd.DataFrame(
        resources
    ).to_csv(
        dirs["results"]
        / "reduced_training_resources.csv",
        index=False,
    )

    condition_summary, per_image = (
        evaluate_reduced_matrix(
            checkpoints,
            cfg,
            test_loader,
            dirs,
            device,
        )
    )
    regime_df, main_df = (
        aggregate_reduced_results(
            per_image,
            resources,
            cfg,
            dirs,
            device,
        )
    )
    intervals = reduced_bootstrap(
        per_image,
        cfg,
        dirs,
    )
    save_reduced_plot(
        main_df,
        dirs,
    )

    save_json(
        {
            "revision": (
                "v3.1_reduced_SYSU_training_subset_replication"
            ),
            "dataset_role": (
                "Scale-oriented RGB replication on the "
                "available 12,000-pair training subset"
            ),
            "split_protocol": split_protocol,
            "standard_clean_gate": gate,
            "methods": list(
                cfg.methods
            ),
            "training_sequence": (
                "Standard first; PhysAug and HCAT only "
                "after the held-out clean gate passed"
            ),
            "standard_epochs": (
                cfg.standard_epochs
            ),
            "robust_finetune_epochs": (
                cfg.robust_epochs
            ),
            "robust_initialisation": (
                "best Standard checkpoint selected on a "
                "fixed internal validation subset"
            ),
            "frozen_OSCD_shift_scales": {
                corruption: cfg.scale(
                    corruption
                )
                for corruption
                in cfg.corruptions
            },
            "heldout_pairs": len(
                manifests["test"]
            ),
            "test_used_for_training_selection_or_tuning": False,
            "not_claimed": [
                "official SYSU-CD test benchmark result",
                "cross-region generalisation",
                "multispectral validation",
                "Sentinel-2 sensor realism",
                "natural domain-shift validation",
            ],
        },
        dirs["results"]
        / "reduced_experiment_protocol.json",
    )

    save_json(
        {
            "output_folder": str(
                dirs["root"]
            ),
            "standard_gate": str(
                dirs["results"]
                / "standard_clean_gate.csv"
            ),
            "main_table": str(
                dirs["results"]
                / "reduced_main_table_values.csv"
            ),
            "latex_rows": str(
                dirs["results"]
                / "reduced_main_table_latex_rows.txt"
            ),
            "regime_summary": str(
                dirs["results"]
                / "reduced_regime_summary.csv"
            ),
            "paired_bootstrap": str(
                dirs["results"]
                / "reduced_paired_bootstrap.csv"
            ),
            "plot": str(
                dirs["figures"]
                / "reduced_clean_activated_comparison.png"
            ),
        },
        dirs["root"]
        / "completed_reduced_sysu_replication.json",
    )

    print(
        "\n" + "=" * 100
    )
    print(
        "REDUCED SYSU REPLICATION COMPLETE"
    )
    print("Output:", dirs["root"])
    print(
        "\nStandard clean gate:"
    )
    print(
        pd.DataFrame([gate]).to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.6f}"
            ),
        )
    )
    print(
        "\nMain table:"
    )
    print(
        main_df.to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.6f}"
            ),
        )
    )
    print(
        "\nHCAT minus PhysAug:"
    )
    print(
        intervals[
            (intervals["method_a"] == "hcat")
            & (intervals["method_b"] == "physaug")
        ].to_string(
            index=False,
            float_format=lambda value: (
                f"{value:.6f}"
            ),
        )
    )
    print("=" * 100)
    return dirs["root"]


# =============================================================================
# 17. Reduced protocol smoke test
# =============================================================================

def _smoke_test_reduced() -> None:
    root = Path(
        "/tmp/sysu_reduced_v3_1_smoke"
    )
    shutil.rmtree(
        root,
        ignore_errors=True,
    )
    rng = np.random.default_rng(
        17
    )
    source = root / "train"
    for role in (
        "time1",
        "time2",
        "label",
    ):
        (
            source / role
        ).mkdir(
            parents=True,
            exist_ok=True,
        )

    for index in range(12):
        t1 = rng.integers(
            0,
            256,
            (64, 64, 3),
            dtype=np.uint8,
        )
        t2 = t1.copy()
        mask = np.zeros(
            (64, 64),
            dtype=np.uint8,
        )
        top = 5 + index % 8
        mask[
            top:top + 18,
            20:42,
        ] = 1
        t2[
            top:top + 18,
            20:42,
        ] = np.clip(
            t2[
                top:top + 18,
                20:42,
            ].astype(np.int16)
            + 35,
            0,
            255,
        ).astype(np.uint8)

        Image.fromarray(
            t1
        ).save(
            source
            / "time1"
            / f"{index:04d}.png"
        )
        Image.fromarray(
            t2
        ).save(
            source
            / "time2"
            / f"{index:04d}.png"
        )
        Image.fromarray(
            mask * 255
        ).save(
            source
            / "label"
            / f"{index:04d}.png"
        )

    cfg = ReducedConfig(
        available_pairs=12,
        train_pairs=7,
        val_pairs=2,
        test_pairs=3,
        train_batch_size=2,
        eval_batch_size=2,
        num_workers=0,
        standard_epochs=1,
        robust_epochs=1,
        selection_images=2,
        bootstrap_repeats=10,
        use_amp=False,
        gate_min_macro_f1=0.0,
        gate_min_pooled_f1=0.0,
        gate_min_pooled_recall=0.0,
    )
    manifests, protocol = (
        resolve_training_subset_split(
            root,
            cfg,
        )
    )
    assert protocol["counts"] == {
        "train": 7,
        "val": 2,
        "test": 3,
    }

    dataset = SYSUDense(
        manifests["train"],
        augment=True,
        seed=cfg.seed,
    )
    loader = make_loader(
        dataset,
        2,
        True,
        cfg,
        0,
    )
    x, y, names = next(
        iter(loader)
    )
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )
    model = build_model(
        cfg
    ).to(device)
    x = x.to(device)
    y = y.to(device)
    weights = torch.tensor(
        [1.0, 2.0],
        device=device,
    )
    optimizer = AdamW(
        model.parameters(),
        lr=1e-4,
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=False,
    )
    for method in cfg.methods:
        row = train_epoch(
            method,
            model,
            [(x, y, names)],
            optimizer,
            scaler,
            weights,
            cfg,
            device,
            0,
        )
        assert np.isfinite(
            row["loss"]
        )

    matrix = reduced_conditions(
        cfg
    )
    assert len(matrix) == 7
    print(
        "[reduced smoke] OK | "
        f"counts={protocol['counts']} | "
        f"batch={tuple(x.shape)} | "
        f"conditions={len(matrix)} | "
        f"params={parameter_count(model):,}"
    )


if __name__ == "__main__":
    run_reduced_sysu()
