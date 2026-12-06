#!/usr/bin/env python3
"""Create the paper-style OSCD perturbation atlas from the baseline-audit operators.

This is a convenience helper, not an archived executed source snapshot. It imports
`src/oscd_baseline_audit_v3_1.py` so the displayed perturbations use the same
severity table and operator definitions as the retained final audit code.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_base(repo_root: Path):
    path = repo_root / "src" / "oscd_baseline_audit_v3_1.py"
    spec = importlib.util.spec_from_file_location("hcat_oscd_base", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rgb_raw(base, image_hwc: np.ndarray) -> np.ndarray:
    idx = [base.BAND_ORDER.index("B04"), base.BAND_ORDER.index("B03"), base.BAND_ORDER.index("B02")]
    return image_hwc[..., idx]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--oscd-root", type=Path, required=True)
    parser.add_argument("--scene", default="brasilia")
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--out", type=Path, default=Path("figures/rebuilt_perturbation_atlas.png"))
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    base = load_base(repo_root)
    cfg = base.Config(oscd_root_override=str(args.oscd_root))
    root = base.resolve_oscd_root(cfg)
    scene_dir = root / args.scene
    if not scene_dir.exists():
        raise FileNotFoundError(scene_dir)

    t1_raw, t2_raw, _ = base.read_scene_raw(scene_dir)
    t1 = base.raw_to_reflectance_like(t1_raw)
    t2 = base.raw_to_reflectance_like(t2_raw)

    h, w = t1.shape[:2]
    crop = min(args.crop_size, h, w)
    y0 = max(0, (h - crop) // 2)
    x0 = max(0, (w - crop) // 2)
    ys = slice(y0, y0 + crop)
    xs = slice(x0, x0 + crop)

    clean_t1 = rgb_raw(base, t1)[ys, xs]
    clean_t2 = rgb_raw(base, t2)[ys, xs]
    clean_values = np.concatenate([clean_t1.reshape(-1), clean_t2.reshape(-1)])
    lo, hi = np.percentile(clean_values, [1, 99])

    def display(rgb: np.ndarray) -> np.ndarray:
        return np.clip((rgb - lo) / max(float(hi - lo), 1e-8), 0.0, 1.0)

    labels = ["Clean", "Drift", "Illumination", "Calibration", "Blur"]
    conditions = [("clean", None)] + [(name.lower(), name.lower()) for name in labels[1:]]
    panels = []

    for label, corruption in conditions:
        if corruption is None:
            a, b = t1.copy(), t2.copy()
        else:
            multiplier = base.challenge_scale(cfg, corruption)
            rng1 = np.random.default_rng(base.stable_seed(cfg.seed, args.scene, corruption, "atlas", "t1"))
            rng2 = np.random.default_rng(base.stable_seed(cfg.seed, args.scene, corruption, "atlas", "t2"))
            a = base.apply_single_shift(t1, corruption, "stress", multiplier, rng1)
            b = base.apply_single_shift(t2, corruption, "stress", multiplier, rng2)
        pair = np.concatenate([display(rgb_raw(base, a)[ys, xs]), display(rgb_raw(base, b)[ys, xs])], axis=1)
        panels.append(pair)

    fig, axes = plt.subplots(1, 5, figsize=(14, 3.2))
    for ax, panel, label in zip(axes, panels, labels):
        ax.imshow(panel)
        ax.set_title(label)
        ax.axis("off")
        ax.text(0.25, -0.04, "T1", transform=ax.transAxes, ha="center", va="top")
        ax.text(0.75, -0.04, "T2", transform=ax.transAxes, ha="center", va="top")
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300, bbox_inches="tight")
    pdf = args.out.with_suffix(".pdf")
    fig.savefig(pdf, bbox_inches="tight")
    print(args.out)
    print(pdf)


if __name__ == "__main__":
    main()
