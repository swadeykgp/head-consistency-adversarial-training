#!/usr/bin/env python3
"""Rebuild the architecture-averaged severity profile from the retained CSV."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ORDER = ["clean", "ordinary", "activated", "extrapolated", "composite"]
DISPLAY = {
    "vanilla": "Vanilla",
    "cleanft": "Clean-FT",
    "physaug": "PhysAug",
    "hcat": "HCAT",
    "pgdat": "PGD-AT",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path("reference_results/matched_severity_progression_pooled.csv"))
    parser.add_argument("--out", type=Path, default=Path("figures/rebuilt_severity_profile.png"))
    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    required = {"method", *ORDER}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing columns: {sorted(missing)}")

    # Average across architectures; preserve one line per method.
    grouped = df.groupby("method", as_index=False)[ORDER].mean(numeric_only=True)

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for _, row in grouped.iterrows():
        method = str(row["method"])
        ax.plot(ORDER, [row[x] for x in ORDER], marker="o", label=DISPLAY.get(method, method))
    ax.set_xlabel("Evaluation regime")
    ax.set_ylabel("Architecture-averaged change F1")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=220, bbox_inches="tight")
    print(args.out)


if __name__ == "__main__":
    main()
