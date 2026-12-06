#!/usr/bin/env python3
"""Small environment sanity check for the HCAT repository."""
from __future__ import annotations

import importlib
import platform
import sys

PACKAGES = [
    "numpy",
    "pandas",
    "matplotlib",
    "PIL",
    "torch",
    "scipy",
    "skimage",
    "sklearn",
    "tqdm",
]


def main() -> None:
    print("Python:", sys.version.replace("\n", " "))
    print("Platform:", platform.platform())
    failed = []
    for name in PACKAGES:
        try:
            module = importlib.import_module(name)
            version = getattr(module, "__version__", "unknown")
            print(f"[OK] {name:12s} {version}")
        except Exception as exc:
            failed.append(name)
            print(f"[FAIL] {name:12s} {exc}")

    try:
        import torch
        print("CUDA available:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("CUDA device:", torch.cuda.get_device_name(0))
    except Exception:
        pass

    if failed:
        raise SystemExit("Missing packages: " + ", ".join(failed))


if __name__ == "__main__":
    main()
