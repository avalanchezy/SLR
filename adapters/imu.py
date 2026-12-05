"""nuScenes CAN ms_imu adapter (D4): int64 utime + 10 float32 fields, in file order.
Splits: fit3 (design), dev8 (evaluation). Expects per-scene .npz files under SLR_IMU_DIR
(default: data/public/imu/<split>/scene-*.npz) containing keys `utime` and `v0`..`v9` (or `vals`).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from slr.codec import Table  # noqa: E402

_BASE = Path(os.environ.get("SLR_IMU_DIR", str(ROOT / "data" / "public" / "imu")))
SRC = {"fit3": _BASE / "fit3", "dev8": _BASE / "dev8"}
NAMES = ["utime"] + [f"v{i}" for i in range(10)]


def scenes(split):
    return sorted(p.stem for p in SRC[split].glob("scene-*.npz"))


def load(split, scene):
    z = np.load(SRC[split] / f"{scene}.npz")
    ts = np.ascontiguousarray(z["utime"], dtype="<i8")
    if "vals" in z:
        vals = np.ascontiguousarray(z["vals"], dtype="<f4")
        cols = [ts] + [np.ascontiguousarray(vals[:, j]) for j in range(vals.shape[1])]
    else:
        cols = [ts] + [np.ascontiguousarray(z[f"v{j}"], dtype="<f4") for j in range(10)]
    return Table(cols, list(NAMES), None)
