"""nuScenes radar adapter: recovered npz (records + packet_counts) -> SLR Table (18 fields, frames = packets)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from slr.codec import Table  # noqa: E402

DATA = ROOT / "data" / "nuscenes_radar"


def scenes(split):
    return sorted(p.stem for p in (DATA / split).glob("*.npz"))


def load(split, scene):
    z = np.load(DATA / split / f"{scene}.npz")
    rec = z["records"]
    counts = z["packet_counts"]
    cols = [np.ascontiguousarray(rec[name]) for name in rec.dtype.names]
    return Table(cols, list(rec.dtype.names), counts.copy()), rec


def to_records(table, dtype):
    out = np.zeros(table.n, dtype)
    for name, c in zip(table.names, table.cols):
        out[name] = c
    return out
