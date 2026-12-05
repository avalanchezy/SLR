"""DeXOR/Elf/Camel 22-series suite (D7, control): one f64 column per series."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from slr.codec import Table  # noqa: E402

DIR = ROOT / "data" / "public" / "float_benchmark_dexor"


def series():
    return [r["dataset"] for r in json.loads((DIR / "MANIFEST.json").read_text(encoding="utf-8"))]


def load(name):
    v = np.fromfile(DIR / f"{name}.f64", dtype="<f8")
    return Table([v], ["value"], None)
