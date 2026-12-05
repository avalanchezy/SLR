"""NOAA AIS 2023-01-01, secondary record order (D5 secondary, HELD-OUT CONTROL).

Same records as the primary (adapters/ais.py: MMSI u32, BaseDateTime int64 s, LAT, LON, SOG, COG, Heading, Length,
Width, Draft f64), reordered by a STABLE sort on (MMSI, BaseDateTime): rows with equal (MMSI, BaseDateTime) keep their
file order. The sorted day is cut into the same chunk sizes as the primary (2^20 rows: c000 ... c007, the last has
816,477 rows), identically for every method. Only the row order differs from the primary; chunk c<i> of the two views
holds different rows.

derive() reads data_derived/ais/AIS_2023_01_01.npz (checks its sha256 against data_derived/ais/MANIFEST.json), computes
the permutation and stores it as data_derived/ais_sorted/perm.npy (uint32, sorted row r = source row perm[r]), with a
MANIFEST: source npz sha256, perm sha256, and checks (perm is a bijection; keys non-decreasing; stable ties; per-column
multiset equality of sorted vs source by sorting the words). load() applies the permutation to the primary arrays.
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from slr.codec import Table  # noqa: E402

SRC_DIR = ROOT / "data_derived" / "ais"
SRC_NPZ = SRC_DIR / "AIS_2023_01_01.npz"
DER = ROOT / "data_derived" / "ais_sorted"
PERM = DER / "perm.npy"
NAMES = ["MMSI", "BaseDateTime", "LAT", "LON", "SOG", "COG", "Heading", "Length", "Width", "Draft"]
CHUNK = 1 << 20          # same as adapters/ais.py CHUNK (checked in derive)
_cache = {}


def _source():
    if "d" not in _cache:
        z = np.load(SRC_NPZ)
        _cache["d"] = {k: z[k] for k in z.files}
    return _cache["d"]


def stable_order(mmsi, t):
    """Stable sort by (mmsi, t): sort by t, then stably by mmsi; ties keep file order."""
    o = np.argsort(t, kind="stable")
    o = o[np.argsort(mmsi[o], kind="stable")]
    return o


def derive():
    DER.mkdir(parents=True, exist_ok=True)
    src_man = json.loads((SRC_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    src_sha = hashlib.sha256(SRC_NPZ.read_bytes()).hexdigest()
    assert src_sha == src_man["npz_sha256"], "primary AIS npz differs from its MANIFEST"
    assert src_man["chunk_rows"] == CHUNK
    d = _source()
    n = int(d["MMSI"].size)
    assert n == src_man["rows"]
    perm = stable_order(d["MMSI"], d["BaseDateTime"]).astype(np.uint32)
    np.save(PERM, perm)
    # checks
    p = np.load(PERM).astype(np.int64)
    bijection = bool(p.size == n and (np.bincount(p, minlength=n) == 1).all())
    m, t = d["MMSI"][p].astype(np.int64), d["BaseDateTime"][p]
    dm, dtt = np.diff(m), np.diff(t)
    keys_sorted = bool(((dm > 0) | ((dm == 0) & (dtt >= 0))).all())
    ties = (dm == 0) & (dtt == 0)
    stable = bool((np.diff(p)[ties] > 0).all())
    multiset = {}
    for k in NAMES:
        a = d[k]
        w = a.view({1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[a.dtype.itemsize])
        multiset[k] = bool(np.array_equal(np.sort(w), np.sort(w[p])))
    man = dict(source=str(SRC_NPZ.relative_to(ROOT)).replace("\\", "/"), source_sha256=src_sha,
               source_manifest_sha256=src_man["npz_sha256"], rows=n, fields=NAMES, order="stable sort by (MMSI, "
               "BaseDateTime); ties keep file order", perm=str(PERM.relative_to(ROOT)).replace("\\", "/"),
               perm_sha256=hashlib.sha256(PERM.read_bytes()).hexdigest(), chunk_rows=CHUNK,
               files=[dict(file=f"c{i:03d}", rows=int(min(n, (i + 1) * CHUNK) - i * CHUNK))
                      for i in range((n + CHUNK - 1) // CHUNK)],
               checks=dict(perm_bijection=bijection, keys_nondecreasing=keys_sorted, ties=int(ties.sum()),
                           ties_stable=stable, column_multiset_equal=multiset,
                           identity_fraction=float(np.mean(p == np.arange(n)))),
               derived_on=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    man["ok"] = bool(bijection and keys_sorted and stable and all(multiset.values()))
    (DER / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps(man, indent=1))
    if not man["ok"]:
        raise SystemExit("AIS sorted derive checks FAILED")


def files(split="day1"):
    if split != "day1":
        raise ValueError(split)
    man = json.loads((DER / "MANIFEST.json").read_text(encoding="utf-8"))
    return [f["file"] for f in man["files"]]


def load(split, fid):
    if split != "day1":
        raise ValueError(split)
    d = _source()
    if "p" not in _cache:
        _cache["p"] = np.load(PERM)
    i = int(fid[1:])
    idx = _cache["p"][i * CHUNK:(i + 1) * CHUNK]
    return Table([np.ascontiguousarray(d[k][idx]) for k in NAMES], list(NAMES), None)


if __name__ == "__main__":
    derive()
