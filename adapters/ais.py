"""NOAA AIS adapter (D5, held-out control). Record (PROTOCOL 2): MMSI u32, BaseDateTime int64 seconds,
LAT, LON, SOG, COG, Heading, Length, Width, Draft as f64 (empty -> NaN), file order.
The day is cut into chunks of 2^20 rows (files 'c000'...), identically for every method.

derive(): parses the CSV once with correctly rounded float parsing (pandas round_trip) and stores
data_derived/ais/<day>.npz plus a MANIFEST with the source sha256.
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from slr.codec import Table  # noqa: E402

SRC = ROOT / "data" / "public" / "ais_noaa_2023_01_01" / "AIS_2023_01_01.zip"
DER = ROOT / "data_derived" / "ais"
FLOATS = ["LAT", "LON", "SOG", "COG", "Heading", "Length", "Width", "Draft"]
CHUNK = 1 << 20
_cache = {}


def derive():
    import pandas as pd
    DER.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(SRC) as z:
        name = z.namelist()[0]
        with z.open(name) as f:
            df = pd.read_csv(f, usecols=["MMSI", "BaseDateTime"] + FLOATS, float_precision="round_trip",
                             dtype={k: "float64" for k in FLOATS} | {"MMSI": "int64", "BaseDateTime": "str"})
    t = pd.to_datetime(df["BaseDateTime"], format="%Y-%m-%dT%H:%M:%S")
    secs = (t.astype("int64") // 10**9).to_numpy().astype("<i8")
    out = {"MMSI": df["MMSI"].to_numpy().astype("<u4"), "BaseDateTime": secs}
    for k in FLOATS:
        out[k] = df[k].to_numpy().astype("<f8")
    assert (df["MMSI"].to_numpy() == out["MMSI"].astype(np.int64)).all()
    dst = DER / "AIS_2023_01_01.npz"
    np.savez(dst, **out)
    man = dict(source=str(SRC), source_sha256=hashlib.sha256(SRC.read_bytes()).hexdigest(), rows=int(len(secs)),
               npz_sha256=hashlib.sha256(dst.read_bytes()).hexdigest(), chunk_rows=CHUNK,
               nan_counts={k: int(np.isnan(out[k]).sum()) for k in FLOATS})
    (DER / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps(man, indent=1))


def _day():
    if "d" not in _cache:
        z = np.load(DER / "AIS_2023_01_01.npz")
        _cache["d"] = {k: z[k] for k in z.files}
    return _cache["d"]


def files(split="day1"):
    n = int(json.loads((DER / "MANIFEST.json").read_text())["rows"])
    return [f"c{i:03d}" for i in range((n + CHUNK - 1) // CHUNK)]


def load(split, fid):
    d = _day()
    i = int(fid[1:])
    sl = slice(i * CHUNK, (i + 1) * CHUNK)
    names = ["MMSI", "BaseDateTime"] + FLOATS
    return Table([np.ascontiguousarray(d[k][sl]) for k in names], names, None)


if __name__ == "__main__":
    derive()
