"""Export tables through the adapters to the .slrt format read by the C++ encoder (cpp/src/slr_encode.cpp).

.slrt: "SLRT" u32 version(1) | u64 n | u32 F | per field: u8 dtype code (slr.util.dt_code), u32 name length, UTF-8 name
       | u8 has_frames [u64 nframes, nframes x i64] | per field: n x itemsize little-endian bytes.
The columns are exactly the words the Python encoder sees (registry.load), so archives can be compared byte for byte.

usage: python -B bench/export_tables.py DATASET SPLIT OUTDIR [--files a,b] [--limit K]
"""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "adapters"), str(ROOT / "bench")]

import registry  # noqa: E402
from slr.util import dt_code  # noqa: E402


def write_slrt(table, path: Path):
    n, F = table.n, table.F
    with open(path, "wb") as f:
        f.write(b"SLRT" + struct.pack("<IQI", 1, n, F))
        for c, nm in zip(table.cols, table.names):
            b = nm.encode()
            f.write(struct.pack("<BI", dt_code(c.dtype), len(b)) + b)
        if table.frames is None:
            f.write(b"\x00")
        else:
            fr = np.asarray(table.frames).astype("<i8")
            f.write(b"\x01" + struct.pack("<Q", fr.size) + fr.tobytes())
        for c in table.cols:
            f.write(np.ascontiguousarray(c.astype(c.dtype.newbyteorder("<"), copy=False)).tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("split")
    ap.add_argument("outdir")
    ap.add_argument("--files", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    files = registry.list_files(a.dataset, a.split)
    if a.files:
        want = a.files.split(",")
        files = [f for f in files if f in want]
    if a.limit:
        files = files[: a.limit]
    od = Path(a.outdir)
    od.mkdir(parents=True, exist_ok=True)
    for fid in files:
        t = registry.load(a.dataset, a.split, fid)
        write_slrt(t, od / f"{fid}.slrt")
        print(fid, t.n, t.F, flush=True)


if __name__ == "__main__":
    main()
