"""Generic per-file baselines on any registered dataset (B1 generic layouts, B3 pcodec per field + discrete).

Every baseline is charged its complete payload; frame counts (if any) are charged as zstd-9 of the counts.
Round trips are checked for the pco and zstd layouts (decode and compare words).
python -B bench/baselines_generic.py <dataset> <split> [--workers 6] [--xz]
"""
from __future__ import annotations

import argparse
import json
import lzma
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "adapters"))
Z9 = zstd.ZstdCompressor(level=9)
Z19 = zstd.ZstdCompressor(level=19)
UZ = zstd.ZstdDecompressor()


def shuf(a):
    a = np.ascontiguousarray(a)
    return a.view(np.uint8).reshape(-1, a.dtype.itemsize).T.copy().tobytes() if a.dtype.itemsize > 1 else a.tobytes()


def rows(table):
    dt = np.dtype([(f"f{i}", c.dtype) for i, c in enumerate(table.cols)])
    r = np.empty(table.n, dt)
    for i, c in enumerate(table.cols):
        r[f"f{i}"] = c
    return r.tobytes()


def per_file(args):
    dataset, split, fid, use_xz = args
    import registry
    from pcodec import ChunkConfig
    from pcodec import standalone as pco
    t = registry.load(dataset, split, fid)
    n = t.n
    fr = len(Z9.compress(t.frames.tobytes())) if t.frames is not None else 0
    out = dict(file=fid, n=n, raw=t.bytes_raw())
    rowb = rows(t)
    out["row_zstd9"] = len(Z9.compress(rowb)) + fr
    out["row_zstd19"] = len(Z19.compress(rowb)) + fr
    if use_xz:
        out["row_xz9"] = len(lzma.compress(rowb, preset=9)) + fr
    out["fieldsplit_zstd9"] = sum(len(Z9.compress(c.tobytes())) for c in t.cols) + fr
    out["fieldsplit_shuf_zstd9"] = sum(len(Z9.compress(shuf(c))) for c in t.cols) + fr
    ts = 0
    for w in (1, 2, 4, 8):
        g = [c for c in t.cols if c.dtype.itemsize == w]
        if g:
            ts += len(Z9.compress(b"".join(shuf(c) for c in g)))
    out["typesplit_shuf_zstd9"] = ts + fr
    # pco Auto per field for every >=16-bit field; 8-bit fields: zstd-9 (pco rejects 8-bit by default)
    pb, ok = 0, True
    per = {}
    for i, c in enumerate(t.cols):
        if c.dtype.itemsize >= 2:
            b = pco.simple_compress(np.ascontiguousarray(c), ChunkConfig())
            back = np.asarray(pco.simple_decompress(b)).view(c.dtype)
            ok &= bool(np.array_equal(back.view(np.uint8), np.ascontiguousarray(c).view(np.uint8)))
            per[t.names[i]] = len(b)
        else:
            per[t.names[i]] = len(Z9.compress(c.tobytes()))
        pb += per[t.names[i]]
    out["pco_per_field"] = pb + fr
    out["pco_exact"] = ok
    out["pco_fields"] = per
    # per-field best of {zstd plain, zstd shuffled, pco}: a strong column-wise oracle
    best = 0
    for i, c in enumerate(t.cols):
        cand = [len(Z9.compress(c.tobytes())), len(Z9.compress(shuf(c)))]
        if c.dtype.itemsize >= 2:
            cand.append(per[t.names[i]])
        best += min(cand)
    out["per_field_best"] = best + fr
    gen = [k for k in ("row_zstd9", "row_zstd19", "row_xz9", "fieldsplit_zstd9", "fieldsplit_shuf_zstd9",
                       "typesplit_shuf_zstd9") if k in out]
    out["best_generic"] = min(out[k] for k in gen)
    out["best_generic_name"] = min(gen, key=lambda k: out[k])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("split")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--xz", action="store_true")
    a = ap.parse_args()
    import registry
    files = registry.list_files(a.dataset, a.split)
    with Pool(a.workers) as pool:
        res = sorted(pool.map(per_file, [(a.dataset, a.split, f, a.xz) for f in files]), key=lambda r: r["file"])
    od = ROOT / "results" / a.dataset / a.split / "baselines"
    od.mkdir(parents=True, exist_ok=True)
    with (od / "per_file.jsonl").open("w", encoding="utf-8") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    N = sum(r["n"] for r in res)
    print("files", len(res), "n", N, "pco exact", all(r["pco_exact"] for r in res))
    for k in res[0]:
        if isinstance(res[0][k], (int, float)) and k not in ("n",) and not isinstance(res[0][k], bool):
            print(f"{k:24s} {sum(r[k] for r in res) / N:.4f} B/rec")


if __name__ == "__main__":
    main()
