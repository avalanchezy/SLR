"""B8 (PROTOCOL 3.2): Corra-style MANUAL relations on D6 (NYC TLC HVFHV 2023-04) only. Re-implementation.

Corra (Liu, Stoian, van Renen, Kipf; CloudDB@VLDB 2024, arXiv 2403.17229) has no public code. It compresses a column
through a relation to other columns that a person specifies by hand: date-difference ("non-hierarchical") encoding,
and multi-column additive relations whose non-conforming rows go to an outlier area. This file re-implements that
idea for the D6 record (adapters/tlc.py, 16 numeric fields). It is labelled a re-implementation in every table.

Relations, declared from the TLC HVFHV data dictionary (field meanings), not searched by an algorithm:
  R1  additive time identity ("trip_time = total time in seconds for passenger trip"):
        dropoff_datetime = pickup_datetime + 10^6 * trip_time            (timestamps in microseconds as stored)
      dropoff_datetime is not stored; rows where the identity fails go to the outlier area as
      (row index, exact int64 residual dropoff - prediction).
  R2  date-difference encoding against the request time (Corra's non-hierarchical diff; lossless by wrap arithmetic):
        pickup_datetime   -> pickup_datetime - request_datetime
        on_scene_datetime -> on_scene_datetime - request_datetime, nulls (INT64_MIN, adapters/tlc.py) kept as
                             INT64_MIN; a non-null row whose difference equals INT64_MIN goes to the outlier area
                             (row index, true value).
  R3  additive money identities in integer cents (target = sum of other money columns):
      the data dictionary defines no money column as a sum of others (HVFHV has no total_amount column, unlike the
      yellow-taxi schema Corra used). `--inspect` enumerates every candidate target = sum of 1..4 other money columns
      in cents (8 targets x 98 parent sets = 784 candidates) and counts the rows where it holds bitwise. Rows where
      target and parents are all zero satisfy every such candidate trivially, so the adoption rule counts only rows
      with a non-zero target: a candidate is adopted if it holds on at least ADOPT_MIN = 50% of the rows of the month
      whose target is non-zero. ADDITIVE (the hand-declared list, empty) must equal the 'adopted' list of the inspect
      json: `--inspect` exits non-zero if they differ, and the B8 run reads <out>/b8_corra_inspect.json first and
      refuses to run if it is missing, does not cover the whole dataset (all files, no row limit) or disagrees with
      ADDITIVE. The json's path, sha256 and adopted list are copied into every output row (_r3_adoption).
      Evidence: results/tlc/all/baselines/b8_corra_inspect.json (whole month, written by `--inspect`). Smoke evidence
      in the repo (first 100k rows of c000 and c018): work/smoke/tlc/b8_v2/b8_corra_inspect.json, best candidate
      tips=tolls+bcf+congestion_surcharge+airport_fee at 0.43% of non-zero-target rows, adopted = [].
      The mechanism (prediction = float64(sum of rint(100*parent)) / 100, exact when the f64 words match, otherwise
      the raw target word goes to the outlier area) is implemented and smoke-tested with --additive (smoke only).
  R1 hold rate and residual histogram: the same inspect json (r1_hold_frac, r1_outliers, r1_residual_counts); smoke
  slices: 98.83% hold, all 2,349 failing rows have residual -10^6 us (-1 s). R1 is kept whatever its hold rate (it is
  the data-dictionary definition; failures cost outlier bytes, never exactness). These rates are measured on held-out
  D6 itself (D6 has no DESIGN split). Only this baseline uses them; nothing in SLR is tuned on D6.

Everything else, including the R1/R2 residual columns, is coded by B1 type-split zstd-9: columns grouped by width
(1, 2, 4, 8 bytes), each column byte-shuffled, concatenated within the group in record order, zstd level 9.
Outlier areas: indices as delta + LEB128 varint, zstd-9; values byte-shuffled, zstd-9.
Archive = b"B8C1" + uvarint(n) + uvarint(F) + dtype codes + relation flags + additive spec + every section with a
uvarint length + the frame table (bench/common_frames.py; D6 has none, 0 bytes). The size key charges len(archive).

Exactness: bench/fresh_verify.two_pool: encode in Pool #1, decode in a fresh Pool #2 and compare every field bitwise
(and dtype) with registry.load('tlc', 'all', fid).

Output: results/tlc/all/baselines/b8_corra.jsonl, one row per file:
  {file, n, b8_corra_manual, b8_corra_manual_exact, relations, _r1_outliers, _r1_hold_frac, _on_scene_outliers,
   _sec_bytes{...}, _b1_typesplit_zstd9 (informational: the same back-end with no relations), _encode_s,
   _r3_adoption{path, sha256, full_dataset, n, adopted, best_share_nonzero_target}}
  b8_corra_manual is the only method key (complete file). Exit status is non-zero if any file fails or is not exact.

Order: python -B bench/baselines_b8_corra.py --inspect [--workers 4] [--out DIR]   (writes b8_corra_inspect.json)
  then python -B bench/baselines_b8_corra.py [--workers 4] [--out DIR] [--keep] [--inspect-json PATH]
Smoke only (require --out): --rows N (first N rows of each file; env B8_ROWS), --files c000,c018,
  --additive "tips=tolls+bcf" (forces an identity and skips the adoption check).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "adapters"))
sys.path.insert(0, str(ROOT / "bench"))

KEY = "b8_corra_manual"
DATASET, SPLIT = "tlc", "all"
MAGIC = b"B8C1"
NULL_I8 = np.iinfo(np.int64).min
US_PER_S = 10 ** 6
MONEY = ["base_passenger_fare", "tolls", "bcf", "sales_tax", "congestion_surcharge", "airport_fee", "tips", "driver_pay"]
ADOPT_MIN = 0.5
ADDITIVE: list = []      # declared cent identities [(target, [parents])]; must equal the inspect json's 'adopted'
INSPECT_JSON = "b8_corra_inspect.json"
DT_CODES = ["|u1", "|i1", "<u2", "<i2", "<u4", "<i4", "<u8", "<i8", "<f4", "<f8"]
_Z9 = zstd.ZstdCompressor(level=9)


# ------------------------------------------------------------------ helpers
def _uvarint(x: int) -> bytes:
    out = bytearray()
    while True:
        b = x & 0x7F
        x >>= 7
        if x:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _rd(buf, pos):
    x = s = 0
    while True:
        b = buf[pos]
        pos += 1
        x |= (b & 0x7F) << s
        if not b & 0x80:
            return x, pos
        s += 7


def _varints(a: np.ndarray) -> bytes:
    """LEB128 of a non-negative uint64 array (vectorised)."""
    a = np.asarray(a, dtype=np.uint64)
    if a.size == 0:
        return b""
    nb = np.ones(a.size, np.int64)
    for k in range(1, 10):
        nb += (a >= np.uint64(1) << np.uint64(7 * k)).astype(np.int64)
    out = np.zeros(int(nb.sum()), np.uint8)
    start = np.concatenate([[0], np.cumsum(nb)[:-1]])
    for k in range(10):
        m = nb > k
        if not m.any():
            break
        byte = ((a[m] >> np.uint64(7 * k)) & np.uint64(0x7F)).astype(np.uint8)
        byte |= np.where(nb[m] > k + 1, 0x80, 0).astype(np.uint8)
        out[start[m] + k] = byte
    return out.tobytes()


def _unvarints(raw: bytes, count: int) -> np.ndarray:
    b = np.frombuffer(raw, np.uint8)
    ends = np.flatnonzero(b < 0x80)
    assert ends.size == count
    starts = np.concatenate([[0], ends[:-1] + 1])
    out = np.zeros(count, np.uint64)
    for k in range(10):
        idx = starts + k
        m = idx <= ends
        if not m.any():
            break
        out[m] |= (b[idx[m]] & np.uint8(0x7F)).astype(np.uint64) << np.uint64(7 * k)
    return out


def shuf(a: np.ndarray) -> bytes:
    a = np.ascontiguousarray(a)
    if a.dtype.itemsize == 1:
        return a.tobytes()
    return a.view(np.uint8).reshape(-1, a.dtype.itemsize).T.copy().tobytes()


def unshuf(raw: bytes, dtype, n: int) -> np.ndarray:
    dtype = np.dtype(dtype)
    if dtype.itemsize == 1:
        return np.frombuffer(raw, dtype, count=n).copy()
    b = np.frombuffer(raw, np.uint8, count=n * dtype.itemsize).reshape(dtype.itemsize, n)
    return np.ascontiguousarray(b.T).view(dtype).reshape(n).copy()


def typesplit_sections(cols):
    """B1 type-split zstd-9: per width group, shuffled columns concatenated in order, one zstd-9 frame."""
    secs = []
    for w in (1, 2, 4, 8):
        g = [c for c in cols if c.dtype.itemsize == w]
        secs.append(_Z9.compress(b"".join(shuf(c) for c in g)) if g else b"")
    return secs


def typesplit_decode(secs, dtypes, n):
    out = [None] * len(dtypes)
    for gi, w in enumerate((1, 2, 4, 8)):
        idx = [i for i, d in enumerate(dtypes) if np.dtype(d).itemsize == w]
        if not idx:
            continue
        raw = zstd.ZstdDecompressor().decompress(secs[gi])
        assert len(raw) == n * w * len(idx)
        for j, i in enumerate(idx):
            out[i] = unshuf(raw[j * n * w:(j + 1) * n * w], dtypes[i], n)
    return out


def _outlier_area(idx: np.ndarray, vals: np.ndarray) -> bytes:
    idx = np.asarray(idx, np.int64)
    d = np.diff(np.concatenate([[0], idx])).astype(np.uint64) if idx.size else np.zeros(0, np.uint64)
    bi = _Z9.compress(_varints(d)) if idx.size else b""
    bv = _Z9.compress(shuf(np.ascontiguousarray(vals))) if idx.size else b""
    return _uvarint(int(idx.size)) + _uvarint(len(bi)) + bi + _uvarint(len(bv)) + bv


def _read_outlier_area(buf, pos, dtype):
    cnt, pos = _rd(buf, pos)
    li, pos = _rd(buf, pos)
    bi = buf[pos:pos + li]
    pos += li
    lv, pos = _rd(buf, pos)
    bv = buf[pos:pos + lv]
    pos += lv
    if cnt == 0:
        return np.zeros(0, np.int64), np.zeros(0, dtype), pos
    d = _unvarints(zstd.ZstdDecompressor().decompress(bi), cnt).astype(np.int64)
    idx = np.cumsum(d)
    vals = unshuf(zstd.ZstdDecompressor().decompress(bv), dtype, cnt)
    return idx, vals, pos


def _cents_pred(parents):
    s = np.zeros(parents[0].size, np.int64)
    for p in parents:
        s += np.rint(p * 100.0).astype(np.int64)
    return s.astype(np.float64) / 100.0


def _additive_spec():
    env = os.environ.get("B8_ADDITIVE", "")
    if not env:
        return list(ADDITIVE)
    spec = []
    for item in env.split(";"):
        tg, ps = item.split("=")
        spec.append((tg.strip(), [p.strip() for p in ps.split("+")]))
    return spec


def _load(fid):
    import registry
    t = registry.load(DATASET, SPLIT, fid)
    rows = int(os.environ.get("B8_ROWS", "0") or 0)
    if rows:
        from slr.codec import Table
        t = Table([np.ascontiguousarray(c[:rows]) for c in t.cols], list(t.names), None)
    return t


# ------------------------------------------------------------------ codec
def encode(t, additive=None):
    from common_frames import frames_blob
    additive = _additive_spec() if additive is None else additive
    names = list(t.names)
    ix = {k: i for i, k in enumerate(names)}
    col = {k: np.ascontiguousarray(c) for k, c in zip(names, t.cols)}
    n = t.n
    info = {}
    # R1: dropoff = pickup + 1e6 * trip_time  (int64 wrap arithmetic)
    with np.errstate(over="ignore"):
        pred1 = col["pickup_datetime"] + col["trip_time"] * np.int64(US_PER_S)
        r1 = col["dropoff_datetime"] - pred1
    o1 = np.flatnonzero(r1 != 0)
    info["_r1_outliers"] = int(o1.size)
    info["_r1_hold_frac"] = float(1 - o1.size / max(n, 1))
    # R2: date differences against request_datetime
    req = col["request_datetime"]
    with np.errstate(over="ignore"):
        d_pu = col["pickup_datetime"] - req
        on = col["on_scene_datetime"]
        nonnull = on != NULL_I8
        d_on = np.where(nonnull, on - req, NULL_I8)
    o2 = np.flatnonzero(nonnull & (d_on == NULL_I8))
    d_on[o2] = 0
    info["_on_scene_outliers"] = int(o2.size)
    # R3: additive cent identities (targets must not be parents of another identity)
    targets = [tg for tg, _ in additive]
    assert not set(targets) & {p for _, ps in additive for p in ps}, "chained additive identities"
    add_areas = []
    for tg, ps in additive:
        pred = _cents_pred([col[p] for p in ps])
        bad = np.flatnonzero(pred.view(np.uint64) != col[tg].view(np.uint64))
        info[f"_add_{tg}_outliers"] = int(bad.size)
        add_areas.append(_outlier_area(bad, col[tg].view(np.uint64)[bad]))
    # residual record: dropoff and additive targets removed, pickup/on_scene replaced by differences
    stored, stored_names = [], []
    for k in names:
        if k == "dropoff_datetime" or k in targets:
            continue
        stored.append(d_pu if k == "pickup_datetime" else d_on if k == "on_scene_datetime" else col[k])
        stored_names.append(k)
    secs = typesplit_sections(stored)
    head = MAGIC + _uvarint(n) + _uvarint(len(names)) + bytes(DT_CODES.index(c.dtype.str) for c in t.cols)
    head += bytes([0b111])                       # R1, R2-pickup, R2-on_scene on
    head += _uvarint(len(additive))
    for tg, ps in additive:
        head += bytes([ix[tg], len(ps)]) + bytes(ix[p] for p in ps)
    body = b"".join(_uvarint(len(s)) + s for s in secs)
    area1, area2 = _outlier_area(o1, r1[o1]), _outlier_area(o2, on[o2])
    body += area1 + area2 + b"".join(add_areas)
    fb = frames_blob(t.frames)
    body += _uvarint(len(fb)) + fb
    buf = head + body
    info["_sec_bytes"] = dict(header=len(head), **{f"typesplit_w{w}": len(s) for w, s in zip((1, 2, 4, 8), secs)},
                              r1_outliers=len(area1), on_scene_outliers=len(area2),
                              additive_outliers=sum(len(x) for x in add_areas), frames=len(fb),
                              lengths=len(body) - sum(len(s) for s in secs) - len(area1) - len(area2)
                              - sum(len(x) for x in add_areas) - len(fb))
    info["relations"] = (["R1 dropoff_datetime = pickup_datetime + 1e6*trip_time (outliers)",
                          "R2 pickup_datetime - request_datetime", "R2 on_scene_datetime - request_datetime"]
                         + [f"R3 {tg} = {'+'.join(ps)} [cents] (outliers)" for tg, ps in additive])
    return buf, info


def decode(buf: bytes, names):
    from common_frames import frames_decode
    assert buf[:4] == MAGIC
    n, pos = _rd(buf, 4)
    F, pos = _rd(buf, pos)
    dts = [np.dtype(DT_CODES[b]) for b in buf[pos:pos + F]]
    pos += F
    assert buf[pos] == 0b111
    pos += 1
    na, pos = _rd(buf, pos)
    additive = []
    for _ in range(na):
        tg, k = buf[pos], buf[pos + 1]
        additive.append((tg, list(buf[pos + 2:pos + 2 + k])))
        pos += 2 + k
    ix = {k: i for i, k in enumerate(names)}
    targets = {tg for tg, _ in additive}
    stored_idx = [i for i in range(F) if i != ix["dropoff_datetime"] and i not in targets]
    secs = []
    for _ in range(4):
        L, pos = _rd(buf, pos)
        secs.append(buf[pos:pos + L])
        pos += L
    vals = typesplit_decode(secs, [dts[i] for i in stored_idx], n)
    out = [None] * F
    for i, v in zip(stored_idx, vals):
        out[i] = v
    o1, r1, pos = _read_outlier_area(buf, pos, np.int64)
    o2, v2, pos = _read_outlier_area(buf, pos, np.int64)
    req = out[ix["request_datetime"]]
    with np.errstate(over="ignore"):
        pu = out[ix["pickup_datetime"]] + req
        d_on = out[ix["on_scene_datetime"]]
        on = np.where(d_on == NULL_I8, NULL_I8, d_on + req)
        on[o2] = v2
        do = pu + out[ix["trip_time"]] * np.int64(US_PER_S)
        do[o1] += r1
    out[ix["pickup_datetime"]], out[ix["on_scene_datetime"]], out[ix["dropoff_datetime"]] = pu, on, do
    for tg, ps in additive:
        ob, vb, pos = _read_outlier_area(buf, pos, np.uint64)
        pred = _cents_pred([out[p] for p in ps])
        w = pred.view(np.uint64).copy()
        w[ob] = vb
        out[tg] = w.view(np.float64)
    L, pos = _rd(buf, pos)
    frames = frames_decode(buf[pos:pos + L])
    pos += L
    assert pos == len(buf), "trailing bytes"
    return [np.ascontiguousarray(c.astype(d, copy=False)) for c, d in zip(out, dts)], frames


# ------------------------------------------------------------------ two_pool jobs
def enc_job(ds, split, fid, blobdir: Path):
    t = _load(fid)
    t0 = time.perf_counter()
    buf, info = encode(t)
    enc_s = time.perf_counter() - t0
    (blobdir / f"{KEY}.b8c").write_bytes(buf)
    ref = sum(len(s) for s in typesplit_sections(t.cols))   # same back-end, no relations (informational)
    return dict(sizes={KEY: len(buf)}, extra=dict(n=t.n, _raw_bytes=t.bytes_raw(), _encode_s=round(enc_s, 3),
                                                   _b1_typesplit_zstd9=ref, **info))


def dec_job(ds, split, fid, blobdir: Path):
    src = _load(fid)
    cols, frames = decode((blobdir / f"{KEY}.b8c").read_bytes(), list(src.names))
    ok = len(cols) == src.F and frames is None and src.frames is None
    ok = ok and all(a.dtype == b.dtype and a.size == b.size and a.tobytes() == b.tobytes()
                    for a, b in zip(cols, src.cols))
    return {KEY: bool(ok)}


# ------------------------------------------------------------------ inspection (R1 / R3 hold rates)
def _inspect_file(fid):
    t = _load(fid)
    c = dict(zip(t.names, t.cols))
    cents = {m: np.rint(c[m] * 100.0).astype(np.int64) for m in MONEY}
    exact = {m: int((cents[m].astype(np.float64) / 100.0 == c[m]).sum()) for m in MONEY}
    with np.errstate(over="ignore"):
        r1 = c["dropoff_datetime"] - (c["pickup_datetime"] + c["trip_time"] * np.int64(US_PER_S))
    u, cnt = np.unique(r1[r1 != 0], return_counts=True)
    cand, cand_nz = {}, {}
    nz = {m: c[m] != 0 for m in MONEY}
    for tg in MONEY:
        others = [m for m in MONEY if m != tg]
        for k in range(1, 5):
            for S in itertools.combinations(others, k):
                pred = _cents_pred([c[p] for p in S])
                hold = pred.view(np.uint64) == c[tg].view(np.uint64)
                cand[f"{tg}={'+'.join(S)}"] = int(hold.sum())
                cand_nz[f"{tg}={'+'.join(S)}"] = int((hold & nz[tg]).sum())
    return dict(file=fid, n=t.n, r1_hold=int((r1 == 0).sum()),
                r1_residuals={str(int(a)): int(b) for a, b in zip(u, cnt)}, cent_exact=exact,
                nonzero={m: int(nz[m].sum()) for m in MONEY}, additive=cand, additive_nonzero=cand_nz)


def _canon(tg, ps) -> str:
    """Canonical identity string, the same form inspect() uses: parents in MONEY order."""
    return f"{tg}={'+'.join(sorted(ps, key=MONEY.index))}"


def _sha256(p: Path) -> str:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check_adoption(path: Path, full_run: bool) -> dict:
    """Enforce the pre-declared R3 rule: the adopted list in the inspect json must equal ADDITIVE.
    A full run additionally requires that the inspection covered the whole dataset (all files, no row limit)."""
    if not path.exists():
        raise SystemExit(f"B8: {path} missing; run `baselines_b8_corra.py --inspect` first (R3 adoption rule)")
    res = json.loads(path.read_text(encoding="utf-8"))
    if full_run and not res.get("full_dataset"):
        raise SystemExit(f"B8: {path} does not cover the whole dataset (files={res.get('files')}, "
                         f"rows_limit={res.get('rows_limit')}); rerun --inspect without --rows/--files")
    adopted = sorted(res.get("adopted", []))
    declared = sorted(_canon(tg, ps) for tg, ps in ADDITIVE)
    if adopted != declared:
        raise SystemExit(f"B8: R3 adoption rule (ADOPT_MIN={ADOPT_MIN}) gives {adopted} in {path}, but ADDITIVE = "
                         f"{declared}. Corra relations are declared by hand: update ADDITIVE and rerun.")
    if res.get("adopt_min") != ADOPT_MIN:
        raise SystemExit(f"B8: {path} used adopt_min={res.get('adopt_min')} != ADOPT_MIN={ADOPT_MIN}")
    ref = dict(path=str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path).replace("\\", "/"),
               sha256=_sha256(path), full_dataset=bool(res.get("full_dataset")), n=res.get("n"),
               adopted=adopted, best_share_nonzero_target=(res["additive_best"][0]["hold_share_of_nonzero_target_rows"]
                                                           if res.get("additive_best") else None))
    print(f"R3 adoption check OK: adopted={adopted} (best share {ref['best_share_nonzero_target']}) from {ref['path']}")
    return ref


def inspect(files, workers, out, full_dataset):
    with Pool(workers) as p:
        rows = p.map(_inspect_file, files)
    N = sum(r["n"] for r in rows)
    agg, agg_nz, nzc = {}, {}, {m: sum(r["nonzero"][m] for r in rows) for m in MONEY}
    for r in rows:
        for k, v in r["additive"].items():
            agg[k] = agg.get(k, 0) + v
            agg_nz[k] = agg_nz.get(k, 0) + r["additive_nonzero"][k]
    share = {k: agg_nz[k] / max(nzc[k.split("=")[0]], 1) for k in agg}      # share of non-zero-target rows
    best = sorted(agg.items(), key=lambda kv: (-share[kv[0]], -kv[1]))[:20]
    r1res = {}
    for r in rows:
        for k, v in r["r1_residuals"].items():
            r1res[k] = r1res.get(k, 0) + v
    res = dict(files=len(rows), file_list=[r["file"] for r in rows], rows_limit=int(os.environ.get("B8_ROWS", "0") or 0),
               full_dataset=bool(full_dataset), n=N, r1_hold_frac=sum(r["r1_hold"] for r in rows) / N,
               r1_outliers=sum(r["n"] - r["r1_hold"] for r in rows),
               r1_residual_counts=dict(sorted(r1res.items(), key=lambda kv: -kv[1])[:20]),
               money_cent_exact_frac={m: sum(r["cent_exact"][m] for r in rows) / N for m in MONEY},
               money_nonzero_frac={m: nzc[m] / N for m in MONEY},
               additive_candidates=len(agg), adopt_min=ADOPT_MIN,
               adopt_rule="hold share among rows with a non-zero target >= adopt_min",
               additive_best=[dict(identity=k, hold_frac_all_rows=v / N, hold_rows_nonzero_target=agg_nz[k],
                                   hold_share_of_nonzero_target_rows=share[k]) for k, v in best],
               adopted=sorted(k for k in agg if share[k] >= ADOPT_MIN),
               declared_additive=sorted(_canon(tg, ps) for tg, ps in ADDITIVE))
    out.mkdir(parents=True, exist_ok=True)
    dst = out / INSPECT_JSON
    dst.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("files", "rows_limit", "full_dataset", "n", "r1_hold_frac", "r1_outliers",
                                          "adopted", "declared_additive")}, indent=1))
    print("R1 residuals (us -> rows):", dict(list(res["r1_residual_counts"].items())[:5]))
    print("best additive:", res["additive_best"][:3])
    if res["adopted"] != res["declared_additive"]:
        raise SystemExit(f"B8 inspect: adopted {res['adopted']} != declared ADDITIVE {res['declared_additive']} "
                         f"({dst}); update ADDITIVE by hand before the B8 run")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--files", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--rows", type=int, default=0, help="smoke only: first N rows of each file")
    ap.add_argument("--additive", default="", help='smoke only: e.g. "tips=tolls+bcf;sales_tax=bcf"')
    ap.add_argument("--inspect-json", default="", help=f"R3 adoption evidence (default <out>/{INSPECT_JSON})")
    a = ap.parse_args()
    out = Path(a.out) if a.out else ROOT / "results" / DATASET / SPLIT / "baselines"
    if (a.rows or a.additive or a.files) and not a.out:
        raise SystemExit("--rows / --files / --additive are smoke options: give --out (never write them into results/)")
    if a.rows:
        os.environ["B8_ROWS"] = str(a.rows)          # inherited by the spawned pool processes
    if a.additive:
        os.environ["B8_ADDITIVE"] = a.additive
    import registry
    all_files = registry.list_files(DATASET, SPLIT)
    files = list(all_files)
    if a.files:
        want = set(a.files.split(","))
        missing = want - set(all_files)
        if missing:
            raise SystemExit(f"unknown files: {sorted(missing)}")
        files = [f for f in files if f in want]
    full_run = not a.rows and files == list(all_files)
    if a.inspect:
        inspect(files, a.workers, out, full_dataset=full_run)
        return
    if a.additive:
        print("SMOKE: --additive overrides the R3 adoption rule (no adoption check)")
        ref = dict(smoke_forced_additive=a.additive)
    else:
        ref = check_adoption(Path(a.inspect_json) if a.inspect_json else out / INSPECT_JSON, full_run)
    from fresh_verify import two_pool
    jobs = [(DATASET, SPLIT, f) for f in files]
    rows = two_pool(jobs, enc_job, dec_job, workers=a.workers, blob_root=str(out / "_blobs_b8"), keep=a.keep)
    out.mkdir(parents=True, exist_ok=True)
    res = [rows[f] for f in sorted(rows)]
    for r in res:
        r["_r3_adoption"] = ref
    with (out / "b8_corra.jsonl").open("w", encoding="utf-8") as f:
        for r in res:
            f.write(json.dumps(r) + "\n")
    ok = [r for r in res if r.get(f"{KEY}_exact") is True and "decode_error" not in r]
    bad = [r["file"] for r in res if r not in ok] + sorted(set(files) - {r["file"] for r in res})
    if bad:
        print("NOT EXACT / FAILED / MISSING:", ", ".join(bad))
    N = sum(r.get("n", 0) for r in ok)
    B = sum(r[KEY] for r in ok)
    R = sum(r["_b1_typesplit_zstd9"] for r in ok)
    print(f"files {len(res)} exact {len(ok)}/{len(res)} n={N} {KEY}={B} B/rec={B / max(N, 1):.4f} "
          f"(B1 type-split zstd-9 same files {R / max(N, 1):.4f} B/rec)")
    if not a.keep:
        import shutil
        shutil.rmtree(out / "_blobs_b8", ignore_errors=True)
    if bad:
        raise SystemExit("B8 Corra: not every file is exact (see the jsonl)")


if __name__ == "__main__":
    main()
