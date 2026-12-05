"""FCBench subsets (D8): CONTROL single-column sets and the HELD-OUT multi-column test.

Source: the official FCBench release (Chen et al., PVLDB 17(7), 2024; github.com/hipdac-lab/FCBench README),
one Google Drive file per dataset, fetched with gdown. Every file is a headerless little-endian binary dump.
Record definition = as stored by FCBench (paper Table 3); FCBench stores no field names, so fields are named
by stored position:

  split    dataset      stored file         dtype  stored shape        F   field names
  control  citytemp     citytemp_f32        f32    2,906,326           1   value
  control  ts-gas       ts_gas_f32          f32    76,863,200          1   value  (20 stored blocks, see below)
  control  hurricane    h3d_temp_f32        f32    100x500x500 (C)     1   value (flattened in stored order)
  multi    solar-wind   solar_wind_f32      f32    7,571,081 x 14      14  c00..c13
  multi    phone-gyro   phone_gyro_f64      f64    13,932,632 x 3      3   c00..c02
  multi    wesad-chest  wesad_chest_f64     f64    4,255,300 x 8       8   c00..c07

2-D files are row-major (records x fields): checked by `derive` with a layout test (mean |diff| / std of the
first 2^20 rows of each field, row-major vs column-major reading; recorded in the MANIFEST).

ts-gas is FCBench's 1-D column-major concatenation of a 20-field table: 20 consecutive blocks of
3,843,160 values, one physical quantity per block. The block values are consistent with the 20 columns of the
UCI 'Gas sensor array temperature modulation' table (time, CO, humidity, temperature, flow, heater voltage,
R1..R14): block 0 is a time ramp 0..90,909 s with 12 resets to 0, and the 14 resistance blocks correlate at
zero lag (r >= 0.69 between neighbours) but not when shifted by a third of a block. FCBench Table 3 lists
ts-gas as 1-D, so it stays one stream with F = 1, as FCBench treats it. `derive` records this evidence under
stored_structure in the MANIFEST. A 20-field record view (3,843,160 x 20) exists but is NOT used here.

Chunking (identical for every method): every dataset is cut into consecutive chunks of CHUNK = 2^20 records
WITHIN each stored block. Only ts-gas has more than one stored block (20 blocks of 3,843,160 values), so each of
its blocks gives 4 chunks (3 x 2^20 + 697,432) and no chunk mixes two physical quantities: 80 chunks, chunk i
covers block i // 4. Every other dataset is one block, and its last chunk is the short one. File id
'<dataset>_c<iii>' (i counts over the whole dataset). No segment table (frames = None).

Commands (run from the project root; all idempotent: present downloads are skipped, verified derived files are
not rewritten, files are written to a temporary name and then os.replace'd):
  python -B -I adapters/fcbench.py download   # gdown --no-cookies each missing file into data/public/fcbench/raw
  python -B -I adapters/fcbench.py manifest   # data/public/fcbench/MANIFEST.json (url, size, sha256, date)
  python -B -I adapters/fcbench.py derive     # data_derived/fcbench/<dataset>/<field>.npy + MANIFEST.json
"""
from __future__ import annotations

import datetime as _dt
import functools
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from slr.codec import Table  # noqa: E402

PUB = ROOT / "data" / "public" / "fcbench"
RAW = PUB / "raw"
DER = ROOT / "data_derived" / "fcbench"
CHUNK = 1 << 20

# name -> (Drive file id, stored file name, dtype, stored shape, split)
SUBSETS = {
    "citytemp": ("1S6MN7A0BxbQJ0MWZWF7HPdFn2-O6fLlb", "citytemp_f32", "<f4", (2906326,), "control"),
    "ts-gas": ("1P2rLx16bVLJZEdnwGYipXk0aHlkOJtQl", "ts_gas_f32", "<f4", (76863200,), "control"),
    "hurricane": ("1h48gO2JNCNWMVaEPsIHPBkNllgtHDzcf", "h3d_temp_f32", "<f4", (100, 500, 500), "control"),
    "solar-wind": ("1sVAEV0wLdfrrXFm6uQKvYU0412vKlaQa", "solar_wind_f32", "<f4", (7571081, 14), "multi"),
    "phone-gyro": ("18WPrgYKUKg1vOuKatDgAQu7_2iDQ6EnK", "phone_gyro_f64", "<f8", (13932632, 3), "multi"),
    "wesad-chest": ("1v1Mz4ka_kmwFF5Bcb7QXg8pAYZ43_Ptv", "wesad_chest_f64", "<f8", (4255300, 8), "multi"),
}
SPLITS = {"control": ["citytemp", "ts-gas", "hurricane"], "multi": ["solar-wind", "phone-gyro", "wesad-chest"]}
# stored column-major blocks inside a 1-D file (one physical quantity per block); 1 for every other dataset
STORED_BLOCKS = {"ts-gas": 20}
TSGAS_CONSISTENT_WITH = ("UCI 'Gas sensor array temperature modulation' table, 20 columns: Time (s), CO (ppm), "
                         "Humidity (%r.h.), Temperature (C), Flow rate (mL/min), Heater voltage (V), R1..R14 (MOhm). "
                         "Inferred from block value ranges and zero-lag correlation of the resistance blocks; "
                         "FCBench stores no field names.")
URL = "https://drive.google.com/uc?id={}"
SOURCE = "FCBench (Chen et al., PVLDB 17(7) 2024), https://github.com/hipdac-lab/FCBench README dataset table"
GDOWN = "gdown 6.4.1"

DOWNLOAD_LOG = {
    "citytemp": dict(
        cmd=('python -B -m gdown --no-cookies "https://drive.google.com/uc?id=1S6MN7A0BxbQJ0MWZWF7HPdFn2-O6fLlb" '
             '-O data/public/fcbench/raw/'),
        cookies="--no-cookies"),
    "_others": dict(
        cmd=('for pair in <name>:<drive id> ...; do python -B -m gdown --no-cookies '
             '"https://drive.google.com/uc?id=$id" -O data/public/fcbench/raw/; done'),
        cookies="--no-cookies"),
}


def _sha256(p: Path, block=1 << 24) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(block)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _write_json(p: Path, obj):
    """Atomic: readers never see a truncated manifest."""
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def _rec_shape(name):
    _, _, dt, shape, _ = SUBSETS[name]
    if len(shape) == 2:
        return shape[0], shape[1]
    return int(np.prod(shape)), 1


def field_names(name):
    n, d = _rec_shape(name)
    return ["value"] if d == 1 else [f"c{j:02d}" for j in range(d)]


@functools.lru_cache(maxsize=None)
def chunk_bounds(name):
    """[(start, stop)] record ranges of the chunks: consecutive CHUNK-record chunks within each stored block."""
    n, _ = _rec_shape(name)
    b = STORED_BLOCKS.get(name, 1)
    L = n // b
    if L * b != n:
        raise ValueError(f"{name}: {n} records do not split into {b} stored blocks")
    out = []
    for k in range(b):
        for s in range(k * L, (k + 1) * L, CHUNK):
            out.append((s, min(s + CHUNK, (k + 1) * L)))
    return tuple(out)


def _chunk_meta(name):
    n, _ = _rec_shape(name)
    b = STORED_BLOCKS.get(name, 1)
    cb = chunk_bounds(name)
    per = len(cb) // b
    return dict(chunks=len(cb), last_chunk_rows=cb[-1][1] - cb[-1][0],
                chunking=dict(chunk_rows=CHUNK, stored_blocks=b, block_records=n // b, chunks_per_block=per,
                              short_chunk_rows=cb[per - 1][1] - cb[per - 1][0],
                              rule=("consecutive chunks of 2^20 records within each stored block; the last chunk of "
                                    "each block is shorter; chunk i covers block i // chunks_per_block"),
                              fid_format="<dataset>_c<iii>"))


# ---------------------------------------------------------------- acquisition
def download():
    """gdown each missing file (anonymous, no browser cookies). The data are untrusted: only bytes are read."""
    RAW.mkdir(parents=True, exist_ok=True)
    for name, (fid, fn, dt, shape, _) in SUBSETS.items():
        if (RAW / fn).exists():
            print("present", name, fn, flush=True)
            continue
        tmpdir = RAW / f".part_{fn}"
        tmpdir.mkdir(exist_ok=True)
        cmd = [sys.executable, "-B", "-m", "gdown", "--no-cookies", URL.format(fid), "-O", str(tmpdir) + "/"]
        print("RUN", " ".join(cmd), flush=True)
        r = subprocess.run(cmd, cwd=str(ROOT / "work"))
        if r.returncode == 0 and (tmpdir / fn).exists():
            os.replace(tmpdir / fn, RAW / fn)
            tmpdir.rmdir()
        else:
            print("BLOCKER", name, "gdown exit", r.returncode, flush=True)


def manifest():
    rows = []
    for name, (fid, fn, dt, shape, split) in SUBSETS.items():
        p = RAW / fn
        if not p.exists():
            rows.append(dict(dataset=name, url=URL.format(fid), file=fn, error="missing"))
            continue
        size = p.stat().st_size
        expect = int(np.prod(shape)) * np.dtype(dt).itemsize
        how = DOWNLOAD_LOG.get(name, DOWNLOAD_LOG["_others"])
        rows.append(dict(dataset=name, split=split, url=URL.format(fid), drive_file_id=fid, file=f"raw/{fn}",
                         size=size, sha256=_sha256(p), size_matches_paper_table3=size == expect,
                         dtype=np.dtype(dt).str, stored_shape=list(shape),
                         date=_dt.datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(timespec="seconds"),
                         downloader=GDOWN + (", --no-cookies" if name != "citytemp" else ", WITHOUT --no-cookies"),
                         download=how))
        print(name, size, size == expect, flush=True)
    man = dict(source=SOURCE, downloader=GDOWN + "; per-file command and cookie use under files[].download",
               note=("dates are file mtimes as set by gdown/Drive; downloaded 2026-12-03. download() in "
                     "adapters/fcbench.py is the equivalent re-runnable path (always --no-cookies)."),
               files=rows)
    _write_json(PUB / "MANIFEST.json", man)


# ---------------------------------------------------------------- derivation
def _layout_test(a2d_c, a2d_f, rows=1 << 20):
    """median over fields of mean|diff|/std on the first `rows` records, for both readings."""
    out = {}
    for lay, m in (("row_major", a2d_c), ("column_major", a2d_f)):
        r = []
        for j in range(m.shape[1]):
            x = np.asarray(m[:rows, j], dtype=np.float64)
            x = x[np.isfinite(x)]
            s = float(x.std()) if x.size else 0.0
            r.append(float(np.mean(np.abs(np.diff(x))) / s) if s > 0 and x.size > 1 else 0.0)
        out[lay] = round(float(np.median(r)), 6)
    return out


def _corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if a.size < 10 or a.std() == 0 or b.std() == 0:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 3)


def _block_screen(x, bmax=64):
    """Column-major concatenation screen for a 1-D stream: for every divisor b <= bmax of n, the median
    correlation between adjacent equal blocks at zero lag. Simultaneously sampled fields stored one after the
    other correlate at zero lag; one stationary quantity cut at arbitrary points does not."""
    n = x.size
    out = {}
    for b in range(2, bmax + 1):
        if n % b:
            continue
        B = x.reshape(b, n // b)
        cs = [c for c in (_corr(B[k], B[k + 1]) for k in range(b - 1)) if c is not None]
        out[str(b)] = round(float(np.median(cs)), 3) if cs else None
    return out


def _stored_structure(name, x):
    """Evidence for the stored block structure of a 1-D file (recorded in the MANIFEST)."""
    x = np.asarray(x, dtype=np.float64)
    b = STORED_BLOCKS.get(name, 1)
    out = dict(blocks=b, block_records=x.size // b, divisor_screen_median_adjacent_corr=_block_screen(x))
    if b == 1:
        out["kind"] = "one stream (no column-major block structure found by the divisor screen)"
        return out
    L = x.size // b
    B = x.reshape(b, L)
    sh = L // 3
    stats = []
    for k in range(b):
        v = B[k]
        stats.append(dict(block=k, min=float(v.min()), max=float(v.max()), mean=round(float(v.mean()), 6),
                          std=round(float(v.std()), 6), first=float(v[0]), last=float(v[-1]),
                          nonfinite=int((~np.isfinite(v)).sum())))
    out.update(
        kind=(f"1-D column-major concatenation of {b} fields x {L} records (FCBench Table 3 lists it as 1-D "
              f"{x.size}; treated as one stream, F = 1, as FCBench does)"),
        consistent_with=TSGAS_CONSISTENT_WITH if name == "ts-gas" else None,
        block_stats=stats,
        adjacent_block_corr_zero_lag=[_corr(B[k], B[k + 1]) for k in range(b - 1)],
        adjacent_block_corr_shift_third=[_corr(B[k][:-sh], B[k + 1][sh:]) for k in range(b - 1)],
        block0_large_resets=int((np.diff(B[0]) < -1000).sum()),
        boundary_values=[[float(B[k][-1]), float(B[k + 1][0])] for k in range(b - 1)],
        note="a 20-field record view (block_records x blocks) exists; it is not used (no protocol change)")
    return out


def _words(x):
    return x.view({4: np.uint32, 8: np.uint64}[x.dtype.itemsize])


def _verified(name, old, src_sha):
    """True when the manifest entry exists, matches the source sha256, and every derived file still hashes to
    its recorded sha256 (so the files need not be rewritten)."""
    if not old or old.get("source_sha256") != src_sha or old.get("reassembled_equals_source_sha256") is not True:
        return False
    der = old.get("derived") or []
    if [d.get("field") for d in der] != field_names(name):
        return False
    for d in der:
        p = DER / d["path"]
        if not (d.get("equal_to_source") is True and p.exists() and _sha256(p) == d.get("sha256")):
            return False
    return True


def derive(only=None):
    DER.mkdir(parents=True, exist_ok=True)
    pub = json.loads((PUB / "MANIFEST.json").read_text(encoding="utf-8"))
    src_sha = {r["dataset"]: r.get("sha256") for r in pub["files"]}
    man_path = DER / "MANIFEST.json"
    man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
    man.setdefault("datasets", {})
    man.update(chunk_rows=CHUNK, splits=SPLITS, source=SOURCE,
               record="as stored by FCBench; names by stored position; frames None",
               chunk_rule="consecutive chunks of 2^20 records within each stored block (only ts-gas has 20 blocks)")
    for name, (fid, fn, dt, shape, split) in SUBSETS.items():
        if only and name not in only:
            continue
        src = RAW / fn
        n, d = _rec_shape(name)
        old = man["datasets"].get(name)
        if _verified(name, old, src_sha.get(name)):
            print(name, "present, derived sha256 verified (not rewritten)", flush=True)
        else:
            a = np.fromfile(src, dtype=dt)
            assert a.size == int(np.prod(shape)), (name, a.size)
            if src_sha.get(name) != _sha256(src):
                raise SystemExit(f"{name}: source sha256 differs from data/public/fcbench/MANIFEST.json")
            m = a.reshape(n, d)  # row-major records x fields (C order) = stored order
            layout = _layout_test(m, a.reshape(d, n).T) if d > 1 else None
            if layout is not None and not layout["row_major"] < layout["column_major"]:
                raise SystemExit(f"{name}: layout test does not support row-major {layout}")
            od = DER / name
            od.mkdir(parents=True, exist_ok=True)
            files = []
            for j, fname in enumerate(field_names(name)):
                col = np.ascontiguousarray(m[:, j])
                p = od / f"{fname}.npy"
                tmp = od / f"{fname}.npy.tmp"
                with open(tmp, "wb") as fh:
                    np.save(fh, col)
                back = np.load(tmp, mmap_mode="r")
                eq = bool(back.dtype == col.dtype and back.shape == (n,)
                          and np.array_equal(_words(np.asarray(back)), _words(m[:, j].copy())))
                del back
                assert eq, (name, fname)
                os.replace(tmp, p)
                files.append(dict(field=fname, path=f"{name}/{fname}.npy", sha256=_sha256(p), bytes=p.stat().st_size,
                                  equal_to_source=eq, nonfinite=int((~np.isfinite(col)).sum())))
            # whole-record re-assembly check: interleaving the derived columns reproduces the source bytes exactly
            cols = [np.load(od / f"{f}.npy", mmap_mode="r") for f in field_names(name)]
            re_ = np.empty((n, d), dtype=dt)
            for j, c in enumerate(cols):
                re_[:, j] = c
            recon_ok = hashlib.sha256(re_.tobytes()).hexdigest() == src_sha[name]
            assert recon_ok, name
            del cols, re_, a, m
            man["datasets"][name] = dict(split=split, source_file=f"data/public/fcbench/raw/{fn}",
                                         source_sha256=src_sha[name], dtype=np.dtype(dt).str, stored_shape=list(shape),
                                         records=n, fields=d, field_names=field_names(name),
                                         layout="row-major (records x fields)" if d > 1 else "1-D",
                                         layout_test=layout, derived=files, reassembled_equals_source_sha256=recon_ok)
            print(name, n, d, "layout", layout, "recon", recon_ok, flush=True)
        e = man["datasets"][name]
        if len(shape) == 1:  # 1-D stored stream: record its block structure (CONTROL data only)
            e["stored_structure"] = _stored_structure(name, np.load(DER / name / "value.npy", mmap_mode="r"))
            ss = e["stored_structure"]
            print(name, "stored_structure", ss["blocks"], "blocks; screen", ss["divisor_screen_median_adjacent_corr"],
                  flush=True)
        elif len(shape) == 3:
            e["stored_structure"] = dict(blocks=1, kind=("3-D volume of one variable, flattened in stored (C) order; "
                                                         "chunks cross z-slices of the same quantity"))
        _write_json(man_path, man)
    # chunk table of every dataset in the manifest: pure arithmetic, reads no data
    for name, e in man["datasets"].items():
        e.update(_chunk_meta(name))
        print(name, "chunks", e["chunks"], "chunking", e["chunking"]["stored_blocks"], "block(s)", flush=True)
    _write_json(man_path, man)


# ---------------------------------------------------------------- adapter interface
_meta = {}


def _man():
    if "m" not in _meta:
        _meta["m"] = json.loads((DER / "MANIFEST.json").read_text(encoding="utf-8"))
    return _meta["m"]


def _check(name, e):
    """Problems that make a dataset unusable; files() refuses rather than silently shrinking a split."""
    if not e:
        return ["missing from data_derived/fcbench/MANIFEST.json"]
    bad = []
    if [d.get("field") for d in e.get("derived", [])] != field_names(name):
        bad.append("derived field list differs")
    if not all(d.get("equal_to_source") is True for d in e.get("derived", [])):
        bad.append("a derived field is not equal_to_source")
    if e.get("reassembled_equals_source_sha256") is not True:
        bad.append("re-assembly check not passed")
    if e.get("chunks") != len(chunk_bounds(name)):
        bad.append(f"manifest chunks {e.get('chunks')} != {len(chunk_bounds(name))} (re-run derive)")
    return bad


def files(split):
    if split not in SPLITS:
        raise ValueError(f"fcbench split must be one of {list(SPLITS)}")
    m = _man()["datasets"]
    problems = {name: p for name in SPLITS[split] if (p := _check(name, m.get(name)))}
    if problems:
        raise ValueError(f"fcbench/{split} not usable: {problems}")
    out = []
    for name in SPLITS[split]:
        out += [f"{name}_c{i:03d}" for i in range(len(chunk_bounds(name)))]
    return out


def load(split, fid):
    mt = re.fullmatch(r"(.+)_c(\d{3})", fid)
    if not mt or mt.group(1) not in SPLITS.get(split, ()):
        raise ValueError(f"{fid} is not in fcbench split {split}")
    name, i = mt.group(1), int(mt.group(2))
    cb = chunk_bounds(name)
    if not 0 <= i < len(cb):
        raise ValueError(fid)
    sl = slice(*cb[i])
    names = field_names(name)
    cols = [np.array(np.load(DER / name / f"{f}.npy", mmap_mode="r")[sl]) for f in names]
    return Table(cols, names, None)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "download":
        download()
    elif cmd == "manifest":
        manifest()
    elif cmd == "derive":
        derive(set(sys.argv[2:]) or None)
    else:
        raise SystemExit("usage: fcbench.py download|manifest|derive [dataset ...]")
