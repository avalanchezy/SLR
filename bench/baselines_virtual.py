"""B8 Virtual (cross-column; virtual-parquet 0.2.2), fair and verified. Run in creatis (Python 3.10):

  python -B bench/baselines_virtual.py <dataset> <split> [--workers 4] [--threads 2] [--files a,b] [--out DIR]
                                       [--blob-root DIR] [--keep] [--timeout SECONDS]

Every registry dataset works (adapters/registry.py is the export path; nothing is staged in work/virtual/<ds>, and
baselines_parquet.py --export is not needed). If started with the venv python (bench/run_after.sh does
"envs/virtual/Scripts/python.exe -B bench/baselines_virtual.py <ds> <split>"), the script re-runs itself under creatis.
Archives live in a private scratch dir (default work/virtual/blobs/run-<pid>-<time>), deleted unless --keep.
Per file, Pool #1 (bench/fresh_verify.two_pool):
  1. registry.load -> Table. Inside Virtual the columns carry neutral names c0..c{F-1} (they keep Virtual's
     '<target>_offset' column naming and its SQL quoting safe); they are written to <blob>/src.npz. The registry field
     names are stored once in <blob>/names.bin with SLR's container rule (uvarint byte length + UTF-8 per name, the
     same rule as B1 generic) and charged to every key. The frame table is coded with bench/common_frames.py
     (varint + zstd-9, PROTOCOL 3.3) into <blob>/frames.bin and charged to every key.
  2. envs/virtual/Scripts/python.exe -B -s -P bench/virtual_worker.py encode (a subprocess; duckdb/pyarrow threads capped
     by --threads). It writes up to four archives, each a complete Parquet file decodable by virtual.from_format:
       virtual.parquet  b8_virtual: Virtual as released, virtual.to_format(df) with default model types and its own
                        writer (Snappy, pyarrow default dictionary, no BYTE_STREAM_SPLIT).
       b1.parquet       b8_virtual_b1 (sensitivity): the same virtualized table + Virtual's metadata re-written with the
                        B1 Parquet writer settings, smallest of the four B1 variants {PLAIN, BSS on float columns} x
                        {dictionary off, on (non-float columns)}, zstd-9.
       xs.parquet       b8_virtual_xs ("exact-safe selection"): Virtual's float virtualization (offset stored in the
                        target type) is not bitwise invertible for binary floats. The encoder decodes its own archive;
                        candidates of every virtualized column that fails are removed from Virtual's own driller output
                        and virtual.to_format(df, functions=<rest>) is re-run (Virtual's optimizer/layout/writer
                        unchanged) until exact. If the as-released archive is exact, xs is a byte copy of it.
       xs_b1.parquet    b8_virtual_xs_b1: xs re-written with the B1 writer settings as above.
       functions.json   Virtual's discovered functions (driller candidates, estimates, chosen layout and SQL formulas
                        for both selections).
     If Virtual's own pipeline fails deterministically on the file (a Virtual-internal error that repeats on a second
     attempt, e.g. +-Inf in its sample rows makes sklearn raise), ALL FOUR keys are null with _<key>_error: xs is a
     repair of Virtual's selection and does not exist without one. empty.parquet / empty_b1.parquet
     (virtual.to_format(df, functions=[]): Virtual's writer with no virtualized column) are then encoded and verified
     for information only (_empty_fn_bytes, _empty_fn_exact); they are never a method key and never the H2(b)
     reference. Environment failures (MemoryError, OSError, duckdb OutOfMemory/IO, timeouts) are never turned into a
     Virtual result: the file becomes an {file, error} row (encode) or keeps decode_error (decode) and is re-run.
     src.npz is deleted after encoding. Every key is charged the Parquet file size (incl. footer and metadata) plus
     the frame table plus the names section.
Pool #2 (NEW processes; none of them encoded anything): per archive, a fresh venv subprocess decodes it with Virtual's
own decoder (virtual.from_format) and dumps the columns; the creatis side re-loads the source through
adapters/registry.py and compares the words bitwise (u1..u8 views, so -0.0 and NaN payloads count), decodes the
frame table with common_frames.frames_decode and the names section, and compares both with the source.

Exactness rule: the decoded column must have the source length; if Virtual's decoder returns a different dtype
(duckdb promotes FLOAT arithmetic to DOUBLE), the column is cast to the dtype declared in Virtual's own stored schema
(= the source dtype) and then compared word for word. Such casts are listed in _notes, and _<key>_nocast_ok records
whether the file would also be exact with no cast allowed (value-preserving check). Columns are matched by position
(Virtual's decoder names a rewritten column by its SQL expression); the field names are verified through names.bin.
Non-exact files keep their row with <key>_exact = false (PROTOCOL 3.2: excluded from rate comparisons and listed).

Run-to-run noise: Virtual 0.2.2 writes its greedy optimizer's wall-clock time into the 'functions' metadata
(v_optimizer.py:156), stored in the KV metadata and again inside the base64 ARROW:schema. That is the only variable
byte content (column order is fixed by PYTHONHASHSEED=0), so sizes vary by a few tens of bytes between runs
(about 2-3 B per character of the time text; '0.0' vs '0.0010006427764892578' = 50 B). _opt_time_chars logs it.

H2(b) reference (h2b_reference): the per-file minimum over the exact keys, and only for files on which Virtual's own
pipeline succeeded (b8_virtual not null) and the decode ran (no decode_error): _min_exact_key / _min_exact_bytes.
Otherwise both are null and _h2b_excluded gives the reason (listed, never silently dropped).

Output (one JSON object per file, sorted by file id):
  <out>/b8_virtual.jsonl      file, n, and for K in (b8_virtual, b8_virtual_b1, b8_virtual_xs, b8_virtual_xs_b1):
                              K (total bytes, or null if Virtual failed), K_exact; underscore-prefixed informational
                              fields (_frames_bytes, _names_bytes, _encode_s, _b1_variant, _xs_dropped, _notes,
                              _opt_time_chars, _empty_fn_bytes, _empty_fn_exact, _min_exact_key, _min_exact_bytes,
                              _h2b_excluded, ...). Whole-file failures: {"file", "error"}.
  <out>/b8_virtual_functions/<fid>.json   discovered functions per file
  default <out> = results/<dataset>/<split>/baselines
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "adapters"))
sys.path.insert(0, str(BENCH))

VENV_PY = Path(os.environ.get("SLR_VIRTUAL_PYTHON", str(ROOT / "envs" / "virtual" / "Scripts" / "python.exe")))
CREATIS_PY = Path(os.environ.get("SLR_PYTHON", sys.executable))
WORKER = BENCH / "virtual_worker.py"
KEYS = {"b8_virtual": "virtual.parquet", "b8_virtual_b1": "b1.parquet",
        "b8_virtual_xs": "xs.parquet", "b8_virtual_xs_b1": "xs_b1.parquet"}
INFO = {"empty": "empty.parquet", "empty_b1": "empty_b1.parquet"}  # informational only, never a method key
EXIT_VIRTUAL, EXIT_ENV = 2, 75  # = virtual_worker.EXIT_VIRTUAL / EXIT_ENV


class VirtualDecoderFailure(RuntimeError):
    """Virtual's own decoder raised a Virtual-internal error on an archive: the key is not exact."""


class WorkerError(Exception):
    """Environment failure or unexpected error in the worker: an error, never a Virtual result."""


def _cfg():
    return dict(threads=int(os.environ.get("SLR_VIRTUAL_THREADS", "2")),
                timeout=float(os.environ.get("SLR_VIRTUAL_TIMEOUT", "21600")))


def _run_worker(args, cwd: Path, log: Path):
    c = _cfg()
    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = str(c["threads"])
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONHASHSEED"] = "0"  # Virtual orders columns through set(); fixed seed = reproducible column layout
    # -s -P instead of -I: -I implies -E, which would ignore PYTHONHASHSEED; PYTHONPATH/PYTHONHOME are removed above
    cmd = [str(VENV_PY), "-B", "-s", "-P", str(WORKER), *args, "--threads", str(c["threads"])]
    with log.open("ab") as lf:
        lf.write((" ".join(cmd) + "\n").encode("utf-8"))
        lf.flush()
        p = subprocess.run(cmd, cwd=str(cwd), stdout=lf, stderr=subprocess.STDOUT, env=env, timeout=c["timeout"])
    if p.returncode != 0:
        tail = log.read_bytes()[-1500:].decode("utf-8", "replace")
        msg = f"virtual worker {args[0]} exit {p.returncode}: {tail}"
        if p.returncode == EXIT_VIRTUAL and args[0] == "decode":
            raise VirtualDecoderFailure(msg)
        raise WorkerError(msg)


# ---------------------------------------------------------------- names section (SLR container rule, as B1 generic)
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


def names_blob(names) -> bytes:
    """uvarint(byte length) + UTF-8 per field name, uncompressed (src/slr/codec.py header, baselines_b1.py)."""
    return b"".join(_uvarint(len(b)) + b for b in (str(nm).encode("utf-8") for nm in names))


def names_decode(blob: bytes) -> list:
    out, off = [], 0
    while off < len(blob):
        x = s = 0
        while True:
            byte = blob[off]
            off += 1
            x |= (byte & 0x7F) << s
            if not byte & 0x80:
                break
            s += 7
        out.append(blob[off:off + x].decode("utf-8"))
        off += x
    assert off == len(blob), "names section overrun"
    return out


# ---------------------------------------------------------------- table-level encode / decode (also used by selftest)
def encode_table(t, bd: Path) -> dict:
    import common_frames
    bd = Path(bd).resolve()
    bd.mkdir(parents=True, exist_ok=True)
    for stale in [*KEYS.values(), *INFO.values(), "encode.json", "functions.json", "decode_info.json"]:
        (bd / stale).unlink(missing_ok=True)
    vnames = [f"c{i}" for i in range(t.F)]  # neutral names inside Virtual (see module doc)
    np.savez(bd / "src.npz", **{nm: np.ascontiguousarray(c) for nm, c in zip(vnames, t.cols)})
    (bd / "names.json").write_text(json.dumps(vnames), encoding="utf-8")
    nblob = names_blob(t.names)
    assert names_decode(nblob) == [str(nm) for nm in t.names], "names section round trip failed"
    (bd / "names.bin").write_bytes(nblob)
    nb = len(nblob)
    fblob = common_frames.frames_blob(t.frames)
    fb = common_frames.frames_bytes(t.frames)  # asserts its own round trip
    assert fb == len(fblob)
    (bd / "frames.bin").write_bytes(fblob)
    t0 = time.perf_counter()
    try:
        _run_worker(["encode", str(bd / "src.npz"), str(bd)], bd, bd / "worker.log")
    finally:
        for k in range(6):  # Windows: a scanner may still hold the file for a moment
            try:
                (bd / "src.npz").unlink(missing_ok=True)
                break
            except PermissionError:
                time.sleep(0.5 * 2 ** k)
    wall = time.perf_counter() - t0
    e = json.loads((bd / "encode.json").read_text(encoding="utf-8"))
    parquet = e["archives"]  # {key: Parquet file bytes, or None if Virtual's pipeline failed for that key}
    sizes, failed = {}, {}
    for key, fname in KEYS.items():
        if parquet.get(key) is None:
            failed[key] = None
            failed[key + "_exact"] = False
            failed["_" + key + "_error"] = e["errors"].get(key, "missing archive")
            (bd / fname).unlink(missing_ok=True)
            continue
        assert parquet[key] == (bd / fname).stat().st_size, key
        sizes[key] = parquet[key] + fb + nb  # complete archive = Parquet file (incl. footer/metadata) + frames + names
    meta = e.get("metadata_bytes") or {}
    opt = e.get("opt_time") or {}
    extra = dict(n=int(t.n), _F=int(t.F), _raw_bytes=int(t.bytes_raw()), _frames_bytes=fb, _names_bytes=nb,
                 _parquet_bytes=parquet, _b1_variant=e["b1_variant"], _b1_variants=e["b1_variants"],
                 _xs_b1_variant=e["xs_b1_variant"], _xs_b1_variants=e["xs_b1_variants"],
                 _n_functions=e["n_chosen"], _xs_n_functions=e["xs_n_chosen"], _xs_dropped=e["xs_dropped"],
                 _xs_iterations=e["xs_iterations"], _xs_stop=e["xs_stop"],
                 _fails_at_encode=e["fails_at_encode"], _xs_fails_at_encode=e["xs_fails_at_encode"],
                 _n_virtual_columns=e["n_virtual_columns"],
                 _meta_functions_bytes=meta.get("functions"), _meta_schema_bytes=meta.get("schema"),
                 _opt_time={k: v for k, v in opt.items() if v is not None},
                 _opt_time_chars={k: len(v) for k, v in opt.items() if v is not None},
                 _encode_s=e["encode_s"], _b1_rewrite_s=e["b1_s"], _xs_s=e["xs_s"], _encode_wall_s=round(wall, 3),
                 _threads=e["threads"], _versions=e["versions"], **failed)
    if e.get("notes"):
        extra["_encode_notes"] = e["notes"]
    emp = e.get("empty")
    if emp is not None:  # informational: Virtual's writer with no virtualized column (as-released failed)
        if "bytes" in emp:
            for k, fname in INFO.items():
                assert emp["bytes"][k] == (bd / fname).stat().st_size, k
            extra["_empty_fn_bytes"] = {k: v + fb + nb for k, v in emp["bytes"].items()}
            extra["_empty_fn_b1_variant"] = emp.get("b1_variant")
            extra["_empty_fn_opt_time_chars"] = {k: len(v) for k, v in (emp.get("opt_time") or {}).items() if v}
        else:
            extra["_empty_fn_error"] = emp.get("error")
    return dict(sizes=sizes, extra=extra)


def _words(a: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(a)
    return a.view(f"u{a.dtype.itemsize}") if a.dtype.itemsize in (1, 2, 4, 8) else a.view(np.uint8)


def _value_preserving(dec: np.ndarray, src: np.ndarray) -> bool:
    """True if dec (another dtype) holds exactly the source values (NaN where the source has NaN)."""
    try:
        if dec.dtype.kind == "f" and src.dtype.kind == "f":
            s = src.astype(dec.dtype)
            sn, dn = np.isnan(s), np.isnan(dec)
            return bool(np.array_equal(sn, dn) and np.array_equal(_words(dec[~dn]), _words(s[~sn])))
        if dec.dtype.kind == "f" and src.dtype.kind in "iu":
            return bool(np.all(np.isfinite(dec)) and np.array_equal(dec, src.astype(dec.dtype)) and
                        (src.dtype.itemsize < 8 or np.all(np.abs(src.astype(np.float64)) < 2.0 ** 53)))
        if dec.dtype.kind in "iu" and src.dtype.kind in "iu":
            return bool(np.array_equal(dec.astype(object), src.astype(object)))
    except Exception:
        return False
    return False


def compare_columns(t, dec_cols: list, dec_names: list) -> tuple[bool, bool, list]:
    """Bitwise comparison of the decoded columns with the source table (positional; the Virtual-internal names are
    c0..c{F-1}). Returns (exact, exact_without_cast, notes). Field names are checked separately (names.bin)."""
    notes = []
    if len(dec_cols) != t.F:
        return False, False, [f"column count {len(dec_cols)} != {t.F}"]
    exact = nocast = True
    for i, (src, dec) in enumerate(zip(t.cols, dec_cols)):
        nm = f"c{i}"
        if dec_names[i].strip('"') != nm:
            notes.append(f"name o{i}={dec_names[i]!r} (positional match to {nm})")
        if dec.shape != src.shape:
            notes.append(f"{nm} shape {dec.shape} != {src.shape}")
            return False, False, notes
        if dec.dtype != src.dtype:
            if dec.dtype.kind == "O":
                notes.append(f"{nm} dtype object (nulls?)")
                return False, False, notes
            vp = _value_preserving(dec, src)
            nocast &= vp
            notes.append(f"{nm} cast {dec.dtype}->{src.dtype} value_preserving={vp}")
            with np.errstate(all="ignore"):
                dec = dec.astype(src.dtype)
        if not np.array_equal(_words(dec), _words(src)):
            ws, wd = _words(src), _words(dec)
            diff = np.flatnonzero(wd != ws)
            ex = ", ".join(f"#{k}: {int(ws[k]):#x}->{int(wd[k]):#x}" for k in diff[:3])
            notes.append(f"{nm} words differ in {diff.size}/{len(src)} (e.g. {ex})")
            exact = False
    return exact, (exact and nocast), notes


def decode_compare(t, bd: Path) -> tuple[dict, dict]:
    """Decode every archive present with Virtual's decoder (fresh venv subprocess each) and compare with t.
    Returns ({method key: exact}, {archive key: info}); informational archives (INFO) appear only in info.
    VirtualDecoderFailure -> not exact; WorkerError / timeouts propagate (an error, not a Virtual result)."""
    import common_frames
    bd = Path(bd).resolve()
    flags, info = {}, {}
    fr = common_frames.frames_decode((bd / "frames.bin").read_bytes())
    frames_ok = (fr is None and t.frames is None) or (
        fr is not None and t.frames is not None and np.array_equal(fr, np.asarray(t.frames).astype(np.uint64)))
    dec_names = names_decode((bd / "names.bin").read_bytes())
    names_ok = dec_names == [str(nm) for nm in t.names]
    for key, fname in {**KEYS, **INFO}.items():
        if not (bd / fname).exists():  # not produced (reported by the encode side)
            continue
        out = bd / f"dec_{key}.npz"
        try:
            _run_worker(["decode", str(bd / fname), str(out)], bd, bd / "worker.log")
            d = np.load(out)
            meta = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
            names = [c["name"] for c in meta["columns"]]
            cols = [d[f"o{i}"] for i in range(len(names))]
            d.close()
            ok, nocast, notes = compare_columns(t, cols, names)
            if not frames_ok:
                notes.append("frame table differs")
            if not names_ok:
                notes.append(f"field names differ: {dec_names[:6]} != {list(t.names)[:6]}")
            ok_all = bool(ok and frames_ok and names_ok)
            info[key] = dict(exact=ok_all, nocast=bool(nocast and ok_all), notes=notes[:12],
                             decode_s=meta.get("decode_s"))
        except VirtualDecoderFailure as e:
            info[key] = dict(exact=False, nocast=False, notes=[f"Virtual's decoder failed: {str(e)[-600:]}"])
        finally:
            out.unlink(missing_ok=True)
            out.with_suffix(".json").unlink(missing_ok=True)
        if key in KEYS:
            flags[key] = info[key]["exact"]
    (bd / "decode_info.json").write_text(json.dumps(info), encoding="utf-8")
    return flags, info


# ---------------------------------------------------------------- two_pool hooks (module level, picklable)
def encode_fn(ds, split, fid, bd: Path):
    import registry
    return encode_table(registry.load(ds, split, fid), Path(bd))


def decode_fn(ds, split, fid, bd: Path):
    import registry
    flags, _ = decode_compare(registry.load(ds, split, fid), Path(bd))
    return flags


def finalize_row(row: dict, bd: Path, fun_dir: Path | None) -> dict:
    """Merge decode notes into the row, copy the functions log, and set the H2(b) reference."""
    di = bd / "decode_info.json"
    if di.exists():
        info = json.loads(di.read_text(encoding="utf-8"))
        notes = []
        for key, v in info.items():
            if key in KEYS:
                row[f"_{key}_nocast_ok"] = v.get("nocast", False)
                if v.get("decode_s") is not None:
                    row[f"_{key}_decode_s"] = v["decode_s"]
            notes += [f"{key}: {s}" for s in v.get("notes", [])]
        emp = {k: bool(info[k]["exact"]) for k in INFO if k in info}
        if emp:
            row["_empty_fn_exact"] = emp
        if notes:
            row["_notes"] = notes[:24]
    fj = bd / "functions.json"
    if fj.exists() and fun_dir is not None:
        fun_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(fj, fun_dir / f"{row['file']}.json")
    k, b, why = h2b_reference(row)
    row["_min_exact_key"], row["_min_exact_bytes"] = k, b
    if why:
        row["_h2b_excluded"] = why
    return row


def h2b_reference(r: dict):
    """(key, bytes, None) = per-file minimum over the exact B8 keys, or (None, None, reason). Only files on which
    Virtual's own pipeline produced an archive (b8_virtual not null) and the decode completed are eligible, so no
    no-function stand-in can become the 'Virtual' reference."""
    if "error" in r:
        return None, None, f"file failed: {str(r['error'])[:200]}"
    if r.get("decode_error"):
        return None, None, f"decode error (re-run): {str(r['decode_error'])[:200]}"
    if r.get("b8_virtual") is None:
        return None, None, f"Virtual's own pipeline failed: {str(r.get('_b8_virtual_error'))[:200]}"
    ex = {k: r[k] for k in KEYS if r.get(k) is not None and r.get(k + "_exact") is True}
    if not ex:
        return None, None, "no exact Virtual archive (" + ", ".join(
            k for k in KEYS if r.get(k) is not None) + " all non-exact)"
    k = min(ex, key=lambda k: (ex[k], k))
    return k, ex[k], None


def _reexec_under_creatis():
    """bench/run_after.sh still starts this script with the venv python (envs/virtual). The orchestration (registry,
    adapters, common_frames, fresh_verify) belongs to creatis, so re-run the same command line there."""
    venv = (ROOT / "envs" / "virtual").resolve()
    try:
        in_venv = Path(sys.prefix).resolve() == venv
    except OSError:
        in_venv = False
    if not in_venv:
        return
    if not CREATIS_PY.exists():
        sys.exit(f"started with the Virtual venv python and {CREATIS_PY} is missing")
    print(f"[baselines_virtual] started under {sys.executable}; re-running under {CREATIS_PY}", flush=True)
    env = dict(os.environ)
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    env.pop("VIRTUAL_ENV", None)
    sys.exit(subprocess.call([str(CREATIS_PY), "-B", str(Path(__file__).resolve()), *sys.argv[1:]], env=env))


def main():
    _reexec_under_creatis()
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("split")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2, help="duckdb/pyarrow/BLAS threads per worker subprocess")
    ap.add_argument("--files", default=None, help="comma-separated subset of file ids")
    ap.add_argument("--out", default=None, help="output dir (default results/<ds>/<split>/baselines)")
    ap.add_argument("--blob-root", default=None,
                    help="archive scratch dir (default work/virtual/blobs/run-<pid>-<time>, private per invocation)")
    ap.add_argument("--keep", action="store_true", help="keep the archives under --blob-root")
    ap.add_argument("--timeout", type=float, default=21600.0, help="seconds per worker subprocess")
    a = ap.parse_args()
    if not VENV_PY.exists():
        sys.exit(f"missing {VENV_PY}")
    os.environ["SLR_VIRTUAL_THREADS"] = str(a.threads)  # inherited by the spawned pool processes
    os.environ["SLR_VIRTUAL_TIMEOUT"] = str(a.timeout)
    import registry
    from fresh_verify import two_pool
    files = registry.list_files(a.dataset, a.split)
    if a.files:
        want = a.files.split(",")
        missing = [f for f in want if f not in files]
        if missing:
            sys.exit(f"unknown file ids: {missing}")
        files = [f for f in files if f in want]
    od = Path(a.out) if a.out else ROOT / "results" / a.dataset / a.split / "baselines"
    od.mkdir(parents=True, exist_ok=True)
    fun_dir = od / "b8_virtual_functions"
    blob_root = Path(a.blob_root).resolve() if a.blob_root else \
        ROOT / "work" / "virtual" / "blobs" / f"run-{os.getpid()}-{time.strftime('%Y%m%d%H%M%S')}"
    jobs = [(a.dataset, a.split, f) for f in files]
    t0 = time.time()
    rows = two_pool(jobs, encode_fn, decode_fn, workers=max(1, min(a.workers, len(jobs))),
                    blob_root=str(blob_root), keep=True, log=lambda s: print(s, flush=True))
    out = []
    for f in files:
        r = rows.get(f, dict(file=f, error="no result"))
        bd = blob_root / a.dataset / a.split / f
        if "error" not in r:
            r = finalize_row(r, bd, fun_dir)
        out.append(r)
        if not a.keep:
            shutil.rmtree(bd, ignore_errors=True)
    if not a.keep and not a.blob_root:
        shutil.rmtree(blob_root, ignore_errors=True)
    with (od / "b8_virtual.jsonl").open("w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r) + "\n")
    for r in out:
        if "error" in r:
            print(f"{r['file']} ERROR {r['error'][:300]}")
        else:
            print(f"{r['file']} n={r['n']} " + " ".join(f"{k[3:]}={r.get(k)}/{'ok' if r.get(k + '_exact') else 'NONEXACT'}"
                                                         for k in KEYS) +
                  f" functions={r['_n_functions']} xs_functions={r['_xs_n_functions']} dropped={r['_xs_dropped']}"
                  + (f" DECODE-ERROR" if r.get("decode_error") else ""))
    for key in KEYS:
        ok = [r for r in out if r.get(key + "_exact") is True and r.get(key) is not None]
        N = sum(r["n"] for r in ok)
        msg = f"{sum(r[key] for r in ok) / N:.4f} B/rec over exact files" if N else "no exact files"
        print(f"{key:18s} exact {len(ok)}/{len(out)}  {msg}")
    ok = [r for r in out if r.get("_min_exact_bytes") is not None]
    N = sum(r["n"] for r in ok)
    if N:
        print(f"{'H2(b) reference':18s} files {len(ok)}/{len(out)}  "
              f"{sum(r['_min_exact_bytes'] for r in ok) / N:.4f} B/rec (min over exact keys)")
    excl = [r for r in out if r.get("_min_exact_bytes") is None]
    for r in excl:
        print(f"H2(b) excluded: {r['file']}: {r.get('_h2b_excluded') or ('file failed: ' + str(r.get('error'))[:200])}")
    print(f"wrote {od / 'b8_virtual.jsonl'}  ({time.time() - t0:.1f} s)")


if __name__ == "__main__":
    main()
