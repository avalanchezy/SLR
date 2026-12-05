"""B7: fpzip and SPDP per float column + the shared discrete route (PROTOCOL 3.2 B7, 3.3), complete files.

Rates (fresh-process exactness through bench/fresh_verify.two_pool; container and discrete route are the ones of
bench/baselines_b3_pco.py, so every column codec in B3/B7 is charged identically):
  b7_fpzip_plus_discrete  fpzip 1.2.5 (pip; LLNL fpzip 1.3.0 via its Python binding), lossless (precision=0),
                          one stream per float column in its native type (f32 or f64; no widening), 1-D array.
                          Section = flag byte + stream; a column on which fpzip would expand beyond raw + 24 B is
                          stored raw instead (flag 1; counted in _fpzip_raw_cols): the binding cannot emit such
                          streams safely (fpzip_stream docstring).
  b7_spdp_row             SPDP 1.1 (third_party/spdp, official SPDP_11.c, gcc -O3 in WSL), level 9, ONE stream of
                          the float fields interleaved record by record (packed, native widths, field order).
  b7_spdp_col             SPDP level 9, one stream per float column (column-major / field-split).
  <key>_floats            informational: float sections only (b7_fpzip_floats, b7_spdp_row_floats,
                          b7_spdp_col_floats). The non-float fields are coded by the shared discrete route.
SPDP is run through its own CLI in WSL (build/spdp 9 < raw > packed; build/spdp < packed > raw); decoding in the
verification pool calls the CLI again, i.e. a separate native process, and compares words bitwise.

Timing (Tier A, PROTOCOL 4.3), --timing: per file, float columns only, in-memory input, 1 warm-up + 5 timed reps
(--warmup/--reps), single thread.
  SPDP:  third_party/spdp/build/spdp_bench under `taskset -c 2` in WSL (official kernels, CLI-identical framing;
         the first stream's compressed bytes are checked against the CLI output).
  fpzip: Python binding in this (Windows, creatis) process pinned to logical CPU 2 with psutil; GC disabled in
         the timed region. Not a WSL-native measurement: see PROTOCOL_CHANGES (B3/B7 entry).
  rows -> <out_root>/<dataset>/<split>/timing/{b7_fpzip,b7_spdp_row,b7_spdp_col}.jsonl
  Failures never abort the run: a non-exact repetition (spdp_bench exit 3, or an fpzip round-trip mismatch) is kept
  as a row with _exact false; a codec that raises (or a file that cannot be loaded) is written as a row with an
  "error" field and _exact false, and the remaining codecs and files continue.

python -B bench/baselines_b7.py <dataset> <split> [--workers 4] [--files a,b] [--limit N] [--out-root results]
                                [--blob-root work/b3b7_blobs] [--route design] [--keep]
python -B bench/baselines_b7.py <dataset> <split> --timing [--reps 5] [--warmup 1] [--files a,b] [--limit N]
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "adapters", ROOT / "bench"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import baselines_b3_pco as B  # noqa: E402  (container, discrete route, comparison)

DISTRO = "Ubuntu-26.04"
SPDP_DIR = ROOT / "third_party" / "spdp" / "build"
LEVEL = 9
CODEC = {"b7_fpzip_plus_discrete": 10, "b7_spdp_row": 11, "b7_spdp_col": 12}


def wsl(p: Path) -> str:
    s = str(Path(p).resolve())
    return "/mnt/" + s[0].lower() + s[2:].replace("\\", "/")


def run_wsl(argv: list, timeout=7200, ok_codes=(0,)) -> subprocess.CompletedProcess:
    r = subprocess.run(["wsl.exe", "-d", DISTRO, "-e"] + argv, capture_output=True, timeout=timeout)
    if r.returncode not in ok_codes:
        raise RuntimeError(f"WSL command failed ({r.returncode}): {argv[:3]} ... "
                           f"{r.stderr.decode('utf-8', 'replace')[-400:]}")
    return r


_SPDP_LOOP = ('b=$1; l=$2; shift 2; for f; do '
              'if [ "$l" = "-" ]; then "$b" < "$f" > "$f.out" || exit 1; '
              'else "$b" "$l" < "$f" > "$f.out" || exit 1; fi; done')


def spdp_batch(streams: list, work: Path, level=None) -> list:
    """Compress (level given) or decompress (level None) every byte stream with the SPDP CLI in ONE WSL call."""
    if not streams:
        return []
    work.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, s in enumerate(streams):
        p = work / f"s{k:03d}.bin"
        p.write_bytes(s)
        paths.append(p)
    run_wsl(["sh", "-c", _SPDP_LOOP, "sh", wsl(SPDP_DIR / "spdp"), str(level) if level is not None else "-"]
            + [wsl(p) for p in paths])
    out = []
    for p in paths:
        q = p.with_name(p.name + ".out")
        out.append(q.read_bytes())
        p.unlink()
        q.unlink()
    return out


# ------------------------------------------------------------------------------------------ float layouts
def row_dtype(t, fi):
    return np.dtype([(f"f{k}", B.le(t.cols[i]).dtype) for k, i in enumerate(fi)])  # packed, no padding


def row_bytes(t, fi) -> bytes:
    r = np.empty(t.n, row_dtype(t, fi))
    for k, i in enumerate(fi):
        r[f"f{k}"] = B.le(t.cols[i])
    return r.tobytes()


def fpzip_stream(c: np.ndarray):
    """fpzip lossless stream of one column, or None if fpzip's output would exceed raw + 24 B.

    Uses the binding's single-attempt fpzip._try_compress with the raw size as the buffer bound. The public
    fpzip.compress (1.2.5) retries an overflow with a 1.5x larger bound but WITHOUT enlarging the allocation,
    which overflows the heap (access violation on incompressible words; reproduced in work/smoke/b3b7)."""
    import fpzip
    try:
        return fpzip._try_compress(c, c.nbytes, precision=0, order="C")
    except fpzip.FpzipWriteError as e:
        if "overflow" in str(e):
            return None
        raise


FLAG_FPZIP, FLAG_RAW = bytes([0]), bytes([1])


def fpzip_enc(c: np.ndarray) -> bytes:
    """Section = 0x00 + fpzip stream, or 0x01 + raw little-endian words when fpzip would expand the column."""
    c = B.le(c)
    if c.size == 0:
        return b""
    s = fpzip_stream(c)
    return FLAG_FPZIP + s if s is not None else FLAG_RAW + c.tobytes()


def fpzip_dec(b: bytes, dt: np.dtype, n: int) -> np.ndarray:
    import fpzip
    if n == 0:
        if b:
            raise ValueError("non-empty section for an empty column")
        return np.zeros(0, dt)
    if b[0] == 1:
        if len(b) - 1 != n * dt.itemsize:
            raise ValueError("raw fallback length")
        return np.frombuffer(b[1:], dt, n).copy()
    if b[0] != 0:
        raise ValueError("bad fpzip section flag")
    a = np.ascontiguousarray(fpzip.decompress(b[1:], order="C")).reshape(-1)
    if a.dtype.itemsize != dt.itemsize or a.size != n:
        raise ValueError(f"fpzip stream has {a.dtype} x {a.size}, expected {dt} x {n}")
    return a.view(dt)


# ------------------------------------------------------------------------------------------ encode / decode
def encode_b7(dataset, split, fid, bd: Path, route_choice=None, route_rule=""):
    import fpzip
    import registry
    t0 = time.time()
    t = registry.load(dataset, split, fid)
    fi = B.float_idx(t)
    route, dsecs, extra = B.discrete_for_file(t, route_choice)
    extra.update(n=t.n, _raw_bytes=t.bytes_raw(), _float_raw_bytes=sum(t.cols[i].nbytes for i in fi),
                 _n_float_cols=len(fi), _discrete_rule=route_rule, _fpzip_version=fpzip.__version__)
    sizes = {}
    fz = [fpzip_enc(t.cols[i]) for i in fi]
    extra["_fpzip_raw_cols"] = sum(1 for x in fz if x[:1] == FLAG_RAW)
    layouts = {
        "b7_fpzip_plus_discrete": lambda: fz,
        "b7_spdp_row": lambda: spdp_batch([row_bytes(t, fi)] if fi else [], bd / "spdp_row", LEVEL),
        "b7_spdp_col": lambda: spdp_batch([B.le(t.cols[i]).tobytes() for i in fi], bd / "spdp_col", LEVEL),
    }
    for key, make in layouts.items():
        fsecs = make()
        blob, hdr, fr = B.pack(t, CODEC[key], route, fsecs + dsecs)
        (bd / f"{key}.b37").write_bytes(blob)
        sizes[key] = len(blob)
        extra[key.replace("_plus_discrete", "") + "_floats"] = sum(len(B.lb(s)) for s in fsecs)
        extra.update(_header_bytes=hdr, _frames_bytes=fr)
    extra["_encode_s"] = round(time.time() - t0, 3)
    return dict(sizes=sizes, extra=extra)


def _fpzip_floats(d, fi, secs):
    if len(secs) != len(fi):
        raise ValueError("float section count")
    return {i: fpzip_dec(s, d["dtypes"][i], d["n"]) for i, s in zip(fi, secs)}


def _spdp_floats(work: Path, row: bool):
    def dec(d, fi, secs):
        raw = spdp_batch(list(secs), work, None)
        n, dts = d["n"], d["dtypes"]
        if row:
            if not fi:
                return {}
            rdt = np.dtype([(f"f{k}", dts[i]) for k, i in enumerate(fi)])
            if len(raw[0]) != n * rdt.itemsize:
                raise ValueError("SPDP row stream length")
            r = np.frombuffer(raw[0], rdt, n)
            return {i: np.ascontiguousarray(r[f"f{k}"]).copy() for k, i in enumerate(fi)}
        if len(raw) != len(fi):
            raise ValueError("float section count")
        out = {}
        for i, b in zip(fi, raw):
            if len(b) != n * dts[i].itemsize:
                raise ValueError("SPDP column stream length")
            out[i] = np.frombuffer(b, dts[i], n).copy()
        return out
    return dec


def decode_b7(dataset, split, fid, bd: Path):
    import registry
    t = registry.load(dataset, split, fid)
    flags = {}
    decoders = {"b7_fpzip_plus_discrete": (_fpzip_floats, False),
                "b7_spdp_row": (_spdp_floats(bd / "dec_row", True), True),
                "b7_spdp_col": (_spdp_floats(bd / "dec_col", False), False)}
    for key, (fdec, one) in decoders.items():
        p = bd / f"{key}.b37"
        if not p.exists():
            continue
        try:
            d, cols = B.decode_container(p.read_bytes(), fdec, one_float_section=one)
            flags[key] = B.same_table(d, cols, t) and d["codec"] == CODEC[key]
        except Exception as e:  # a failed decode is a non-exact file
            print(f"{fid} {key} decode failed: {type(e).__name__}: {e}", flush=True)
            flags[key] = False
    return flags


# ------------------------------------------------------------------------------------------------- timing
def _stats(v):
    v = np.asarray(v, dtype=np.float64)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return float(med), float(q3 - q1)


def time_fpzip(cols: list, warmup: int, reps: int) -> dict:
    import psutil
    proc = psutil.Process()
    old = proc.cpu_affinity()
    proc.cpu_affinity([2])
    try:
        ct, dt, ok, cb = [], [], True, 0
        for r in range(warmup + reps):
            gc.disable()
            t0 = time.perf_counter()
            bs = [fpzip_enc(c) for c in cols]
            t1 = time.perf_counter()
            back = [fpzip_dec(b, c.dtype, c.size) for b, c in zip(bs, cols)]
            t2 = time.perf_counter()
            gc.enable()
            for c, x in zip(cols, back):
                ok &= bool(np.array_equal(x.view(np.uint8), c.view(np.uint8)))
            cb = sum(len(b) for b in bs)
            if r >= warmup:
                ct.append(t1 - t0)
                dt.append(t2 - t1)
        return dict(compress_s=ct, decompress_s=dt, exact=ok, compressed_bytes=cb)
    finally:
        gc.enable()
        proc.cpu_affinity(old)


SPDP_BENCH_NOT_EXACT = 3  # spdp_bench.c: 'return exact ? 0 : 3' (timings are valid, a repetition was not bit-exact)


def parse_spdp_bench(r: subprocess.CompletedProcess) -> dict:
    """spdp_bench result line -> dict. Exit 3 (a non-exact repetition) is DATA: the row is kept with exact false."""
    lines = r.stdout.decode("utf-8", "replace").strip().splitlines()
    if not lines:
        raise RuntimeError(f"spdp_bench exit {r.returncode} without a result line: "
                           f"{r.stderr.decode('utf-8', 'replace')[-300:]}")
    res = json.loads(lines[-1])
    if r.returncode == SPDP_BENCH_NOT_EXACT:
        res["exact"] = False
    return res


def time_spdp(streams: list, work: Path, warmup: int, reps: int) -> dict:
    work.mkdir(parents=True, exist_ok=True)
    try:
        paths = []
        for k, s in enumerate(streams):
            p = work / f"t{k:03d}.bin"
            p.write_bytes(s)
            paths.append(p)
        cmp0 = work / "first.spdp"
        r = run_wsl(["taskset", "-c", "2", wsl(SPDP_DIR / "spdp_bench"), str(LEVEL), str(warmup), str(reps),
                     wsl(cmp0)] + [wsl(p) for p in paths], ok_codes=(0, SPDP_BENCH_NOT_EXACT))
        res = parse_spdp_bench(r)
        try:  # harness framing == official CLI output (a CLI failure is recorded, the timing is kept)
            cli = spdp_batch([streams[0]], work / "cli", LEVEL)[0]
            res["cli_identical"] = cmp0.read_bytes() == cli
        except Exception as e:
            res["cli_identical"] = False
            res["cli_error"] = f"{type(e).__name__}: {e}"[:300]
        return res
    finally:
        shutil.rmtree(work, ignore_errors=True)


TIMING_CODECS = ("b7_fpzip", "b7_spdp_row", "b7_spdp_col")


def timing(a, files):
    import fpzip
    import registry
    od = Path(a.out_root) / a.dataset / a.split / "timing"
    od.mkdir(parents=True, exist_ok=True)
    work = Path(a.blob_root) / "timing" / a.dataset / a.split
    outs = {k: (od / f"{k}.jsonl").open("w", encoding="utf-8") for k in TIMING_CODECS}
    pins = {"b7_fpzip": f"win32 cpu 2 (psutil affinity); fpzip {fpzip.__version__} Python binding",
            "b7_spdp_row": "wsl taskset -c 2; spdp_bench gcc -O3", "b7_spdp_col": "wsl taskset -c 2; spdp_bench gcc -O3"}

    def emit(codec, row):
        outs[codec].write(json.dumps(row) + "\n")
        outs[codec].flush()

    n_rows = n_bad = 0
    try:
        for fid in files:
            try:  # a file that cannot be loaded is written as an error row for every codec, never dropped
                t = registry.load(a.dataset, a.split, fid)
                fi = B.float_idx(t)
                cols = [B.le(t.cols[i]) for i in fi]
            except Exception as e:
                msg = f"load failed: {type(e).__name__}: {e}"[:400]
                print(f"{fid}: {msg}", flush=True)
                for codec in TIMING_CODECS:
                    emit(codec, dict(file=fid, codec=codec, error=msg, _exact=False))
                n_bad += len(TIMING_CODECS)
                continue
            if not fi:
                print(f"{fid}: no float columns, nothing to time", flush=True)
                for codec in TIMING_CODECS:
                    emit(codec, dict(file=fid, codec=codec, n=t.n, error="no float columns: nothing to time"))
                continue
            fraw = sum(c.nbytes for c in cols)
            base = dict(file=fid, n=t.n, raw_bytes=fraw, reps=a.reps, warmup=a.warmup,
                        _record_raw_bytes=t.bytes_raw(), _scope="float columns only (discrete route not timed here)")
            runs = {  # evaluated one at a time: a failing codec costs only its own row
                "b7_fpzip": lambda: time_fpzip(cols, a.warmup, a.reps),
                "b7_spdp_row": lambda: time_spdp([row_bytes(t, fi)], work / fid / "row", a.warmup, a.reps),
                "b7_spdp_col": lambda: time_spdp([c.tobytes() for c in cols], work / fid / "col", a.warmup, a.reps),
            }
            for codec, run in runs.items():
                try:
                    res = run()
                    cm, ci = _stats(res["compress_s"])
                    dm, di = _stats(res["decompress_s"])
                    row = dict(base, codec=codec, pin_cpu=pins[codec], compress_s_median=cm, compress_s_iqr=ci,
                               decompress_s_median=dm, decompress_s_iqr=di, _exact=bool(res["exact"]),
                               _compressed_bytes=int(res["compressed_bytes"]),
                               _compress_mb_s=round(fraw / cm / 1e6, 3) if cm > 0 else None,
                               _decompress_mb_s=round(fraw / dm / 1e6, 3) if dm > 0 else None)
                    if "cli_identical" in res:
                        row["_cli_identical"] = bool(res["cli_identical"])
                    if "cli_error" in res:
                        row["_cli_error"] = res["cli_error"]
                    n_rows += 1
                    n_bad += not row["_exact"]
                    print(f"{fid} {codec:12s} C {row['_compress_mb_s']} MB/s  D {row['_decompress_mb_s']} MB/s  "
                          f"exact {row['_exact']}"
                          f"{(' cli ' + str(row['_cli_identical'])) if '_cli_identical' in row else ''}", flush=True)
                except Exception as e:  # recorded as a failed (non-exact) timing row; later codecs/files continue
                    row = dict(base, codec=codec, pin_cpu=pins[codec], error=f"{type(e).__name__}: {e}"[:400],
                               _exact=False)
                    n_bad += 1
                    print(f"{fid} {codec:12s} FAILED {row['error']}", flush=True)
                emit(codec, row)
    finally:
        for f in outs.values():
            f.close()
        shutil.rmtree(work, ignore_errors=True)
    print(f"wrote {od}: {n_rows} timed rows, {n_bad} failed or non-exact", flush=True)


# ------------------------------------------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("split")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--files", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-root", default=str(ROOT / "results"))
    ap.add_argument("--blob-root", default=str(ROOT / "work" / "b3b7_blobs"))
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--route", default="design", choices=["design", "perfile", "typesplit_zstd9", "pco_auto"])
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    a = ap.parse_args()
    import registry
    from fresh_verify import two_pool
    if not (SPDP_DIR / "spdp").exists() or not (SPDP_DIR / "spdp_bench").exists():
        raise SystemExit("SPDP not built: run third_party/spdp/build.sh in WSL")
    files = registry.list_files(a.dataset, a.split)
    if a.files:
        want = set(a.files.split(","))
        missing = sorted(want - set(files))
        if missing:
            raise SystemExit(f"unknown file ids for {a.dataset}/{a.split}: {missing}")
        files = [f for f in files if f in want]
    if a.limit:
        files = files[: a.limit]
    if a.timing:
        return timing(a, files)
    out_root = Path(a.out_root)
    print(f"B7 fpzip/SPDP on {a.dataset}/{a.split}: {len(files)} files", flush=True)
    route, rule = B.pick_route(a.route, a.dataset, out_root, a.workers)
    print(f"discrete route rule: {rule} -> {B.ROUTE_NAMES.get(route, 'per-file')}", flush=True)
    jobs = [(a.dataset, a.split, f) for f in files]
    rows = two_pool(jobs, partial(encode_b7, route_choice=route, route_rule=rule), decode_b7, workers=a.workers,
                    blob_root=str(Path(a.blob_root) / "b7"), keep=a.keep)
    out = out_root / a.dataset / a.split / "baselines" / "b7.jsonl"
    B.write_rows(rows, files, out)
    print("wrote", out)
    B.summarize(rows, list(CODEC) + ["b7_fpzip_floats", "b7_spdp_row_floats", "b7_spdp_col_floats"])


if __name__ == "__main__":
    main()
