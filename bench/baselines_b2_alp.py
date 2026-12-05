"""B2: official ALP / ALP-RD per float column + the shared discrete route (PROTOCOL 3.2 B2, 3.3), complete files.

Build (WSL, envs/ins-bench toolchain: clang 18.1.6 as bundled in zig 0.13.0; see PROTOCOL_CHANGES):
  third_party/ALP  = fresh clone of cwida/ALP @31ca0ed; bench/native/build_alp_tests.sh builds it Release and runs
                     ALP's unit tests (ctest);
  bench/native/build_native.sh builds bench/native/build/alp_col (ALP library sources + bench/native/alp_col.cpp,
                     -O3 -DNDEBUG -march=native = ALP's Release flags) and alp_col_O0 (the -O0 rate fallback).
Rates: every float column (f32 or f64, native width, no widening) is coded by `alp_col encm` in WSL into one ALPC
stream (format in bench/native/alp_col.cpp: per rowgroup ALP or ALP-RD as chosen by ALP's own sampler, per vector
exponent/factor/bit width/FOR base, FastLanes-packed integers, exceptions). The archive is the B3/B7 container of
bench/baselines_b3_pco.py (header, names, frame table via bench/common_frames.py, length-prefixed sections: float
streams first, then the shared discrete route), so every column codec is charged identically.
  b2_alp_plus_discrete  complete archive bytes (headline key)                         -> <key>_exact
  b2_alp_floats         informational: float sections only (length prefixes included)
Shared discrete route (PROTOCOL 3.3; the B3 implementation is reused, not re-implemented): type-split zstd-9
(route 0) or pco Auto per integer field (route 1). Datasets with DESIGN data (baselines_b3_pco.DESIGN_SPLIT:
nuscenes->development, radarscenes->fit, imu->fit3, radarscenes_odo->fit, synthetic->planted; the D11 corpus is
DESIGN, so its null split uses the route chosen on 'planted') use the route with the smaller pooled bytes on the
DESIGN split, computed once and cached in <out_root>/<dataset>/_b3b7_discrete_route.json (shared with B3/B6/B7; it
holds the DESIGN evidence); the rule is recorded per row as _discrete_rule = 'design:<split>'. Datasets without
DESIGN data (ais, ais_sorted, tlc, fcbench, dexor, alpbin, uci, truckscenes) choose per file (B3 rule). Per-file
evidence: _disc_typesplit_zstd9, _disc_pco_auto, _discrete_route, _discrete_rule.
radarscenes_full is refused: its full-row bytes are the radarscenes rows of this script plus
adapters/radarscenes_secondary.annotation_bytes(split, fid) (that adapter's rule: no method is re-run on it).
Exactness: bench/fresh_verify.two_pool - encode in Pool #1; decode in a NEW Pool #2, whose workers run the native
decoder `alp_col decm` as a separate WSL process and compare names, dtypes, every word and the frame table bitwise
with the source re-loaded through adapters/registry.py. A failed or non-exact decode keeps its reason in the row:
_decode_errors = {key: message} and decode_error (message), written by the decoder to a side file
<blob_root>/b2/<ds>/<split>/<fid>.decode_errors.json that the driver merges and deletes.
-O0 rate fallback (PROTOCOL B2), per file: every file that is not exact with alp_col (or failed to encode) is
encoded and decoded again with alp_col_O0, in fresh pools. If that is exact, the -O0 row replaces the -O3 row
(_alp_binary = alp_col_O0, _fallback = {used, primary: {binary, bytes, exact, reason}}); otherwise the -O3 row stays,
non-exact, with _fallback_O0 = {binary, bytes, exact, reason}. --no-fallback disables it.
Subset runs (--files / --limit) are MERGED by file id into an existing jsonl (rows of other files are kept).
--check reads <out_root>/<ds>/<split>/baselines/b2_alp.jsonl, lists every file of the split that is missing, failed
or not exact (with its reason), prints the fallback count and exits 1 unless every file is exact (M5 check).
Timing (Tier A, PROTOCOL 4.3), --timing: float columns only (the shared discrete route is not part of the codec),
`taskset -c 2 alp_col time <warmup> <reps> ...` in WSL: in-memory input, single thread, all float columns of the
file coded per rep, compress and decompress timed separately; the timed decode output is compared bitwise.
raw_bytes = float-column bytes; n / median s is therefore NOT a whole-record Mrec/s (_scope says so).
  rows -> <out_root>/<dataset>/<split>/timing/b2_alp.jsonl

python -B bench/baselines_b2_alp.py <dataset> <split> [--workers 4] [--files a,b] [--limit N] [--out-root results]
                                    [--blob-root work/b2b6_blobs] [--route design] [--binary alp_col] [--no-fallback]
                                    [--keep]
python -B bench/baselines_b2_alp.py <dataset> <split> --check [--out-root results]
python -B bench/baselines_b2_alp.py <dataset> <split> --timing [--reps 5] [--warmup 1] [--files a,b] [--limit N]
Writes <out_root>/<dataset>/<split>/baselines/b2_alp.jsonl (one row per file; failed files as {file, error}).
"""
from __future__ import annotations

import argparse
import json
import os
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

import baselines_b3_pco as B  # noqa: E402  (container, shared discrete route, bitwise comparison)

DISTRO = "Ubuntu-26.04"
NATIVE = ROOT / "bench" / "native" / "build"
KEY, FKEY, CODEC_ID = "b2_alp_plus_discrete", "b2_alp_floats", 20
PRIMARY, FALLBACK = "alp_col", "alp_col_O0"
PIN_CPU = 2
TIMEOUT = 6 * 3600
REFUSED = {"radarscenes_full": "radarscenes_full is not re-run (adapters/radarscenes_secondary.py): full-row bytes = "
                               "the radarscenes/<split> baselines row + radarscenes_secondary.annotation_bytes(split, "
                               "fid), with annotation_exact required. Run the radarscenes dataset instead."}


def wsl(p: Path) -> str:
    s = str(Path(p).resolve())
    return "/mnt/" + s[0].lower() + s[2:].replace("\\", "/")


def run_wsl(args: list, timeout: int = TIMEOUT) -> str:
    r = subprocess.run(["wsl.exe", "-d", DISTRO, "--", *args], capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        msg = (r.stderr or r.stdout)[-400:].strip() or "no output (the native process crashed or was killed)"
        raise RuntimeError(f"{Path(args[0]).name if args else 'wsl'} rc={r.returncode}: {msg}")
    return r.stdout


def native_version(binary: str) -> str:
    info = NATIVE / "BUILD_INFO.txt"
    if not info.exists():
        return "unknown (bench/native/build/BUILD_INFO.txt missing)"
    lines = info.read_text(encoding="utf-8").splitlines()
    sha = [ln.split()[0] for ln in lines if ln.endswith(" " + binary)]
    comp = [ln.split(": ", 1)[1] for ln in lines if ln.startswith("compiler: ")]
    return f"{binary} sha256 {sha[0][:16] if sha else '?'} | {comp[0] if comp else '?'}"


def write_cols(t, idx: list, tmp: Path) -> list:
    """Raw little-endian words of the columns idx -> [(i, width, path)]."""
    tmp.mkdir(parents=True, exist_ok=True)
    out = []
    for i in idx:
        c = B.le(t.cols[i])
        p = tmp / f"c{i}.raw"
        c.tofile(p)
        out.append((i, c.dtype.itemsize, p))
    return out


# ------------------------------------------------------------------------------------- exactness diagnostics
def mismatch_reason(d: dict, cols: list, t) -> str:
    """Why B.same_table(d, cols, t) is False (diagnostic text only; the flag itself comes from same_table)."""
    if d["names"] != list(t.names):
        return "mismatch: field names differ"
    if d["n"] != t.n or len(cols) != t.F:
        return f"mismatch: n {d['n']} vs {t.n}, fields {len(cols)} vs {t.F}"
    bad = []
    for nm, c, s in zip(t.names, cols, t.cols):
        s = B.le(s)
        if c is None or c.dtype != s.dtype or c.size != s.size:
            bad.append(f"{nm} (dtype/size)")
            continue
        u = np.dtype(f"<u{s.dtype.itemsize}")
        k = int(np.count_nonzero(np.ascontiguousarray(c).view(u) != s.view(u)))
        if k:
            bad.append(f"{nm} ({k} words differ)")
    if (d["frames"] is None) != (t.frames is None) or (
            t.frames is not None and not np.array_equal(np.asarray(d["frames"]).astype(np.uint64),
                                                        np.asarray(t.frames).astype(np.uint64))):
        bad.append("frame table")
    return "mismatch: " + (", ".join(bad) if bad else "unknown")


def check_container(buf: bytes, float_decoder, codec_id: int, t) -> tuple:
    """-> (exact, reason or None). Never raises: a failed decode is a non-exact file with its reason."""
    try:
        d, cols = B.decode_container(buf, float_decoder)
        if d["codec"] != codec_id:
            return False, f"codec id {d['codec']} != {codec_id}"
        if B.same_table(d, cols, t):
            return True, None
        return False, mismatch_reason(d, cols, t)
    except Exception as e:
        return False, f"decode failed: {type(e).__name__}: {e}"[:800]


def errors_path(bd: Path) -> Path:
    """Side file for decode failure reasons: next to (not inside) the blob dir, which two_pool deletes."""
    return bd.parent / f"{bd.name}.decode_errors.json"


def write_decode_errors(bd: Path, errs: dict):
    p = errors_path(bd)
    if errs:
        p.write_text(json.dumps(errs), encoding="utf-8")
    elif p.exists():
        p.unlink()


def clear_decode_errors(blob_root: Path, jobs: list):
    for ds, sp, fid in jobs:
        errors_path(Path(blob_root) / ds / sp / fid).unlink(missing_ok=True)


def merge_decode_errors(rows: dict, blob_root: Path, jobs: list, single_key: str | None = None):
    """Moves the decoders' side files into the rows (_decode_errors; decode_error too when there is one key)."""
    for ds, sp, fid in jobs:
        p = errors_path(Path(blob_root) / ds / sp / fid)
        if not p.exists():
            continue
        errs = json.loads(p.read_text(encoding="utf-8"))
        p.unlink()
        r = rows.get(fid)
        if r is None or "error" in r:
            continue
        r["_decode_errors"] = errs
        if single_key and single_key in errs:
            r.setdefault("decode_error", errs[single_key])


def failure_reason(r: dict, key: str) -> str:
    if r is None:
        return "no row"
    if "error" in r:
        return r["error"]
    if r.get(key + "_exact") is True:
        return "exact"
    return (r.get("_decode_errors") or {}).get(key) or r.get("decode_error") or "not exact (no reason recorded)"


# ------------------------------------------------------------------------------------------ encode / decode
def alp_encode_cols(t, tmp: Path, binary: str) -> tuple:
    """-> (sections in float-column order, per-field stats)."""
    fi = B.float_idx(t)
    cols = write_cols(t, fi, tmp)
    secs, stats = [], {}
    if cols:
        jobs = [f"{w}:{wsl(p)}:{wsl(p.with_suffix('.alpc'))}" for _, w, p in cols]
        lines = [ln for ln in run_wsl([wsl(NATIVE / binary), "encm", *jobs]).splitlines() if ln.startswith("{")]
        if len(lines) != len(cols):
            raise RuntimeError(f"alp_col encm returned {len(lines)} results for {len(cols)} columns")
        for (i, w, p), ln in zip(cols, lines):
            s = p.with_suffix(".alpc").read_bytes()
            j = json.loads(ln)
            if j["bytes"] != len(s) or j["values"] != t.n:
                raise RuntimeError(f"ALP stream size/count mismatch on {t.names[i]}: {j}")
            secs.append(s)
            stats[t.names[i]] = {"bytes": len(s), "alp_rowgroups": j["alp_rowgroups"],
                                 "alprd_rowgroups": j["alprd_rowgroups"], "exceptions": j["exceptions"]}
    return secs, stats


def encode_b2(dataset, split, fid, bd: Path, route_choice=None, route_rule="", binary=PRIMARY):
    import registry
    t0 = time.time()
    t = registry.load(dataset, split, fid)
    route, dsecs, extra = B.discrete_for_file(t, route_choice)
    tmp = bd / "tmp"
    try:
        fsecs, stats = alp_encode_cols(t, tmp, binary)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    blob, hdr, fr = B.pack(t, CODEC_ID, route, fsecs + dsecs)
    (bd / f"{KEY}.b37").write_bytes(blob)
    extra.update(n=t.n, _raw_bytes=t.bytes_raw(), _n_float_cols=len(fsecs), _discrete_rule=route_rule,
                 _header_bytes=hdr, _frames_bytes=fr, _alp_fields=stats, _alp_binary=binary,
                 _alp_rowgroups=sum(s["alp_rowgroups"] for s in stats.values()),
                 _alprd_rowgroups=sum(s["alprd_rowgroups"] for s in stats.values()),
                 _alp_exceptions=sum(s["exceptions"] for s in stats.values()))
    extra[FKEY] = sum(len(B.lb(s)) for s in fsecs)
    extra["_encode_s"] = round(time.time() - t0, 3)
    return dict(sizes={KEY: len(blob)}, extra=extra)


def native_float_decoder(d, fi, secs, tmp: Path, binary: str, ext: str):
    """Float sections -> {field index: column}, decoded by the native binary in its own WSL process."""
    if len(secs) != len(fi):
        raise ValueError("float section count")
    if not fi:
        return {}
    tmp.mkdir(parents=True, exist_ok=True)
    jobs, outs = [], []
    for i, s in zip(fi, secs):
        pin, pout = tmp / f"d{i}{ext}", tmp / f"d{i}.raw"
        pin.write_bytes(s)
        jobs.append(f"{wsl(pin)}:{wsl(pout)}")
        outs.append((i, pout))
    run_wsl([wsl(NATIVE / binary), "decm", *jobs])
    res = {}
    for i, pout in outs:
        dt = d["dtypes"][i]
        raw = pout.read_bytes()
        if len(raw) != d["n"] * dt.itemsize:
            raise ValueError(f"decoded column {i}: {len(raw)} B, expected {d['n'] * dt.itemsize}")
        res[i] = np.frombuffer(raw, dt).copy()
    return res


def decode_b2(dataset, split, fid, bd: Path, binary=PRIMARY):
    import registry
    t = registry.load(dataset, split, fid)
    flags, errs = {}, {}
    p = bd / f"{KEY}.b37"
    if p.exists():
        tmp = bd / "dtmp"
        try:
            flags[KEY], why = check_container(p.read_bytes(), partial(native_float_decoder, tmp=tmp, binary=binary,
                                                                      ext=".alpc"), CODEC_ID, t)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if why:
            errs[KEY] = f"[{binary}] {why}"
            print(f"{fid} {KEY} NOT EXACT: {errs[KEY]}", flush=True)
    write_decode_errors(bd, errs)
    return flags


# ------------------------------------------------------------------------------------------------- timing
def summarize_times(xs: list) -> tuple:
    a = np.asarray(xs, dtype=np.float64)
    return float(np.median(a)), float(np.percentile(a, 75) - np.percentile(a, 25))


def time_native(t, tmp: Path, cmd_prefix: list, warmup: int, reps: int) -> dict:
    """Runs `<binary> time ...` pinned to PIN_CPU on the float columns of t; -> parsed JSON."""
    cols = write_cols(t, B.float_idx(t), tmp)
    if not cols:
        return {}
    out = run_wsl(["taskset", "-c", str(PIN_CPU), *cmd_prefix, str(warmup), str(reps),
                   *[f"{w}:{wsl(p)}" for _, w, p in cols]])
    return json.loads([ln for ln in out.splitlines() if ln.startswith("{")][-1])


TIMING_SCOPE = ("float columns only: raw_bytes and the times cover the float-column codec; the shared discrete "
                "route, frame table and container are excluded, so n / median s is NOT a whole-record Mrec/s and "
                "must not share a column with whole-record Tier A rows (SLR C kernel, B1, B9)")


def timing_row(fid, codec, t, j, warmup, reps, binary) -> dict:
    cm, ci = summarize_times(j["compress_s"])
    dm, di = summarize_times(j["decompress_s"])
    return dict(file=fid, codec=codec, n=t.n, raw_bytes=j["raw_bytes"], reps=reps, warmup=warmup,
                pin_cpu=PIN_CPU, compress_s_median=cm, compress_s_iqr=ci, decompress_s_median=dm,
                decompress_s_iqr=di, _scope=TIMING_SCOPE, _scope_id="float_columns_only",
                _record_raw_bytes=t.bytes_raw(), _n_float_cols=len(B.float_idx(t)),
                _compressed_float_bytes=j["bytes"], _timed_decode_exact=bool(j["exact"]),
                _compress_s=j["compress_s"], _decompress_s=j["decompress_s"], _binary=binary,
                _native=native_version(binary), _env=f"WSL {DISTRO}, taskset -c {PIN_CPU}, in-memory")


def run_timing(a, files: list, all_files: list, log=print):
    import registry
    rows = {}
    tmp = Path(a.blob_root) / "timing" / a.dataset / a.split
    for fid in files:
        t = registry.load(a.dataset, a.split, fid)
        try:
            j = time_native(t, tmp / fid, [wsl(NATIVE / a.binary), "time"], a.warmup, a.reps)
            if not j:
                rows[fid] = dict(file=fid, codec="b2_alp", error="no float columns")
                continue
            r = rows[fid] = timing_row(fid, "b2_alp", t, j, a.warmup, a.reps, a.binary)
            log(f"{fid} b2_alp compress {r['compress_s_median']:.4f}s decompress {r['decompress_s_median']:.4f}s "
                f"({r['raw_bytes'] / 1e6 / max(r['compress_s_median'], 1e-12):.1f} / "
                f"{r['raw_bytes'] / 1e6 / max(r['decompress_s_median'], 1e-12):.1f} MB/s float columns) "
                f"exact {r['_timed_decode_exact']}")
        except Exception as e:
            rows[fid] = dict(file=fid, codec="b2_alp", error=f"{type(e).__name__}: {e}")
            log(f"{fid} TIMING-ERROR {e}")
        finally:
            shutil.rmtree(tmp / fid, ignore_errors=True)
    write_rows_merged(rows, files, all_files, Path(a.out_root) / a.dataset / a.split / "timing" / "b2_alp.jsonl",
                      log)


# ------------------------------------------------------------------------------------------------- driver
def common_args(ap):
    ap.add_argument("dataset")
    ap.add_argument("split")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--files", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-root", default=str(ROOT / "results"))
    ap.add_argument("--blob-root", default=str(ROOT / "work" / "b2b6_blobs"))
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--route", default="design", choices=["design", "perfile", "typesplit_zstd9", "pco_auto"],
                    help="shared discrete route: design = PROTOCOL 3.3 rule (default); others for smoke tests")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--check", action="store_true",
                    help="only check the existing jsonl: every file of the split exact? (exit 1 if not)")


def refuse_dataset(dataset: str):
    if dataset in REFUSED:
        raise SystemExit(REFUSED[dataset])


def list_all(a) -> list:
    import registry
    return list(registry.list_files(a.dataset, a.split))


def select_files(a, all_files: list | None = None) -> list:
    files = list_all(a) if all_files is None else list(all_files)
    if a.files:
        want = set(a.files.split(","))
        missing = sorted(want - set(files))
        if missing:
            raise SystemExit(f"unknown file ids for {a.dataset}/{a.split}: {missing}")
        files = [f for f in files if f in want]
    if a.limit:
        files = files[: a.limit]
    return files


def read_rows(path: Path) -> dict:
    rows = {}
    if path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                rows[r["file"]] = r
    return rows


def write_rows_merged(rows: dict, files: list, all_files: list, out: Path, log=print):
    """Full-split run: the jsonl is replaced. Subset run (--files/--limit): the new rows replace the rows of the same
    files and every other row of the existing jsonl is kept; order = registry order; rows of files no longer listed
    are dropped (and reported)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    listed = set(all_files)
    merged = {f: rows[f] for f in files if f in rows}
    kept = 0
    if set(files) != listed and out.exists():
        old = read_rows(out)
        gone = sorted(set(old) - listed)
        if gone:
            log(f"dropping {len(gone)} earlier rows of files no longer listed: {gone[:5]}")
        for f, r in old.items():
            if f not in merged and f in listed:
                merged[f] = r
                kept += 1
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for f in all_files:
            if f in merged:
                fh.write(json.dumps(merged[f]) + "\n")
    os.replace(tmp, out)
    log(f"wrote {out} ({len(merged) - kept} new rows" + (f", {kept} earlier rows kept)" if kept else ")"))


def check_rows(out: Path, all_files: list, keys: list, log=print) -> int:
    """Exactness check over the WHOLE split (PROTOCOL 4.2: count must equal the file count). -> exit code."""
    rows = read_rows(out)
    bad = 0
    log(f"CHECK {out}: {len(rows)} rows, {len(all_files)} files in the split")
    for k in keys:
        ok = [f for f in all_files if rows.get(f, {}).get(k + "_exact") is True]
        log(f"CHECK {k}: exact {len(ok)}/{len(all_files)}")
        okset = set(ok)
        for f in all_files:
            if f not in okset:
                log(f"  NOT EXACT {f}: {failure_reason(rows.get(f), k)}")
        bad += len(all_files) - len(ok)
    fb = [f for f in all_files if "_fallback" in rows.get(f, {})]
    if fb:
        log(f"CHECK -O0 fallback rows ({len(fb)}): {fb}")
    log("CHECK " + ("PASS" if bad == 0 else f"FAIL ({bad} missing/failed/non-exact)"))
    return 0 if bad == 0 else 1


def row_summary(r: dict, binary: str) -> dict:
    return {"binary": r.get("_alp_binary", binary), "bytes": r.get(KEY), "exact": bool(r.get(KEY + "_exact")),
            "reason": failure_reason(r, KEY)}


def run_rates(a, files: list, all_files: list, enc=encode_b2, dec=decode_b2, log=print):
    """Rates + fresh-process exactness, then the per-file -O0 fallback; -> rows (also written to the jsonl)."""
    from fresh_verify import two_pool
    out_root = Path(a.out_root)
    route, rule = B.pick_route(a.route, a.dataset, out_root, a.workers)
    log(f"discrete route rule: {rule} -> {B.ROUTE_NAMES.get(route, 'per-file')}")
    jobs = [(a.dataset, a.split, f) for f in files]
    broot = Path(a.blob_root) / "b2"
    clear_decode_errors(broot, jobs)
    rows = two_pool(jobs, partial(enc, route_choice=route, route_rule=rule, binary=a.binary),
                    partial(dec, binary=a.binary), workers=a.workers, blob_root=str(broot), keep=a.keep)
    merge_decode_errors(rows, broot, jobs, KEY)
    bad = [f for f in files if not rows.get(f, {}).get(KEY + "_exact")]
    if bad and a.binary == PRIMARY and not a.no_fallback:
        log(f"-O0 fallback (PROTOCOL B2): {len(bad)} file(s) not exact with {PRIMARY}: {bad}")
        fjobs = [(a.dataset, a.split, f) for f in bad]
        froot = Path(a.blob_root) / "b2_O0"
        clear_decode_errors(froot, fjobs)
        rows0 = two_pool(fjobs, partial(enc, route_choice=route, route_rule=rule, binary=FALLBACK),
                         partial(dec, binary=FALLBACK), workers=max(1, min(a.workers, len(bad))),
                         blob_root=str(froot), keep=a.keep)
        merge_decode_errors(rows0, froot, fjobs, KEY)
        for f in bad:
            prim = rows.get(f, {"file": f, "error": "no row"})
            r0 = rows0.get(f, {"file": f, "error": "no fallback row"})
            if r0.get(KEY + "_exact") is True:
                r0["_fallback"] = {"used": FALLBACK, "primary": row_summary(prim, PRIMARY)}
                rows[f] = r0
                log(f"{f}: -O0 fallback EXACT ({r0[KEY]} B); the {FALLBACK} row is used")
            else:
                prim["_fallback_O0"] = row_summary(r0, FALLBACK)
                rows[f] = prim
                log(f"{f}: -O0 fallback NOT exact either: {failure_reason(r0, KEY)}")
    for r in rows.values():
        r["_native"] = native_version(r.get("_alp_binary", a.binary))
    write_rows_merged(rows, files, all_files, out_root / a.dataset / a.split / "baselines" / "b2_alp.jsonl", log)
    B.summarize(rows, [KEY, FKEY], log)
    ok = [r for r in rows.values() if "error" not in r]
    log(f"EXACT {KEY}: {sum(bool(r.get(KEY + '_exact')) for r in ok)}/{len(files)} files "
        f"({sum('_fallback' in r for r in ok)} via the -O0 fallback)")
    return rows


def main():
    ap = argparse.ArgumentParser()
    common_args(ap)
    ap.add_argument("--binary", default=PRIMARY, choices=[PRIMARY, FALLBACK, "alp_col_gcc"])
    ap.add_argument("--no-fallback", action="store_true", help="do not retry non-exact files with alp_col_O0")
    a = ap.parse_args()
    refuse_dataset(a.dataset)
    all_files = list_all(a)
    out = Path(a.out_root) / a.dataset / a.split / "baselines" / "b2_alp.jsonl"
    if a.check:
        raise SystemExit(check_rows(out, all_files, [KEY]))
    if not (NATIVE / a.binary).exists():
        raise SystemExit(f"missing {NATIVE / a.binary}: run bench/native/build_native.sh in WSL first")
    files = select_files(a, all_files)
    print(f"B2 ALP ({native_version(a.binary)}) on {a.dataset}/{a.split}: {len(files)} files", flush=True)
    if a.timing:
        return run_timing(a, files, all_files)
    run_rates(a, files, all_files, log=partial(print, flush=True))


if __name__ == "__main__":
    main()
