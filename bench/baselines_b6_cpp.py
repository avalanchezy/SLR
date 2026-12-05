"""B6: C++ Chimp, Chimp128, Gorilla and Patas from the ALP publication tree, per float column + the shared discrete
route (PROTOCOL 3.2 B6, 3.3), complete files, fresh-process exactness; Tier A timing mode.

Source: cwida/ALP @31ca0ed publication/source_code/include/{chimp,gorillas,patas,duckdb}, copied unmodified to
third_party/alp_publication/ (with the publication's tests and benchmark drivers for reference). Wrapper:
bench/native/b6_col.cpp (call sequence of publication/source_code/bench_compression_ratio/*.cpp: 1024-value vectors,
one codec state per column, Reset() per vector; the last partial vector is coded too). Built by
bench/native/build_native.sh (clang 18.1.6 as bundled in zig 0.13.0, -O3 -DNDEBUG -march=native).
Each codec has native 32-bit and 64-bit paths, so f32 columns are coded as 32-bit words and f64 as 64-bit words:
no widening (no <key>_widened flag is set).
Elf: the ALP publication tree contains Elf only as Java (publication/source_code/extern/elf = the upstream Java Elf
repository); there is no C/C++ Elf to copy, so B6 has no Elf key. Elf is covered by B5 (Java). See PROTOCOL_CHANGES.

Keys (container and discrete route of bench/baselines_b3_pco.py, codec ids 30-33):
  b6_chimp_plus_discrete, b6_chimp128_plus_discrete, b6_gorilla_plus_discrete, b6_patas_plus_discrete
                         complete archive bytes                                      -> <key>_exact
  b6_<codec>_floats      informational: float sections only (length prefixes included)
Shared discrete route: the B3 rule, exactly as in bench/baselines_b2_alp.py (DESIGN route for nuscenes, radarscenes,
imu, radarscenes_odo and synthetic (chosen on 'planted'), rule 'design:<split>'; per file for ais, ais_sorted, tlc,
fcbench, dexor, alpbin, uci, truckscenes). radarscenes_full is refused (full row = radarscenes row + annotation bytes).
Exactness: bench/fresh_verify.two_pool; Pool #2 workers decode with `b6_col decm` in a separate WSL process and
compare names, dtypes, every word and the frame table bitwise with the source re-loaded through the registry.
A failed or non-exact codec keeps its reason in the row: _decode_errors = {key: message} (per codec; the other
codecs' flags are unaffected), via the same side file as B2. Subset runs (--files / --limit) are merged by file id
into an existing jsonl. --check lists every file of the split that is missing/failed/non-exact per codec (exit 1 if
any). No -O0 fallback (PROTOCOL asks for one only for B2).
Timing (--timing): per codec, float columns only, `taskset -c 2 b6_col time <codec> <warmup> <reps> ...` in WSL;
raw_bytes = float-column bytes, so n / median s is NOT a whole-record Mrec/s (_scope says so);
rows -> <out_root>/<dataset>/<split>/timing/b6_<codec>.jsonl.

python -B bench/baselines_b6_cpp.py <dataset> <split> [--workers 4] [--files a,b] [--limit N] [--out-root results]
                                    [--blob-root work/b2b6_blobs] [--route design] [--codecs chimp,...] [--keep]
python -B bench/baselines_b6_cpp.py <dataset> <split> --check [--codecs ...] [--out-root results]
python -B bench/baselines_b6_cpp.py <dataset> <split> --timing [--reps 5] [--warmup 1] [--files a,b]
Writes <out_root>/<dataset>/<split>/baselines/b6_cpp.jsonl.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "adapters", ROOT / "bench"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import baselines_b2_alp as A  # noqa: E402  (WSL runner, column I/O, native float decoder, timing helpers)
import baselines_b3_pco as B  # noqa: E402  (container, shared discrete route, bitwise comparison)

# key name -> (b6_col codec name, container codec id)
CODECS = {"chimp": ("chimp", 30), "chimp128": ("chimp128", 31), "gorilla": ("gorillas", 32), "patas": ("patas", 33)}
BINARY = "b6_col"


def key(c: str) -> str:
    return f"b6_{c}_plus_discrete"


def fkey(c: str) -> str:
    return f"b6_{c}_floats"


def encode_b6(dataset, split, fid, bd: Path, route_choice=None, route_rule="", codecs=tuple(CODECS),
              binary=BINARY):
    import registry
    t0 = time.time()
    t = registry.load(dataset, split, fid)
    route, dsecs, extra = B.discrete_for_file(t, route_choice)
    fi = B.float_idx(t)
    tmp = bd / "tmp"
    sizes = {}
    try:
        cols = A.write_cols(t, fi, tmp)
        secs = {c: [] for c in codecs}
        if cols:
            jobs = [f"{CODECS[c][0]}:{w}:{A.wsl(p)}:{A.wsl(p.with_suffix('.' + c))}" for c in codecs
                    for _, w, p in cols]
            lines = [ln for ln in A.run_wsl([A.wsl(A.NATIVE / binary), "encm", *jobs]).splitlines()
                     if ln.startswith("{")]
            if len(lines) != len(jobs):
                raise RuntimeError(f"b6_col encm returned {len(lines)} results for {len(jobs)} jobs")
            k = 0
            for c in codecs:
                for i, w, p in cols:
                    s = p.with_suffix("." + c).read_bytes()
                    j = json.loads(lines[k])
                    k += 1
                    if j["bytes"] != len(s) or j["values"] != t.n:
                        raise RuntimeError(f"{c} stream size/count mismatch on {t.names[i]}: {j}")
                    secs[c].append(s)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    for c in codecs:
        blob, hdr, fr = B.pack(t, CODECS[c][1], route, secs[c] + dsecs)
        (bd / f"{key(c)}.b37").write_bytes(blob)
        sizes[key(c)] = len(blob)
        extra[fkey(c)] = sum(len(B.lb(s)) for s in secs[c])
        extra[f"_{c}_fields"] = {t.names[i]: len(s) for i, s in zip(fi, secs[c])}
        extra.update(_header_bytes=hdr, _frames_bytes=fr)
    extra.update(n=t.n, _raw_bytes=t.bytes_raw(), _n_float_cols=len(fi), _discrete_rule=route_rule,
                 _b6_binary=binary, _encode_s=round(time.time() - t0, 3))
    return dict(sizes=sizes, extra=extra)


def decode_b6(dataset, split, fid, bd: Path, codecs=tuple(CODECS), binary=BINARY):
    import registry
    t = registry.load(dataset, split, fid)
    flags, errs = {}, {}
    for c in codecs:
        p = bd / f"{key(c)}.b37"
        if not p.exists():
            continue
        tmp = bd / f"dtmp_{c}"
        try:  # check_container never raises: a failed codec is non-exact with its reason, the others unaffected
            flags[key(c)], why = A.check_container(p.read_bytes(), partial(A.native_float_decoder, tmp=tmp,
                                                                           binary=binary, ext="." + c),
                                                   CODECS[c][1], t)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if why:
            errs[key(c)] = f"[{binary}] {why}"
            print(f"{fid} {key(c)} NOT EXACT: {errs[key(c)]}", flush=True)
    A.write_decode_errors(bd, errs)
    return flags


def run_timing(a, files: list, all_files: list, codecs: list, log=print):
    import registry
    tmp = Path(a.blob_root) / "timing" / a.dataset / a.split
    rows = {c: {} for c in codecs}
    for fid in files:
        t = registry.load(a.dataset, a.split, fid)
        for c in codecs:
            name = f"b6_{c}"
            try:
                j = A.time_native(t, tmp / fid, [A.wsl(A.NATIVE / BINARY), "time", CODECS[c][0]], a.warmup, a.reps)
                if not j:
                    rows[c][fid] = dict(file=fid, codec=name, error="no float columns")
                    continue
                r = rows[c][fid] = A.timing_row(fid, name, t, j, a.warmup, a.reps, BINARY)
                log(f"{fid} {name} compress {r['compress_s_median']:.4f}s decompress {r['decompress_s_median']:.4f}s "
                    f"({r['raw_bytes'] / 1e6 / max(r['compress_s_median'], 1e-12):.1f} / "
                    f"{r['raw_bytes'] / 1e6 / max(r['decompress_s_median'], 1e-12):.1f} MB/s float columns) "
                    f"exact {r['_timed_decode_exact']}")
            except Exception as e:
                rows[c][fid] = dict(file=fid, codec=name, error=f"{type(e).__name__}: {e}")
                log(f"{fid} {name} TIMING-ERROR {e}")
            finally:
                shutil.rmtree(tmp / fid, ignore_errors=True)
    od = Path(a.out_root) / a.dataset / a.split / "timing"
    for c in codecs:
        A.write_rows_merged(rows[c], files, all_files, od / f"b6_{c}.jsonl", log)


def main():
    ap = argparse.ArgumentParser()
    A.common_args(ap)
    ap.add_argument("--codecs", default=",".join(CODECS))
    a = ap.parse_args()
    codecs = [c for c in a.codecs.split(",") if c]
    bad = [c for c in codecs if c not in CODECS]
    if bad:
        raise SystemExit(f"unknown codecs {bad}; known {list(CODECS)}")
    A.refuse_dataset(a.dataset)
    all_files = A.list_all(a)
    out_root = Path(a.out_root)
    out = out_root / a.dataset / a.split / "baselines" / "b6_cpp.jsonl"
    if a.check:
        raise SystemExit(A.check_rows(out, all_files, [key(c) for c in codecs]))
    if not (A.NATIVE / BINARY).exists():
        raise SystemExit(f"missing {A.NATIVE / BINARY}: run bench/native/build_native.sh in WSL first")
    files = A.select_files(a, all_files)
    print(f"B6 C++ {codecs} ({A.native_version(BINARY)}) on {a.dataset}/{a.split}: {len(files)} files", flush=True)
    if a.timing:
        return run_timing(a, files, all_files, codecs)
    from fresh_verify import two_pool
    route, rule = B.pick_route(a.route, a.dataset, out_root, a.workers)
    print(f"discrete route rule: {rule} -> {B.ROUTE_NAMES.get(route, 'per-file')}", flush=True)
    jobs = [(a.dataset, a.split, f) for f in files]
    broot = Path(a.blob_root) / "b6"
    A.clear_decode_errors(broot, jobs)
    rows = two_pool(jobs, partial(encode_b6, route_choice=route, route_rule=rule, codecs=tuple(codecs)),
                    partial(decode_b6, codecs=tuple(codecs)), workers=a.workers, blob_root=str(broot), keep=a.keep)
    A.merge_decode_errors(rows, broot, jobs)
    for r in rows.values():
        r["_native"] = A.native_version(BINARY)
    A.write_rows_merged(rows, files, all_files, out)
    B.summarize(rows, [key(c) for c in codecs] + [fkey(c) for c in codecs])
    ok = [r for r in rows.values() if "error" not in r]
    for c in codecs:
        print(f"EXACT {key(c)}: {sum(bool(r.get(key(c) + '_exact')) for r in ok)}/{len(files)} files", flush=True)


if __name__ == "__main__":
    main()
