"""B1 Parquet variants (pyarrow): PLAIN+zstd and BYTE_STREAM_SPLIT+zstd, dictionary on/off; complete files.

python -B bench/baselines_parquet.py <dataset> <split> [--workers 4] [--files a,b] [--batch 16] [--resume] [--export]
python -B bench/baselines_parquet.py <dataset> <split> --timing [--files a,b] [--keys k] [--reps 5 --warmup 1 --pin 2]
Output: results/<dataset>/<split>/baselines/b1_parquet.jsonl (+ b1_parquet.meta.json); --out-dir redirects (smoke).
Run bookkeeping is shared with bench/baselines_b1.py: a --files subset run merges into the existing jsonl (rows of the
re-run files replaced, others kept, registry order); b1_parquet.jsonl.partial is the per-batch checkpoint (--resume);
--rows / --keys (rate mode) need --out-dir. Timing goes to <out>/timing_bindings/<key>.jsonl with _tier="A-bindings-win"
(Arrow C++ through pyarrow on Windows, pinned, single thread; not the PROTOCOL 4.3 WSL Tier A; see baselines_b1.py).

Writer: pyarrow.parquet.write_table, compression="zstd", compression_level=9 (the protocol's zstd-9; pyarrow's own
default codec is snappy), every other option at the pyarrow default (format version 2.6, data page v1, 1 MiB pages,
row groups of up to 1,048,576 rows, statistics on, ARROW:schema stored, dictionary page limit 1 MiB with PLAIN
fallback). Columns carry the registry field names (the same record definition B1 generic and SLR store: the names are
in the Parquet schema, in every column chunk's path and in ARROW:schema, and they are charged). Field names must be
unique (per-column options are given by name); a table with duplicate names is reported as an error row.
  b1_pq_plain_nodict  use_dictionary=False, use_byte_stream_split=False            -> PLAIN everywhere
  b1_pq_plain_dict    use_dictionary=True                                         -> RLE_DICTIONARY (PLAIN fallback)
  b1_pq_bss_nodict    use_dictionary=False, BYTE_STREAM_SPLIT on the float columns, PLAIN on the integer columns
  b1_pq_bss_dict      BYTE_STREAM_SPLIT on the float columns, dictionary on the integer columns (pyarrow prefers
                      dictionary over BSS when both are set on a column, so the float columns get no dictionary)
Charged bytes = uvarint(len frame blob) + frame blob (bench/common_frames.py; empty when the table has none)
              + the complete Parquet file (magic, pages, footer, ARROW:schema metadata).
Exactness: fresh_verify.two_pool. Pool #2 (new processes) reads each archive back with pyarrow and compares every
column's dtype (kind, width) and words (so -0.0 and NaN payloads must survive), the column names and order (= the
registry names), and the frame table against the source re-loaded through adapters/registry.py.
No oracle is written here: the per-file "best generic" (B1) is formed in make_tables over exact b1_* keys only.

--export (legacy, not needed by the current pipeline): also writes work/virtual/<dataset>/<split>/<file>.npz (neutral
names c0..c{F-1}) and _frames_bytes.json ({file: frame-table bytes}). bench/baselines_virtual.py no longer reads them
(it stages its own input from adapters/registry.py and charges common_frames itself); the flag is kept only so the
existing call in bench/run_after.sh still works (that script deletes work/virtual/<ds>/<split> afterwards). Do not
use it in new commands: it writes one uncompressed npz per file (about the raw size; ~5.6 GB for RadarScenes held-out).
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "bench", ROOT / "adapters", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from baselines_b1 import (TIER, TIMING_DIR, finalize_rows, le, load_table, platform_note,  # noqa: E402
                          read_uvarint, run_rate, run_timing, same_table, summarize, uvarint, versions, write_jsonl,
                          write_meta)
from common_frames import frames_blob, frames_bytes, frames_decode  # noqa: E402

KEYS = ("b1_pq_plain_nodict", "b1_pq_plain_dict", "b1_pq_bss_nodict", "b1_pq_bss_dict")
ZLEVEL = 9


def writer_kwargs(key: str, names, floats) -> dict:
    kw = dict(compression="zstd", compression_level=ZLEVEL)
    ints = [nm for nm in names if nm not in floats]
    if key == "b1_pq_plain_nodict":
        kw.update(use_dictionary=False, use_byte_stream_split=False)
    elif key == "b1_pq_plain_dict":
        kw.update(use_dictionary=True, use_byte_stream_split=False)
    elif key == "b1_pq_bss_nodict":
        kw.update(use_dictionary=False, use_byte_stream_split=list(floats) if floats else False)
    elif key == "b1_pq_bss_dict":
        kw.update(use_dictionary=ints if ints else False, use_byte_stream_split=list(floats) if floats else False)
    else:
        raise ValueError(key)
    return kw


def arrow_table(t):
    """Table -> (pyarrow table with the registry field names, names, float column names)."""
    import pyarrow as pa
    names = [str(nm) for nm in t.names]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate field names {sorted({n for n in names if names.count(n) > 1})}")
    tab = pa.Table.from_arrays([pa.array(le(c)) for c in t.cols], names=names)
    floats = [nm for nm, c in zip(names, t.cols) if c.dtype.kind == "f"]
    return tab, names, floats


def encode_archive(t, key: str, prepared=None, fb=None) -> bytes:
    import pyarrow.parquet as pq
    tab, names, floats = prepared or arrow_table(t)
    fb = frames_blob(t.frames) if fb is None else fb
    buf = io.BytesIO()
    pq.write_table(tab, buf, **writer_kwargs(key, names, floats))
    return uvarint(len(fb)) + fb + buf.getvalue()


def decode_archive(buf: bytes, use_threads=True):
    """archive -> (cols, names, frames or None)."""
    import pyarrow.parquet as pq
    fl, off = read_uvarint(buf, 0)
    frames = frames_decode(bytes(buf[off:off + fl])) if fl else None
    off += fl
    back = pq.read_table(io.BytesIO(buf[off:]), use_threads=use_threads)
    cols = [back.column(i).to_numpy() for i in range(back.num_columns)]
    return cols, list(back.column_names), frames


# ----------------------------------------------------------------------------------------------- two-pool jobs
def encode_fn(ds, split, fid, blobdir: Path, keys=KEYS, rows=0, export=None):
    t = load_table(ds, split, fid, rows)
    fbytes = frames_bytes(t.frames)  # asserts the frame-table round trip
    fb = frames_blob(t.frames)
    prep = arrow_table(t)
    sizes, secs = {}, {}
    for key in keys:
        t0 = time.perf_counter()
        b = encode_archive(t, key, prep, fb)
        secs[key] = round(time.perf_counter() - t0, 3)
        p = Path(blobdir) / f"{key}.bin"
        p.write_bytes(b)
        sizes[key] = p.stat().st_size
    if export:  # legacy export (see module docstring): neutral names, format unchanged
        d = Path(export) / ds / split
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / f"{fid}.npz", **{f"c{i}": c for i, c in enumerate(t.cols)})
    extra = dict(n=t.n, _F=t.F, _raw_bytes=int(t.bytes_raw()), _frames_bytes=int(fbytes), _encode_s=secs)
    if rows:
        extra["_rows_limit"] = int(rows)
    return dict(sizes=sizes, extra=extra)


def decode_fn(ds, split, fid, blobdir: Path, keys=KEYS, rows=0):
    t = load_table(ds, split, fid, rows)
    flags = {}
    for p in sorted(Path(blobdir).glob("*.bin")):
        key = p.stem
        try:
            cols, names, frames = decode_archive(p.read_bytes())
            ok, why = same_table(t, cols, names, frames)  # dtype + words + registry names/order + frames
            if not ok:
                print(f"{fid} {key} NOT EXACT: {why}", flush=True)
        except Exception as e:
            ok = False
            print(f"{fid} {key} DECODE-FAIL {type(e).__name__}: {e}", flush=True)
        flags[key] = bool(ok)
    return flags


# ----------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("split")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--export", action="store_true",
                    help="legacy: also write work/virtual/<ds>/<split>/*.npz (no current reader; see docstring)")
    ap.add_argument("--export-dir", default="", help="root for --export (default work/virtual; smoke runs only)")
    ap.add_argument("--files", default="", help="subset of file ids (rate mode: merged into the existing jsonl)")
    ap.add_argument("--keys", default="", help="timing, or smoke with --out-dir")
    ap.add_argument("--batch", type=int, default=0, help="files per encode/decode pool pair (default 4*workers)")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--blob-root", default="")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--resume", action="store_true", help="continue an interrupted run (see baselines_b1.py)")
    ap.add_argument("--rows", type=int, default=0, help="smoke only (needs --out-dir; not with --export)")
    ap.add_argument("--timing", action="store_true",
                    help=f"bindings timing (pinned, single thread, in memory) -> {TIMING_DIR}/, _tier={TIER}")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--pin", type=int, default=2)
    a = ap.parse_args()
    import registry
    all_files = list(registry.list_files(a.dataset, a.split))
    files = all_files
    if a.files:
        want = list(dict.fromkeys(a.files.split(",")))
        missing = [f for f in want if f not in all_files]
        if missing:
            raise SystemExit(f"unknown file ids: {missing}")
        wanted = set(want)
        files = [f for f in all_files if f in wanted]  # registry order
    keys = tuple(dict.fromkeys(a.keys.split(","))) if a.keys else KEYS
    bad = [k for k in keys if k not in KEYS]
    if bad:
        raise SystemExit(f"unknown keys: {bad}")
    if a.rows and not a.out_dir:
        raise SystemExit("--rows is for smoke runs: give --out-dir")
    if a.keys and not a.out_dir and not a.timing:
        raise SystemExit("--keys in rate mode is for smoke runs: give --out-dir")
    if a.rows and a.export:
        raise SystemExit("--export exports whole files; do not combine with --rows")
    base = Path(a.out_dir) if a.out_dir else ROOT / "results" / a.dataset / a.split
    if a.timing:
        import pyarrow as pa
        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
        # compress = numpy columns -> Arrow table -> complete archive; decompress = archive -> numpy columns
        n_flag = run_timing(a.dataset, a.split, files, all_files, keys, lambda t, k: encode_archive(t, k),
                            lambda b: decode_archive(b, use_threads=False), a.reps, a.warmup, a.pin,
                            base / TIMING_DIR, a.rows, a.resume,
                            platform=platform_note() + ", pyarrow use_threads=False, cpu_count=1, io_threads=1")
        raise SystemExit(1 if n_flag else 0)
    blob_root = Path(a.blob_root) if a.blob_root else ROOT / "work" / "blobs" / "b1_parquet"
    batch = a.batch or 4 * a.workers
    export_root = (Path(a.export_dir) if a.export_dir else ROOT / "work" / "virtual") if a.export else None
    enc = partial(encode_fn, keys=keys, rows=a.rows, export=str(export_root) if export_root else None)
    dec = partial(decode_fn, keys=keys, rows=a.rows)
    od = base / "baselines"
    out_path = od / "b1_parquet.jsonl"
    t0 = time.time()
    out, part = run_rate(a.dataset, a.split, files, enc, dec, out_path, a.workers, batch, blob_root, a.keep, a.resume,
                         a.rows, keys)
    full = files == all_files
    final, info = finalize_rows(out_path, out, all_files, full)
    write_jsonl(out_path, final)
    meta = dict(script="bench/baselines_parquet.py", dataset=a.dataset, split=a.split,
                keys={k: writer_kwargs(k, ["<int cols>"], ["<float cols>"]) for k in keys}, rows_limit=a.rows,
                versions=versions(), column_names="registry field names (stored and charged)",
                charged="uvarint(len frame blob) + frame blob (common_frames) + complete Parquet file",
                exactness="fresh_verify.two_pool: pyarrow read in a new process pool, dtype+words+names+frames")
    write_meta(od / "b1_parquet.meta.json", meta, info, None if full else files, time.time() - t0, a.workers)
    part.unlink(missing_ok=True)
    if export_root:
        d = export_root / a.dataset / a.split
        d.mkdir(parents=True, exist_ok=True)
        fpath = d / "_frames_bytes.json"
        fbm = json.loads(fpath.read_text(encoding="utf-8")) if (fpath.exists() and not full) else {}
        fbm.update({r["file"]: r.get("_frames_bytes", 0) for r in out if "error" not in r})
        fpath.write_text(json.dumps(fbm), encoding="utf-8")
    print(f"wrote {out_path} ({info})", flush=True)
    summarize(final, keys)


if __name__ == "__main__":
    main()
