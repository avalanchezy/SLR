"""B1 generic layouts (PROTOCOL 3.2 B1): complete self-describing files, decoded and compared in a fresh process.

python -B bench/baselines_b1.py <dataset> <split> [--workers 4] [--files a,b] [--batch 16] [--resume]
python -B bench/baselines_b1.py <dataset> <split> --timing [--files a,b] [--keys k1,k2] [--reps 5 --warmup 1 --pin 2]
                                [--resume]
Output: results/<dataset>/<split>/baselines/b1_generic.jsonl (+ b1_generic.meta.json with settings, versions, runs).
  * A run over every registry file replaces the jsonl. A run with --files over a subset MERGES: the rows of those files
    are replaced, every other row is kept, order = registry order (meta.json "runs" records each partial run).
  * After every batch the rows so far go to b1_generic.jsonl.partial (not *.jsonl, so tables never read it); it is
    removed when the run finishes. --resume continues an interrupted run from it (same keys and --rows only).
  * --rows / --keys (rate mode) are smoke options and need --out-dir.
Timing (--timing): results/<dataset>/<split>/timing_bindings/<key>.jsonl, every row tagged _tier="A-bindings-win"
  ("A-bindings-linux" if the script is ever run on Linux).
  NOT the PROTOCOL 4.3 Tier A (WSL, taskset -c 2): the codecs are the native libraries (libzstd 1.5.7, liblzma,
  C-Blosc2, Arrow C++) called through their Python bindings in the Windows creatis env, pinned to one CPU with psutil,
  single thread, in-memory input, `--warmup` + `--reps` repeats; compress = Table columns -> complete archive (layout,
  codec, container), decompress = archive -> numpy columns. Kept out of results/<ds>/<split>/timing/ on purpose, so
  these rows can never land in a native Tier A column. Each key file is rewritten after every (file, key); a non-exact
  round trip or an exception becomes a flagged row (_exact false, "_not_exact" or "error") and the run goes on.
  Subset runs (--files/--keys) merge per key file; --resume skips (file, key) pairs already measured exactly with the
  same reps/warmup/rows.
--out-dir DIR redirects both outputs (smoke runs).

Layouts (byte-plane shuffle/unshuffle):
  row        records row-major, packed (no padding), fields in record order
  field      one section per field, raw little-endian words
  fieldshuf  one section per field, byte-shuffled (byte planes of that field)
  type       two sections: float fields, then non-float fields; each the concatenation of the byte-shuffled
             fields in record order
  typew      one section per storage width (1, 2, 4, 8 B), byte-shuffled fields concatenated (the earlier
             baselines_generic.py "typesplit_shuf" variant)
  dtype      one section per dtype (raw words of the fields of that dtype, concatenated) - used for Blosc2,
             which needs one typesize per chunk; this is the Blosc2 "type-split"
Codecs (each section is its own frame / stream / chunk):
  zstd9 / zstd19   zstandard ZstdCompressor(level), single-threaded, content size in the frame header, no checksum
  xz9              lzma.compress(preset=9): .xz container, CRC64 check, i.e. `xz -9`
  blosc2*          blosc2.compress2 (python-blosc2 4.3.3 / C-Blosc2 3.0.3): codec ZSTD (Blosc2 default codec),
                   typesize = element width, blocksize 0 (automatic), splitmode AUTO_SPLIT (default), nthreads 1.
                   b1_*_blosc2          : BITSHUFFLE, clevel 5 (Blosc2 default clevel)   <- protocol B1 setting
                   b1_*_blosc2_cl9      : BITSHUFFLE, clevel 9 (Blosc2 maximum)
                   b1_*_blosc2_byte     : SHUFFLE (byte), clevel 5 = Blosc2's complete default parameters
                   b1_*_blosc2_byte_cl9 : SHUFFLE (byte), clevel 9
                   Sections larger than 1 GiB are split into consecutive 1 GiB chunks (self-delimiting headers).
Charged bytes = the whole archive file:
  magic "B1G1" (4) + layout id (1) + codec id (1) + uvarint n + uvarint F + F dtype codes (1 each)
  + field names (uvarint length + UTF-8 each; SLR's container stores names too)
  + uvarint(len frame blob) + frame blob (bench/common_frames.py: varint + zstd-9; empty when the table has none)
  + uvarint(#sections) + uvarint(compressed length) per section + the compressed sections.
The decoder needs nothing else. Exactness: fresh_verify.two_pool (encode in Pool #1, decode in a NEW Pool #2 that
re-loads the source through adapters/registry.py) compares dtype (kind, width), every word (so -0.0, NaN payloads,
signalling NaNs survive or fail visibly), the field names and the frame table.
Rows: {"file", "n", b1_<layout>_<codec>: bytes, b1_..._exact: bool, "_F", "_raw_bytes", "_frames_bytes",
       "_overhead_bytes": {key: header bytes excl. frame blob and compressed sections}, "_encode_s": {key: s}}.
Failed files: {"file", "error"}; decode failures keep their sizes with _exact false and a "decode_error" string.
"""
from __future__ import annotations

import argparse
import json
import lzma
import os
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "bench", ROOT / "adapters", ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common_frames import frames_blob, frames_bytes, frames_decode  # noqa: E402


def byte_shuffle(arr: np.ndarray) -> bytes:
    a = np.ascontiguousarray(arr)
    w = a.dtype.itemsize
    return a.tobytes() if (w <= 1 or a.size == 0) else a.view(np.uint8).reshape(-1, w).T.copy().tobytes()


def byte_unshuffle(buf: bytes, dtype: np.dtype, n: int) -> np.ndarray:
    dt = np.dtype(dtype)
    w = dt.itemsize
    if w <= 1 or n == 0:
        return np.frombuffer(buf, dt).copy()
    return np.frombuffer(buf, np.uint8).reshape(w, n).T.copy().view(dt).reshape(-1)

MAGIC = b"B1G1"
TIMING_DIR = "timing_bindings"
# native codec libraries via Python bindings; never the PROTOCOL 4.3 WSL taskset Tier A column
TIER = "A-bindings-" + ("win" if os.name == "nt" else "linux")
DT_CODES = ["u1", "i1", "u2", "i2", "u4", "i4", "u8", "i8", "f4", "f8"]
LAYOUT_ID = {"row": 0, "field": 1, "fieldshuf": 2, "type": 3, "typew": 4, "dtype": 5}
LAYOUT_NAME = {v: k for k, v in LAYOUT_ID.items()}
CODEC_ID = {"zstd": 0, "xz": 1, "blosc2": 2}
CODEC_NAME = {v: k for k, v in CODEC_ID.items()}
BLOSC2_MAX_CHUNK = 1 << 30

# key -> (layout, codec, params). Fixed for every dataset (no per-dataset tuning, PROTOCOL 1.5).
KEYS = {
    "b1_row_zstd9": ("row", "zstd", dict(level=9)),
    "b1_row_zstd19": ("row", "zstd", dict(level=19)),
    "b1_row_xz9": ("row", "xz", dict(preset=9)),
    "b1_field_zstd9": ("field", "zstd", dict(level=9)),
    "b1_field_zstd19": ("field", "zstd", dict(level=19)),
    "b1_field_xz9": ("field", "xz", dict(preset=9)),
    "b1_fieldshuf_zstd9": ("fieldshuf", "zstd", dict(level=9)),
    "b1_fieldshuf_zstd19": ("fieldshuf", "zstd", dict(level=19)),
    "b1_type_zstd9": ("type", "zstd", dict(level=9)),
    "b1_type_zstd19": ("type", "zstd", dict(level=19)),
    "b1_typew_zstd9": ("typew", "zstd", dict(level=9)),
    "b1_typew_zstd19": ("typew", "zstd", dict(level=19)),
    "b1_field_blosc2": ("field", "blosc2", dict(clevel=5, filt="bit")),
    "b1_type_blosc2": ("dtype", "blosc2", dict(clevel=5, filt="bit")),
    "b1_field_blosc2_cl9": ("field", "blosc2", dict(clevel=9, filt="bit")),
    "b1_type_blosc2_cl9": ("dtype", "blosc2", dict(clevel=9, filt="bit")),
    "b1_field_blosc2_byte": ("field", "blosc2", dict(clevel=5, filt="byte")),
    "b1_type_blosc2_byte": ("dtype", "blosc2", dict(clevel=5, filt="byte")),
    "b1_field_blosc2_byte_cl9": ("field", "blosc2", dict(clevel=9, filt="byte")),
    "b1_type_blosc2_byte_cl9": ("dtype", "blosc2", dict(clevel=9, filt="byte")),
}


# ----------------------------------------------------------------------------------------------- small helpers
def uvarint(x: int) -> bytes:
    out = bytearray()
    while True:
        b = x & 0x7F
        x >>= 7
        if x:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def read_uvarint(buf, off: int):
    x, s = 0, 0
    while True:
        b = buf[off]
        off += 1
        x |= (b & 0x7F) << s
        if not b & 0x80:
            return x, off
        s += 7


def dt_code(dt: np.dtype) -> int:
    s = np.dtype(dt).kind + str(np.dtype(dt).itemsize)
    if s not in DT_CODES:
        raise ValueError(f"unsupported dtype {dt}")
    return DT_CODES.index(s)


def le(c: np.ndarray) -> np.ndarray:
    """Contiguous little-endian copy/view (values unchanged)."""
    c = np.asarray(c)
    if c.dtype.byteorder == ">" or (c.dtype.byteorder == "=" and sys.byteorder == "big"):
        c = c.astype(c.dtype.newbyteorder("<"))
    return np.ascontiguousarray(c)


def row_bytes(cols) -> bytes:
    dt = np.dtype([(f"f{i}", c.dtype) for i, c in enumerate(cols)])  # packed, no padding (align=False)
    r = np.empty(cols[0].size if cols else 0, dt)
    for i, c in enumerate(cols):
        r[f"f{i}"] = c
    return r.tobytes()


# ----------------------------------------------------------------------------------------------- layouts
def layout_sections(cols, layout: str) -> list[bytes]:
    if layout == "row":
        return [row_bytes(cols)]
    if layout == "field":
        return [c.tobytes() for c in cols]
    if layout == "fieldshuf":
        return [byte_shuffle(c) for c in cols]
    if layout == "type":
        fl = [c for c in cols if c.dtype.kind == "f"]
        di = [c for c in cols if c.dtype.kind != "f"]
        return [b"".join(byte_shuffle(c) for c in g) for g in (fl, di) if g]
    if layout == "typew":
        return [b"".join(byte_shuffle(c) for c in cols if c.dtype.itemsize == w)
                for w in (1, 2, 4, 8) if any(c.dtype.itemsize == w for c in cols)]
    if layout == "dtype":
        codes = sorted({dt_code(c.dtype) for c in cols})
        return [b"".join(c.tobytes() for c in cols if dt_code(c.dtype) == k) for k in codes]
    raise ValueError(layout)


def section_groups(dtypes, layout: str) -> list[list[int]]:
    """Field indices carried by each section, in the order layout_sections emits them."""
    F = len(dtypes)
    if layout == "row":
        return [list(range(F))]
    if layout in ("field", "fieldshuf"):
        return [[i] for i in range(F)]
    if layout == "type":
        fl = [i for i in range(F) if dtypes[i].kind == "f"]
        di = [i for i in range(F) if dtypes[i].kind != "f"]
        return [g for g in (fl, di) if g]
    if layout == "typew":
        return [g for g in ([i for i in range(F) if dtypes[i].itemsize == w] for w in (1, 2, 4, 8)) if g]
    if layout == "dtype":
        codes = sorted({dt_code(d) for d in dtypes})
        return [[i for i in range(F) if dt_code(dtypes[i]) == k] for k in codes]
    raise ValueError(layout)


def unlayout(sections: list[bytes], dtypes, n: int, layout: str) -> list[np.ndarray]:
    groups = section_groups(dtypes, layout)
    if len(groups) != len(sections):
        raise ValueError("section count mismatch")
    cols = [None] * len(dtypes)
    if layout == "row":
        dt = np.dtype([(f"f{i}", d) for i, d in enumerate(dtypes)])
        if len(sections[0]) != n * dt.itemsize:
            raise ValueError("row section length mismatch")
        r = np.frombuffer(sections[0], dt)
        return [np.ascontiguousarray(r[f"f{i}"]) for i in range(len(dtypes))]
    shuffled = layout in ("fieldshuf", "type", "typew")
    for sec, g in zip(sections, groups):
        if len(sec) != n * sum(dtypes[i].itemsize for i in g):
            raise ValueError(f"{layout} section length mismatch")
        off = 0
        for i in g:
            ln = n * dtypes[i].itemsize
            part = sec[off:off + ln]
            off += ln
            cols[i] = byte_unshuffle(part, dtypes[i], n) if shuffled else np.frombuffer(part, dtypes[i]).copy()
    return cols


# ----------------------------------------------------------------------------------------------- codecs
def _blosc2_params(params, typesize):
    import blosc2
    filt = blosc2.Filter.BITSHUFFLE if params["filt"] == "bit" else blosc2.Filter.SHUFFLE
    return dict(codec=blosc2.Codec.ZSTD, clevel=params["clevel"], filters=[filt], filters_meta=[0],
                typesize=typesize, nthreads=1)


def compress(raw: bytes, codec: str, params: dict, typesize: int = 1) -> bytes:
    if codec == "zstd":
        return zstd.ZstdCompressor(level=params["level"]).compress(raw)
    if codec == "xz":
        return lzma.compress(raw, format=lzma.FORMAT_XZ, preset=params["preset"])
    if codec == "blosc2":
        import blosc2
        kw = _blosc2_params(params, typesize)
        step = (BLOSC2_MAX_CHUNK // typesize) * typesize
        mv = memoryview(raw)
        parts = [blosc2.compress2(bytes(mv[o:o + step]), **kw) for o in range(0, len(raw), step)] if raw else \
            [blosc2.compress2(b"", **kw)]
        return b"".join(parts)
    raise ValueError(codec)


def decompress(blob: bytes, codec: str) -> bytes:
    if codec == "zstd":
        return zstd.ZstdDecompressor().decompress(blob)
    if codec == "xz":
        return lzma.decompress(blob, format=lzma.FORMAT_XZ)
    if codec == "blosc2":
        import blosc2
        out, off = [], 0
        while off < len(blob):
            _, cbytes, _ = blosc2.get_cbuffer_sizes(blob[off:off + 32])
            out.append(blosc2.decompress2(blob[off:off + cbytes], nthreads=1))
            off += cbytes
        if off != len(blob):
            raise ValueError("blosc2 trailing bytes")
        return b"".join(out)
    raise ValueError(codec)


# ----------------------------------------------------------------------------------------------- archive
def encode_archive(t, key: str):
    """Table -> (archive bytes, overhead bytes). The archive is complete and self-describing."""
    layout, codec, params = KEYS[key]
    cols = [le(c) for c in t.cols]
    dtypes = [c.dtype for c in cols]
    head = bytearray(MAGIC) + bytes([LAYOUT_ID[layout], CODEC_ID[codec]])
    head += uvarint(t.n) + uvarint(len(cols)) + bytes(dt_code(d) for d in dtypes)
    for nm in t.names:
        b = str(nm).encode("utf-8")
        head += uvarint(len(b)) + b
    fb = frames_blob(t.frames)
    head += uvarint(len(fb))
    secs_raw = layout_sections(cols, layout)
    groups = section_groups(dtypes, layout)
    secs = []
    for raw, g in zip(secs_raw, groups):
        ts = dtypes[g[0]].itemsize if layout in ("field", "dtype") else 1
        secs.append(compress(raw, codec, params, ts))
    tail = uvarint(len(secs)) + b"".join(uvarint(len(s)) for s in secs)
    out = bytes(head) + fb + tail + b"".join(secs)
    overhead = len(head) + len(tail)
    assert len(out) == overhead + len(fb) + sum(len(s) for s in secs)
    return out, overhead


def decode_archive(buf: bytes):
    """archive -> (cols, names, frames or None)."""
    if buf[:4] != MAGIC:
        raise ValueError("bad magic")
    layout, codec = LAYOUT_NAME[buf[4]], CODEC_NAME[buf[5]]
    off = 6
    n, off = read_uvarint(buf, off)
    F, off = read_uvarint(buf, off)
    dtypes = [np.dtype("<" + DT_CODES[c]) for c in buf[off:off + F]]
    off += F
    names = []
    for _ in range(F):
        ln, off = read_uvarint(buf, off)
        names.append(bytes(buf[off:off + ln]).decode("utf-8"))
        off += ln
    fl, off = read_uvarint(buf, off)
    frames = frames_decode(bytes(buf[off:off + fl])) if fl else None
    off += fl
    S, off = read_uvarint(buf, off)
    lens = []
    for _ in range(S):
        ln, off = read_uvarint(buf, off)
        lens.append(ln)
    secs = []
    for ln in lens:
        secs.append(decompress(bytes(buf[off:off + ln]), codec))
        off += ln
    if off != len(buf):
        raise ValueError("trailing archive bytes")
    cols = unlayout(secs, dtypes, n, layout)
    return cols, names, frames


_SKIP = object()


def same_table(t, cols, names=None, frames=_SKIP) -> tuple[bool, str]:
    """Bitwise comparison with the source table (dtype kind+width, words; names and frames when given)."""
    if len(cols) != t.F:
        return False, "F"
    for i, (a, b) in enumerate(zip(t.cols, cols)):
        a, b = le(a), le(np.asarray(b))
        if a.dtype.kind != b.dtype.kind or a.dtype.itemsize != b.dtype.itemsize:
            return False, f"dtype {i}: {a.dtype} vs {b.dtype}"
        if a.shape != b.shape:
            return False, f"shape {i}"
        if not np.array_equal(a.view(np.uint8), b.view(np.uint8)):
            return False, f"words {i}"
    if names is not None and list(map(str, t.names)) != list(names):
        return False, "names"
    if frames is not _SKIP:
        if (t.frames is None) != (frames is None):
            return False, "frames presence"
        if t.frames is not None and not np.array_equal(np.asarray(t.frames).astype(np.uint64),
                                                       np.asarray(frames).astype(np.uint64)):
            return False, "frames values"
    return True, ""


# ----------------------------------------------------------------------------------------------- loading
def load_table(ds, split, fid, rows=0):
    """registry.load, optionally cut to the first `rows` records (smoke tests only; whole frames kept)."""
    import registry
    t = registry.load(ds, split, fid)
    if not rows or rows >= t.n:
        return t
    from slr.codec import Table
    fr = None
    m = rows
    if t.frames is not None:
        cs = np.cumsum(np.asarray(t.frames, dtype=np.int64))
        k = max(1, int(np.searchsorted(cs, rows, side="right")))
        m = int(cs[k - 1])
        fr = np.asarray(t.frames)[:k].copy()
    return Table([np.ascontiguousarray(c[:m]) for c in t.cols], list(t.names), fr)


# ----------------------------------------------------------------------------------------------- two-pool jobs
def encode_fn(ds, split, fid, blobdir: Path, keys=None, rows=0):
    t = load_table(ds, split, fid, rows)
    fbytes = frames_bytes(t.frames)  # asserts the frame-table round trip
    sizes, over, secs = {}, {}, {}
    for key in (keys or list(KEYS)):
        t0 = time.perf_counter()
        buf, ov = encode_archive(t, key)
        secs[key] = round(time.perf_counter() - t0, 3)
        p = Path(blobdir) / f"{key}.bin"
        p.write_bytes(buf)
        sizes[key] = p.stat().st_size
        over[key] = ov
    extra = dict(n=t.n, _F=t.F, _raw_bytes=int(t.bytes_raw()), _frames_bytes=int(fbytes), _overhead_bytes=over,
                 _encode_s=secs)
    if rows:
        extra["_rows_limit"] = int(rows)
    return dict(sizes=sizes, extra=extra)


def decode_fn(ds, split, fid, blobdir: Path, keys=None, rows=0):
    t = load_table(ds, split, fid, rows)
    flags = {}
    for p in sorted(Path(blobdir).glob("*.bin")):
        key = p.stem
        try:
            cols, names, frames = decode_archive(p.read_bytes())
            ok, why = same_table(t, cols, names, frames)
            if not ok:
                print(f"{fid} {key} NOT EXACT: {why}", flush=True)
        except Exception as e:  # a decode failure is a non-exact result, never a crash of the run
            ok = False
            print(f"{fid} {key} DECODE-FAIL {type(e).__name__}: {e}", flush=True)
        flags[key] = bool(ok)
    return flags


# ----------------------------------------------------------------------------------------------- timing (Tier A mode)
def pin_cpu(cpu: int):
    """Pin this process to one logical CPU (Windows/Linux via psutil). Returns the CPU or None."""
    try:
        import psutil
        psutil.Process().cpu_affinity([cpu])
        return cpu
    except Exception:
        try:
            os.sched_setaffinity(0, {cpu})
            return cpu
        except Exception:
            return None


def time_pair(enc, dec, reps: int, warmup: int):
    """enc() -> archive; dec(archive) -> anything. Returns (archive, compress times, decompress times)."""
    for _ in range(warmup):
        a = enc()
        dec(a)
    ct, dt = [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        a = enc()
        ct.append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        dec(a)
        dt.append(time.perf_counter() - t0)
    return a, ct, dt


def timing_row(fid, codec, t, reps, warmup, pin, ct, dt, **extra):
    q = lambda v: (float(np.median(v)), float(np.percentile(v, 75) - np.percentile(v, 25)))  # noqa: E731
    cm, ci = q(ct)
    dm, di = q(dt)
    return dict(file=fid, codec=codec, n=t.n, raw_bytes=int(t.bytes_raw()), reps=reps, warmup=warmup, pin_cpu=pin,
                compress_s_median=cm, compress_s_iqr=ci, decompress_s_median=dm, decompress_s_iqr=di, **extra)


def platform_note():
    import platform
    return f"{platform.platform()}, Python {platform.python_version()} bindings, single thread"


def _same_settings(r, reps, warmup, rows) -> bool:
    return (r.get("_exact") is True and "error" not in r and r.get("reps") == reps and r.get("warmup") == warmup
            and int(r.get("_rows_limit") or 0) == int(rows or 0) and r.get("_tier") == TIER)


def run_timing(ds, split, files, all_files, keys, encode, decode, reps, warmup, pin, outdir: Path, rows=0,
               resume=False, platform=None):
    """Bindings timing, shared with baselines_parquet.py. encode(t, key) -> archive bytes; decode(archive) ->
    (cols, names, frames). One jsonl per key in outdir, rewritten atomically after every (file, key): a crash loses at
    most the measurement in progress. Full run (all registry files, no --resume): each key file starts empty. Subset
    run or --resume: the key file's other rows are kept (registry order). Non-exact / failing pairs are written as
    flagged rows and the run continues."""
    got = pin_cpu(pin)
    plat = platform or platform_note()
    order = {f: i for i, f in enumerate(all_files)}
    keep_old = resume or list(files) != list(all_files)
    have = {}
    for key in keys:
        old = read_jsonl(outdir / f"{key}.jsonl") if keep_old else []
        have[key] = {r["file"]: r for r in old if r.get("file") in order}
    stamp = lambda: time.strftime("%Y-%m-%dT%H:%M:%S")  # noqa: E731
    n_ok = n_flag = n_skip = 0
    for fid in files:
        t, load_err = None, None
        for key in keys:
            if resume and fid in have[key] and _same_settings(have[key][fid], reps, warmup, rows):
                n_skip += 1
                continue
            base = dict(file=fid, codec=key, reps=reps, warmup=warmup, pin_cpu=got, _tier=TIER, _platform=plat,
                        _rows_limit=int(rows or 0), _time=stamp())
            try:
                if t is None and load_err is None:
                    try:
                        t = load_table(ds, split, fid, rows)
                    except Exception as e:
                        load_err = f"load {type(e).__name__}: {e}"
                if load_err:
                    raise RuntimeError(load_err)
                a, ct, dt = time_pair(lambda: encode(t, key), decode, reps, warmup)
                cols, names, frames = decode(a)
                ok, why = same_table(t, cols, names, frames)
                row = timing_row(fid, key, t, reps, warmup, got, ct, dt, _archive_bytes=len(a), _exact=bool(ok),
                                 _tier=TIER, _platform=plat, _rows_limit=int(rows or 0), _time=base["_time"])
                if not ok:
                    row["_not_exact"] = why
            except Exception as e:  # recorded, never a crash of the whole run
                row = dict(base, n=t.n if t is not None else None, _exact=False, error=f"{type(e).__name__}: {e}")
            have[key][fid] = row
            write_jsonl(outdir / f"{key}.jsonl", sorted(have[key].values(), key=lambda r: order[r["file"]]))
            if row.get("_exact"):
                n_ok += 1
                raw = row["raw_bytes"]
                print(f"{fid} {key:26s} c {row['compress_s_median']:.4f}s  d {row['decompress_s_median']:.4f}s  "
                      f"{raw / row['compress_s_median'] / 1e6:8.1f} / {raw / row['decompress_s_median'] / 1e6:8.1f}"
                      f" MB/s", flush=True)
            else:
                n_flag += 1
                print(f"{fid} {key} FLAGGED: {row.get('_not_exact') or row.get('error')}", flush=True)
    print(f"timing: {n_ok} exact pairs measured, {n_flag} flagged, {n_skip} skipped (--resume); rows in {outdir} "
          f"(_tier={TIER})", flush=True)
    return n_flag


# ----------------------------------------------------------------------------------------------- output
def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def method_keys(row) -> set[str]:
    return {k for k in row if k.startswith("b1_") and not k.endswith("_exact")}


def run_rate(ds, split, files, enc, dec, out_path: Path, workers, batch, blob_root, keep, resume, rows_limit, keys):
    """two_pool over `files` in batches; checkpoint <out>.partial after each batch; --resume reuses its rows.
    Returns (rows of `files` in the given order, path of the checkpoint)."""
    from fresh_verify import two_pool
    part = out_path.with_name(out_path.name + ".partial")
    done = {}
    if resume and part.exists():
        skipped = 0
        for r in read_jsonl(part):
            same = (r.get("file") in files and "error" not in r and "decode_error" not in r
                    and int(r.get("_rows_limit") or 0) == int(rows_limit or 0) and method_keys(r) == set(keys))
            if same:
                done[r["file"]] = r
            else:
                skipped += 1
        print(f"resume: {len(done)} files taken from {part.name} ({skipped} rows not reusable: other file set, keys,"
              f" --rows, or failed)", flush=True)
    elif resume:
        print(f"resume: no {part.name}; running every file", flush=True)
    todo = [f for f in files if f not in done]
    rows = dict(done)
    t0 = time.time()
    for s in range(0, len(todo), batch):
        jobs = [(ds, split, f) for f in todo[s:s + batch]]
        rows.update(two_pool(jobs, enc, dec, workers=min(workers, len(jobs)), blob_root=str(blob_root), keep=keep))
        write_jsonl(part, [rows[f] for f in files if f in rows])
        print(f"[{min(s + batch, len(todo))}/{len(todo)}] {time.time() - t0:.0f}s  (checkpoint {part.name})",
              flush=True)
    return [rows[f] for f in files], part


def finalize_rows(out_path: Path, new_rows: list[dict], all_files: list[str], full_run: bool):
    """Full run: the new rows are the file. Subset run: merge into the existing file (rows of the re-run files are
    replaced, the others kept), ordered by the registry list; rows of ids no longer in the registry are dropped."""
    if full_run:
        return new_rows, dict(mode="replace", rows=len(new_rows))
    old = {r["file"]: r for r in read_jsonl(out_path)}
    new = {r["file"]: r for r in new_rows}
    known = set(all_files)
    merged = {**old, **new}
    out = [merged[f] for f in all_files if f in merged]
    kept = [f for f in old if f not in new and f in known]
    info = dict(mode="merge", rows=len(out), replaced=sum(f in old for f in new), added=sum(f not in old for f in new),
                kept=len(kept), dropped_not_in_registry=sorted(f for f in old if f not in known))
    ok_new = [r for r in new_rows if "error" not in r]
    ok_old = [old[f] for f in kept if "error" not in old[f]]
    if ok_new and ok_old:
        kn, ko = set.union(*map(method_keys, ok_new)), set.union(*map(method_keys, ok_old))
        if kn != ko:
            info["warning_key_sets_differ"] = dict(only_new=sorted(kn - ko), only_kept=sorted(ko - kn))
        ln = {int(r.get("_rows_limit") or 0) for r in ok_new}
        lo = {int(r.get("_rows_limit") or 0) for r in ok_old}
        if ln != lo:
            info["warning_rows_limit_differ"] = dict(new=sorted(ln), kept=sorted(lo))
    for w in [k for k in info if k.startswith("warning")]:
        print(f"MERGE WARNING {w}: {info[w]}", flush=True)
    return out, info


def write_meta(path: Path, meta: dict, info: dict, subset, wall_s: float, workers: int):
    """meta.json = settings of the last run + the list of runs that produced the rows ("runs")."""
    runs = []
    if info.get("mode") == "merge" and path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            old = {}
        runs = old.get("runs") or ([dict(files=old.get("files"), wall_s=old.get("wall_s"),
                                         note="earlier full run (before run history was recorded)")] if old else [])
    runs.append(dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), files=list(subset) if subset else "all",
                     wall_s=round(wall_s, 1), workers=workers, result=info))
    meta = dict(meta, files=info["rows"], runs=runs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, indent=1), encoding="utf-8")


def versions():
    import platform
    v = dict(python=platform.python_version(), numpy=np.__version__, zstandard=zstd.__version__,
             libzstd=".".join(map(str, zstd.ZSTD_VERSION)))
    try:
        import blosc2
        v.update(blosc2=blosc2.__version__, c_blosc2=str(blosc2.blosclib_version))
    except Exception:
        pass
    try:
        import pyarrow
        v.update(pyarrow=pyarrow.__version__)
    except Exception:
        pass
    v["lzma"] = "CPython stdlib lzma (liblzma bundled with the interpreter)"
    return v


def summarize(rows, keys, label="console only: per-file min"):
    ok_rows = [r for r in rows if "error" not in r]
    print(f"files {len(rows)}  encoded {len(ok_rows)}  errors {len(rows) - len(ok_rows)}")
    for key in keys:
        have = [r for r in ok_rows if key in r]
        ex = [r for r in have if r.get(key + "_exact")]
        N = sum(r["n"] for r in ex)
        br = sum(r[key] for r in ex) / N if N else float("nan")
        print(f"{key:28s} exact {len(ex)}/{len(have)}  {br:.4f} B/rec (exact files)")
    best = []
    for r in ok_rows:
        c = [r[k] for k in keys if k in r and r.get(k + "_exact")]
        if c:
            best.append((min(c), r["n"]))
    if best:
        print(f"{label:28s} {sum(b for b, _ in best) / sum(n for _, n in best):.4f} B/rec "
              f"over {len(best)} files")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("split")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--files", default="", help="comma-separated subset of file ids (rate mode: merged into the "
                                                "existing jsonl, other rows kept)")
    ap.add_argument("--keys", default="", help="comma-separated subset of keys (timing, or smoke with --out-dir)")
    ap.add_argument("--batch", type=int, default=0, help="files per encode/decode pool pair (default 4*workers)")
    ap.add_argument("--out-dir", default="",
                    help=f"write here instead of results/<ds>/<split>/{{baselines,{TIMING_DIR}}}")
    ap.add_argument("--blob-root", default="", help="temporary archives (default work/blobs/b1_generic)")
    ap.add_argument("--keep", action="store_true", help="keep the archives")
    ap.add_argument("--resume", action="store_true",
                    help="continue an interrupted run (rate: rows of b1_generic.jsonl.partial; timing: skip pairs "
                         "already measured exactly with the same settings)")
    ap.add_argument("--rows", type=int, default=0, help="smoke only: first N records (needs --out-dir)")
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
    keys = list(dict.fromkeys(a.keys.split(","))) if a.keys else list(KEYS)
    bad = [k for k in keys if k not in KEYS]
    if bad:
        raise SystemExit(f"unknown keys: {bad}")
    if a.rows and not a.out_dir:
        raise SystemExit("--rows is for smoke runs: give --out-dir")
    if a.keys and not a.out_dir and not a.timing:
        raise SystemExit("--keys in rate mode is for smoke runs: give --out-dir")
    base = Path(a.out_dir) if a.out_dir else ROOT / "results" / a.dataset / a.split
    if a.timing:
        n_flag = run_timing(a.dataset, a.split, files, all_files, keys, lambda t, k: encode_archive(t, k)[0],
                            decode_archive, a.reps, a.warmup, a.pin, base / TIMING_DIR, a.rows, a.resume)
        raise SystemExit(1 if n_flag else 0)
    blob_root = Path(a.blob_root) if a.blob_root else ROOT / "work" / "blobs" / "b1_generic"
    batch = a.batch or 4 * a.workers
    enc = partial(encode_fn, keys=keys, rows=a.rows)
    dec = partial(decode_fn, keys=keys, rows=a.rows)
    od = base / "baselines"
    out_path = od / "b1_generic.jsonl"
    t0 = time.time()
    out, part = run_rate(a.dataset, a.split, files, enc, dec, out_path, a.workers, batch, blob_root, a.keep, a.resume,
                         a.rows, keys)
    full = files == all_files
    final, info = finalize_rows(out_path, out, all_files, full)
    write_jsonl(out_path, final)
    meta = dict(script="bench/baselines_b1.py", dataset=a.dataset, split=a.split,
                keys={k: dict(layout=v[0], codec=v[1], **v[2]) for k, v in KEYS.items() if k in keys},
                rows_limit=a.rows, versions=versions(),
                charged="magic+ids+n+F+dtype codes+names+frame blob (common_frames)+section table+sections",
                exactness="fresh_verify.two_pool: decode in a new process pool, bitwise words+dtype+names+frames")
    write_meta(od / "b1_generic.meta.json", meta, info, None if full else files, time.time() - t0, a.workers)
    part.unlink(missing_ok=True)
    print(f"wrote {out_path} ({info})", flush=True)
    summarize(final, keys)


if __name__ == "__main__":
    main()
