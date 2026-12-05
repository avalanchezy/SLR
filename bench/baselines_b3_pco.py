"""B3: Pcodec per column + the shared discrete route (PROTOCOL 3.2 B3, 3.3), complete files, fresh-process exactness.

pcodec 1.0.4 (PROTOCOL_CHANGES C1: 1.1.0 needs a Rust sdist build). Every key below is the size of one real
container file that bench/fresh_verify.two_pool decodes in a NEW process pool and compares bitwise with the
source re-loaded through adapters/registry.py (names, dtypes, every column word, frame table).

Container (every method of B3 and B7 uses it; helpers are imported by bench/baselines_b7.py):
  "B37" | codec id (1 B) | discrete route id (1 B) | n uvarint | F uvarint | dtype code per field (F B)
  | names (uvarint length + utf-8 each) | frame flag (1 B) [+ uvarint length + bench/common_frames.frames_blob]
  | sections, each uvarint length + payload: float-column sections first (field order), then discrete sections.

Float columns (kind 'f'), one pco standalone stream per column (pcodec default compression level 8, delta Auto):
  b3_pco_auto_plus_discrete        ModeSpec.auto()                                   (HEADLINE)
  b3_pco_classic_plus_discrete     ModeSpec.classic()
  b3_pco_floatmult_plus_discrete   ablation: ModeSpec.try_float_mult(base) where the column has a decimal lattice
                                   (rule below), ModeSpec.auto() on the other float columns
  b3_pco_floatquant_plus_discrete  ablation: ModeSpec.try_float_quant(k), k = trailing zero mantissa bits common
                                   to every value (k >= 1), ModeSpec.auto() on the other float columns
  b3_pco_intmult_allcols           ablation: floats ModeSpec.auto(); EVERY integer column by pco with
                                   ModeSpec.try_int_mult(g), g = gcd(x - min x) >= 2, else auto (8-bit columns
                                   with enable_8_bit). This replaces the shared discrete route, hence the name.
  <key>_floats (informational, float sections only) are reported for the four float variants; _float_col_bytes =
  {variant: {field name: section bytes incl. length prefix}} gives the per-column split (diagnostic).
FloatMult base rule (fixed before any run, no tuning): over a deterministic strided sample (<= 262,144 finite
values) find, for k = 0..K (K = 7 for f32, 15 for f64), the admitted share of values x with
fl(rint(x*10^k) / 10^k) == x bitwise (division in the column's own precision; |code| < 2^24 / 2^53).
Applicable iff the best share >= 0.5; k* = smallest k whose share is within 1e-3 of the best; base =
g / 10^k*, g = gcd of the admitted codes over the WHOLE column.
pcodec 1.0.4's Python ModeSpec offers auto(), classic(), try_float_mult(base), try_float_quant(k),
try_int_mult(base) and try_dict(); all three modes the protocol names are therefore forcible (try_dict is not in
the protocol and is not run). A forced mode pco refuses (InvalidArgument) is recorded in _<variant>_params and
that column falls back to auto(); _forced_<variant> counts the columns actually coded with the forced mode.
"our codes -> pco" (PROTOCOL B3; DESIGN g10 / Theta-7: SLR's division-replay root codes coded by pco) is not a
separate run here. It is SUBSUMED by SLR-L1-pco, not identical to it: under the frozen pco Policy every L1 root code
stream goes through src/slr/backends.encode_stream, which keeps the smallest of raw / zstd / zstd-shuffled / pco
per stream, and 8-bit or empty streams can never use pco (_encode_with returns None for them). SLR-L1-pco is
therefore a LOWER bound on a pco-only coding of the same codes. Per-field comparison with pco on the raw floats:
slr-l1-pco reports fields[].bytes (route LAT/LATD) vs _float_col_bytes here. See PROTOCOL_CHANGES (B3/B7 entry).

Shared discrete route (PROTOCOL 3.3) over the integer fields (kind 'u'/'i'):
  route 0 typesplit_zstd9: fields grouped by width (1, 2, 4, 8 B, field order inside a group), each group's
          byte-shuffled concatenation coded by zstd-9;
  route 1 pco_auto: one pco standalone stream per integer field, ModeSpec.auto() (8-bit: enable_8_bit=True).
  Choice: datasets with DESIGN data (PROTOCOL 1 item 2 and 2 D11: nuscenes->development, radarscenes->fit, imu->fit3,
  radarscenes_odo/full->fit, synthetic->planted; the D11 corpus is DESIGN and its other splits null/cycles/permuted
  share the planted integer fields) use the route with the smaller pooled bytes on the DESIGN split, computed once
  and cached in <out_root>/<dataset>/_b3b7_discrete_route.json. Datasets without DESIGN data choose per file
  (smaller of the two; the 1-byte route id is in every container anyway). Both route sizes are reported per file
  (_disc_typesplit_zstd9, _disc_pco_auto) so any other rule can be recomputed.

python -B bench/baselines_b3_pco.py <dataset> <split> [--workers 6] [--files a,b] [--limit N]
                                    [--out-root results] [--blob-root work/b3b7_blobs] [--keep]
Writes <out_root>/<dataset>/<split>/baselines/b3_pco.jsonl (one row per file; failed files as {file, error}).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "adapters", ROOT / "bench"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

Z9 = zstd.ZstdCompressor(level=9)
UZ = zstd.ZstdDecompressor()
MAGIC = b"B37"
DTYPES = [np.dtype(d) for d in ("<u1", "<i1", "<u2", "<i2", "<u4", "<i4", "<u8", "<i8", "<f4", "<f8")]
ROUTE_NAMES = {0: "typesplit_zstd9", 1: "pco_auto", 2: "pco_intmult"}
DESIGN_SPLIT = {"nuscenes": "development", "radarscenes": "fit", "imu": "fit3",
                "radarscenes_odo": "fit", "radarscenes_full": "fit", "synthetic": "planted"}
CODEC = {"b3_pco_auto_plus_discrete": 1, "b3_pco_classic_plus_discrete": 2, "b3_pco_floatmult_plus_discrete": 3,
         "b3_pco_floatquant_plus_discrete": 4, "b3_pco_intmult_allcols": 5}
SAMPLE_MAX = 1 << 18


# ----------------------------------------------------------------------------------------------- byte helpers
def uv(x: int) -> bytes:
    out = bytearray()
    while True:
        b = x & 0x7F
        x >>= 7
        if x:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


class Reader:
    def __init__(self, buf: bytes):
        self.b, self.o = buf, 0

    def u8(self) -> int:
        v = self.b[self.o]
        self.o += 1
        return v

    def uv(self) -> int:
        x = s = 0
        while True:
            c = self.u8()
            x |= (c & 0x7F) << s
            if not c & 0x80:
                return x
            s += 7

    def take(self, n: int) -> bytes:
        v = self.b[self.o:self.o + n]
        if len(v) != n:
            raise ValueError("truncated container")
        self.o += n
        return v

    def lbytes(self) -> bytes:
        return self.take(self.uv())


def lb(b: bytes) -> bytes:
    return uv(len(b)) + b


def le(c) -> np.ndarray:
    c = np.ascontiguousarray(c)
    return c.astype(c.dtype.newbyteorder("<"), copy=False) if c.dtype.itemsize > 1 else c


def dt_code(dt) -> int:
    d = np.dtype(dt).newbyteorder("<") if np.dtype(dt).itemsize > 1 else np.dtype(dt)
    for i, x in enumerate(DTYPES):
        if d == x:
            return i
    raise TypeError(f"unsupported dtype {dt}")


def shuf(a: np.ndarray) -> bytes:
    a = le(a)
    w = a.dtype.itemsize
    return a.view(np.uint8).reshape(-1, w).T.copy().tobytes() if w > 1 else a.tobytes()


def unshuf(b: bytes, dt: np.dtype, n: int) -> np.ndarray:
    w = dt.itemsize
    if w == 1:
        return np.frombuffer(b, dt, n).copy()
    return np.frombuffer(b, np.uint8, n * w).reshape(w, n).T.copy().reshape(-1).view(dt)


def float_idx(t) -> list:
    return [i for i, c in enumerate(t.cols) if c.dtype.kind == "f"]


def disc_idx(t) -> list:
    return [i for i, c in enumerate(t.cols) if c.dtype.kind in "iu"]


# ------------------------------------------------------------------------------------------------- container
def pack(t, codec_id: int, route_id: int, sections: list) -> tuple:
    """-> (container bytes, header bytes incl. frame table, frame-table bytes charged)."""
    from common_frames import frames_blob
    h = MAGIC + bytes([codec_id, route_id]) + uv(t.n) + uv(t.F) + bytes(dt_code(c.dtype) for c in t.cols)
    h += b"".join(lb(nm.encode("utf-8")) for nm in t.names)
    fr = 0
    if t.frames is None:
        h += b"\x00"
    else:
        fb = frames_blob(t.frames)
        fr = len(lb(fb))
        h += b"\x01" + lb(fb)
    return h + b"".join(lb(s) for s in sections), len(h), fr


def unpack(buf: bytes) -> dict:
    from common_frames import frames_decode
    r = Reader(buf)
    if r.take(3) != MAGIC:
        raise ValueError("bad magic")
    codec_id, route_id = r.u8(), r.u8()
    n, F = r.uv(), r.uv()
    dts = [DTYPES[r.u8()] for _ in range(F)]
    names = [r.lbytes().decode("utf-8") for _ in range(F)]
    frames = frames_decode(r.lbytes()) if r.u8() else None
    secs = []
    while r.o < len(buf):
        secs.append(r.lbytes())
    return dict(codec=codec_id, route=route_id, n=n, dtypes=dts, names=names, frames=frames, sections=secs)


def same_table(d: dict, cols: list, t) -> bool:
    """Bitwise comparison of a decoded table (names, dtypes, words, frames) with the source table."""
    if d["names"] != list(t.names) or len(cols) != t.F or d["n"] != t.n:
        return False
    for c, s in zip(cols, t.cols):
        s = le(s)
        if c is None or c.dtype != s.dtype or c.size != s.size:
            return False
        if not np.array_equal(np.ascontiguousarray(c).view(np.uint8), s.view(np.uint8)):
            return False
    if (d["frames"] is None) != (t.frames is None):
        return False
    if t.frames is not None and not np.array_equal(np.asarray(d["frames"]).astype(np.uint64),
                                                   np.asarray(t.frames).astype(np.uint64)):
        return False
    return True


# ------------------------------------------------------------------------------------------- pco primitives
def pco_enc(a: np.ndarray, cfg) -> bytes:
    from pcodec import standalone as pco
    a = le(a)
    if a.size == 0:
        return b""
    return pco.simple_compress(a, cfg)


def pco_dec(b: bytes, dt: np.dtype, n: int) -> np.ndarray:
    from pcodec import standalone as pco
    if n == 0:
        if b:
            raise ValueError("non-empty section for an empty column")
        return np.zeros(0, dt)
    out = pco.simple_decompress(b)
    out = np.ascontiguousarray(out)
    if out.dtype.itemsize != dt.itemsize or out.size != n:
        raise ValueError(f"pco stream has {out.dtype} x {out.size}, expected {dt} x {n}")
    return out.view(dt)


def cfg_auto(a: np.ndarray):
    from pcodec import ChunkConfig
    return ChunkConfig(enable_8_bit=True) if a.dtype.itemsize == 1 else ChunkConfig()


# ------------------------------------------------------------------------------------------ discrete route
def int_gcd(c: np.ndarray) -> int:
    """gcd of (x - min x) over the column, exact for every integer width (uint64 wrap-around difference)."""
    if c.size == 0:
        return 0
    signed = c.dtype.kind == "i"
    w = c.astype(np.int64) if signed else c.astype(np.uint64)
    with np.errstate(all="ignore"):
        d = (w - w.min()).view(np.uint64) if signed else (w - w.min())
    return int(np.gcd.reduce(d))


def enc_discrete(t, route: int) -> tuple:
    """-> (sections, info). route 0 typesplit zstd-9, 1 pco auto per field, 2 pco IntMult per field."""
    from pcodec import ChunkConfig, ModeSpec
    di = disc_idx(t)
    secs, info = [], {}
    if route == 0:
        for w in (1, 2, 4, 8):
            g = [i for i in di if t.cols[i].dtype.itemsize == w]
            if g:
                secs.append(Z9.compress(b"".join(shuf(t.cols[i]) for i in g)))
    elif route == 1:
        for i in di:
            secs.append(pco_enc(t.cols[i], cfg_auto(t.cols[i])))
    elif route == 2:
        forced = 0
        for i in di:
            c = le(t.cols[i])
            g = int_gcd(c)
            if g >= 2:
                cfg = ChunkConfig(mode_spec=ModeSpec.try_int_mult(g), enable_8_bit=c.dtype.itemsize == 1)
                forced += 1
                info[t.names[i]] = g
            else:
                cfg = cfg_auto(c)
            secs.append(pco_enc(c, cfg))
        info["_forced"] = forced
    else:
        raise ValueError(route)
    return secs, info


def dec_discrete(route: int, dts: list, n: int, secs: list) -> dict:
    """-> {field index: column}; consumes exactly the discrete sections."""
    di = [i for i, d in enumerate(dts) if d.kind in "iu"]
    out = {}
    if route == 0:
        groups = [[i for i in di if dts[i].itemsize == w] for w in (1, 2, 4, 8)]
        groups = [g for g in groups if g]
        if len(secs) != len(groups):
            raise ValueError("discrete section count")
        for g, s in zip(groups, secs):
            w = dts[g[0]].itemsize
            raw = UZ.decompress(s, max_output_size=max(1, n * w * len(g)))
            if len(raw) != n * w * len(g):
                raise ValueError("typesplit group size")
            for k, i in enumerate(g):
                out[i] = unshuf(raw[k * n * w:(k + 1) * n * w], dts[i], n)
    elif route in (1, 2):
        if len(secs) != len(di):
            raise ValueError("discrete section count")
        for i, s in zip(di, secs):
            out[i] = pco_dec(s, dts[i], n)
    else:
        raise ValueError(route)
    return out


def disc_sizes(dataset, split, fid) -> dict:
    """Bytes of both shared routes (sections incl. their length prefixes) for one file."""
    import registry
    t = registry.load(dataset, split, fid)
    return {r: sum(len(lb(s)) for s in enc_discrete(t, r)[0]) for r in (0, 1)}


def _design_job(args):
    ds, sp, fid = args
    return fid, disc_sizes(ds, sp, fid)


def route_for_dataset(dataset: str, out_root: Path, workers: int, log=print):
    """Dataset-level route chosen on DESIGN data (cached); None -> choose per file (no DESIGN split)."""
    sp = DESIGN_SPLIT.get(dataset)
    if sp is None:
        return None, "per-file (dataset has no DESIGN split)"
    import registry
    try:
        files = registry.list_files(dataset, sp)
    except Exception as e:  # adapter without that split
        log(f"discrete route: DESIGN split {dataset}/{sp} unavailable ({type(e).__name__}: {e}); per-file")
        return None, f"per-file (DESIGN split {sp} unavailable)"
    if not files:
        return None, f"per-file (DESIGN split {sp} empty)"
    cache = out_root / dataset / "_b3b7_discrete_route.json"
    if cache.exists():
        try:
            c = json.loads(cache.read_text(encoding="utf-8"))
        except ValueError:  # being written by a concurrent run: recompute (same deterministic answer)
            c = {}
        if c.get("design_split") == sp and c.get("files") == list(files):
            return int(c["route"]), f"design:{sp}"
    from multiprocessing import Pool
    with Pool(max(1, min(workers, len(files)))) as p:
        res = dict(p.map(_design_job, [(dataset, sp, f) for f in files]))
    tot = {r: sum(res[f][r] for f in files) for r in (0, 1)}
    route = 0 if tot[0] <= tot[1] else 1
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(dict(dataset=dataset, design_split=sp, files=list(files), route=route,
                                     route_name=ROUTE_NAMES[route],
                                     pooled_bytes={ROUTE_NAMES[r]: tot[r] for r in (0, 1)},
                                     per_file={f: {ROUTE_NAMES[r]: res[f][r] for r in (0, 1)} for f in files},
                                     rule="PROTOCOL 3.3: smaller pooled bytes over the DESIGN split, once per dataset",
                                     date=time.strftime("%Y-%m-%d %H:%M:%S")), indent=1), encoding="utf-8")
    os.replace(tmp, cache)  # atomic: B3 and B7 may run concurrently on the same dataset
    log(f"discrete route {dataset}: {ROUTE_NAMES[route]} (DESIGN {sp}: "
        f"typesplit {tot[0]} B vs pco {tot[1]} B over {len(files)} files)")
    return route, f"design:{sp}"


def pick_route(mode: str, dataset: str, out_root: Path, workers: int):
    if mode == "design":
        return route_for_dataset(dataset, out_root, workers)
    if mode == "perfile":
        return None, "per-file (forced by --route perfile)"
    r = {v: k for k, v in ROUTE_NAMES.items()}[mode]
    return r, f"fixed {mode} (forced by --route)"


def discrete_for_file(t, route_choice):
    """-> (route id, sections, extra) for the shared route; both candidates are measured and reported."""
    cand = {r: enc_discrete(t, r)[0] for r in (0, 1)}
    size = {r: sum(len(lb(s)) for s in cand[r]) for r in (0, 1)}
    route = route_choice if route_choice is not None else (0 if size[0] <= size[1] else 1)
    extra = {"_disc_typesplit_zstd9": size[0], "_disc_pco_auto": size[1], "_discrete_route": ROUTE_NAMES[route],
             "_discrete_bytes": size[route], "_n_int_cols": len(disc_idx(t))}
    return route, cand[route], extra


# ------------------------------------------------------------------------------------------- float modes
def decimal_base(c: np.ndarray):
    """FloatMult base by the fixed decimal-lattice rule (module docstring) -> (base or None, info)."""
    x = le(c)
    f32 = x.dtype.itemsize == 4
    ut = np.uint32 if f32 else np.uint64
    fin = np.isfinite(x)
    xs = x[fin]
    if xs.size == 0:
        return None, {"share": 0.0}
    s = xs[:: max(1, xs.size // SAMPLE_MAX)]
    kmax, lim = (7, 2.0 ** 24) if f32 else (15, 2.0 ** 53)

    def admit(v, k):
        p = 10.0 ** k
        with np.errstate(all="ignore"):
            code = np.rint(v.astype(np.float64) * p)
            ok = np.abs(code) < lim
            code = np.where(ok, code, 0.0)
            back = (code.astype(np.float32) / np.float32(p)) if f32 else (code / p)
        return ok & (back.view(ut) == v.view(ut)), code

    share = [float(admit(s, k)[0].mean()) for k in range(kmax + 1)]
    best = max(share)
    if best < 0.5:
        return None, {"share": round(best, 6)}
    k = min(k for k in range(kmax + 1) if share[k] >= best - 1e-3)
    adm, code = admit(xs, k)
    ci = np.abs(code[adm]).astype(np.int64)
    ci = ci[ci > 0]
    g = int(np.gcd.reduce(ci)) if ci.size else 1
    g = max(g, 1)
    return g / 10.0 ** k, {"k": k, "gcd": g, "share": round(share[k], 6)}


def quant_bits(c: np.ndarray) -> int:
    """Trailing zero mantissa bits common to every value (FloatQuant k); mantissa width if all are zero."""
    x = le(c)
    if x.itemsize == 4:
        m = x.view(np.uint32) & np.uint32((1 << 23) - 1)
        width = 23
    else:
        m = x.view(np.uint64) & np.uint64((1 << 52) - 1)
        width = 52
    v = int(np.bitwise_or.reduce(m)) if m.size else 0
    return width if v == 0 else (v & -v).bit_length() - 1


def float_sections(t, variant: str) -> tuple:
    """pco stream per float column for one variant -> (sections, info)."""
    from pcodec import ChunkConfig, ModeSpec
    secs, info, forced = [], {}, 0
    for i in float_idx(t):
        c = le(t.cols[i])
        cfg, is_forced = ChunkConfig(), False
        if variant == "classic":
            cfg = ChunkConfig(mode_spec=ModeSpec.classic())
        elif variant == "floatmult":
            base, inf = decimal_base(c)
            if base is not None:
                cfg, is_forced = ChunkConfig(mode_spec=ModeSpec.try_float_mult(base)), True
                inf["base"] = base
            info[t.names[i]] = inf
        elif variant == "floatquant":
            k = quant_bits(c)
            if k >= 1:
                cfg, is_forced = ChunkConfig(mode_spec=ModeSpec.try_float_quant(k)), True
            info[t.names[i]] = {"k": k}
        try:
            s = pco_enc(c, cfg)
            forced += is_forced
        except Exception as e:  # a forced mode pco refuses: recorded, column falls back to Auto
            if not is_forced:
                raise
            info[t.names[i]]["refused"] = f"{type(e).__name__}: {e}"[:200]
            s = pco_enc(c, ChunkConfig())
        secs.append(s)
    info["_forced"] = forced
    return secs, info


# ------------------------------------------------------------------------------------------ encode / decode
def encode_b3(dataset, split, fid, bd: Path, route_choice=None, route_rule=""):
    import registry
    t0 = time.time()
    t = registry.load(dataset, split, fid)
    route, dsecs, extra = discrete_for_file(t, route_choice)
    sizes, col_bytes = {}, {}
    fnames = [t.names[i] for i in float_idx(t)]
    extra.update(n=t.n, _raw_bytes=t.bytes_raw(), _n_float_cols=len(fnames), _discrete_rule=route_rule)
    for variant, key in (("auto", "b3_pco_auto_plus_discrete"), ("classic", "b3_pco_classic_plus_discrete"),
                         ("floatmult", "b3_pco_floatmult_plus_discrete"),
                         ("floatquant", "b3_pco_floatquant_plus_discrete")):
        fsecs, info = float_sections(t, variant)
        blob, hdr, fr = pack(t, CODEC[key], route, fsecs + dsecs)
        (bd / f"{key}.b37").write_bytes(blob)
        sizes[key] = len(blob)
        extra[key.replace("_plus_discrete", "_floats")] = sum(len(lb(s)) for s in fsecs)
        col_bytes[variant] = {nm: len(lb(s)) for nm, s in zip(fnames, fsecs)}
        if variant == "auto":
            fsecs_auto = fsecs
            extra.update(_header_bytes=hdr, _frames_bytes=fr)
        if variant in ("floatmult", "floatquant"):
            extra[f"_forced_{variant}"] = info.pop("_forced")
            extra[f"_{variant}_params"] = info
    isecs, iinfo = enc_discrete(t, 2)
    blob, _, _ = pack(t, CODEC["b3_pco_intmult_allcols"], 2, fsecs_auto + isecs)
    (bd / "b3_pco_intmult_allcols.b37").write_bytes(blob)
    sizes["b3_pco_intmult_allcols"] = len(blob)
    extra["_forced_intmult"] = iinfo.pop("_forced")
    extra["_intmult_params"] = iinfo
    extra["_float_col_bytes"] = col_bytes
    extra["_encode_s"] = round(time.time() - t0, 3)
    return dict(sizes=sizes, extra=extra)


def decode_container(buf: bytes, float_decoder, one_float_section: bool = False) -> tuple:
    """Generic decode: float sections via float_decoder(d, fi, secs) -> {i: col}; discrete via the route.
    Float sections: one per float column, or a single one (row-interleaved layout) if one_float_section."""
    d = unpack(buf)
    fi = [i for i, dt in enumerate(d["dtypes"]) if dt.kind == "f"]
    nfs = (1 if fi else 0) if one_float_section else len(fi)
    fcols = float_decoder(d, fi, d["sections"][:nfs])
    dcols = dec_discrete(d["route"], d["dtypes"], d["n"], d["sections"][nfs:])
    cols = [fcols.get(i, dcols.get(i)) for i in range(len(d["dtypes"]))]
    return d, cols


def _pco_floats(d, fi, secs):
    if len(secs) != len(fi):
        raise ValueError("float section count")
    return {i: pco_dec(s, d["dtypes"][i], d["n"]) for i, s in zip(fi, secs)}


def decode_b3(dataset, split, fid, bd: Path):
    import registry
    t = registry.load(dataset, split, fid)
    flags = {}
    for key in CODEC:
        p = bd / f"{key}.b37"
        if not p.exists():
            continue
        try:
            d, cols = decode_container(p.read_bytes(), _pco_floats)
            flags[key] = same_table(d, cols, t) and d["codec"] == CODEC[key]
        except Exception as e:  # a failed decode is a non-exact file, never a crash of the pool
            print(f"{fid} {key} decode failed: {type(e).__name__}: {e}", flush=True)
            flags[key] = False
    return flags


# ------------------------------------------------------------------------------------------------- driver
def write_rows(rows: dict, files: list, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for fid in files:
            if fid in rows:
                f.write(json.dumps(rows[fid]) + "\n")


def summarize(rows: dict, keys: list, log=print):
    ok = [r for r in rows.values() if "error" not in r]
    N = sum(r["n"] for r in ok)
    log(f"files {len(rows)} encoded {len(ok)} errors {len(rows) - len(ok)} records {N}")
    for k in keys:
        rr = [r for r in ok if k in r]
        tot = sum(r[k] for r in rr)
        if k.endswith("_floats"):
            log(f"{k:36s} {tot / max(N, 1):10.4f} B/rec  (float sections only, informational)")
        else:
            ex = sum(bool(r.get(k + "_exact")) for r in rr)
            log(f"{k:36s} {tot / max(N, 1):10.4f} B/rec  exact {ex}/{len(rr)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("split")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--files", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-root", default=str(ROOT / "results"))
    ap.add_argument("--blob-root", default=str(ROOT / "work" / "b3b7_blobs"))
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--route", default="design", choices=["design", "perfile", "typesplit_zstd9", "pco_auto"],
                    help="shared discrete route: design = PROTOCOL 3.3 rule (default); others for smoke tests")
    a = ap.parse_args()
    import pcodec
    import registry
    from fresh_verify import two_pool
    out_root = Path(a.out_root)
    files = registry.list_files(a.dataset, a.split)
    if a.files:
        want = set(a.files.split(","))
        missing = sorted(want - set(files))
        if missing:
            raise SystemExit(f"unknown file ids for {a.dataset}/{a.split}: {missing}")
        files = [f for f in files if f in want]
    if a.limit:
        files = files[: a.limit]
    print(f"B3 pcodec {pcodec.__version__} on {a.dataset}/{a.split}: {len(files)} files", flush=True)
    route, rule = pick_route(a.route, a.dataset, out_root, a.workers)
    print(f"discrete route rule: {rule} -> {ROUTE_NAMES.get(route, 'per-file')}", flush=True)
    jobs = [(a.dataset, a.split, f) for f in files]
    rows = two_pool(jobs, partial(encode_b3, route_choice=route, route_rule=rule), decode_b3, workers=a.workers,
                    blob_root=str(Path(a.blob_root) / "b3"), keep=a.keep)
    for r in rows.values():
        r["_pcodec_version"] = pcodec.__version__
    out = out_root / a.dataset / a.split / "baselines" / "b3_pco.jsonl"
    write_rows(rows, files, out)
    print("wrote", out)
    summarize(rows, list(CODEC) + [k.replace("_plus_discrete", "_floats") for k in CODEC if "plus_discrete" in k])


if __name__ == "__main__":
    main()
