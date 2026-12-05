"""B5: the Java bundle of the DeXOR repo (PROTOCOL 3.2), per float column + the shared discrete route (PROTOCOL 3.3).

Codecs (key prefix b5_<codec>): gorilla, chimp, chimp128, elf, elfplus, camel, dexor, alpjava = the DeXOR repo
(baselines/src/DeXOR @ 06128b3), run through its own factory (AlgorithmsManager, type "double", default settings,
no config file); f32 columns are widened to f64 (the bundle codes doubles only) and the row carries
<key>_widened = true. elfofficial = the official Elf repo (baselines/src/elf @ 64e0d60) as a cross-check: its
single-precision path (ElfCompressor32) on f32 columns and its double path (ElfCompressor) on f64 columns, no
widening, in blocks of 1000 values as in the repo's own test harness (its encoder has a fixed 5000/10000-byte buffer).

Java: the JDK + javac in the creatis env (Zulu 17.0.21.1), sources compiled with `javac --release 8` (Java 8 API and
class files; no Java 8 runtime is available, so the JVM is 17). The repo's Maven build fails at 06128b3
(Experiment/TsfileTestBuilder.java imports org.apache.tsfile, whose dependency is commented out in pom.xml), so
`build` compiles the codec packages only (algorithms/** reachable from AlgorithmsManager, utils, enums); no source
file is edited. Harness: bench/java/src/b5/*.java (see B5.java for the I/O-layer note and the commands).

Archive charged per codec and file (one real file, <codec>.b5, decoded in a fresh process):
  uvarint|schema| schema  uvarint|floats| floats  uvarint|discrete| discrete  frames
  schema   = uvarint n, uvarint F, route byte, has-frames byte, per field: dtype code byte, uvarint |name|, name
  floats   = the JVM container (per float column: uvarint |stream| + codec stream)
  discrete = the PROTOCOL 3.3 route over the non-float fields, chosen once per dataset (see route_for_dataset):
             'typesplit' = per width group (1,2,4,8 B): uvarint |blob| + zstd-9(byte-shuffled fields), as
                           bench/baselines_alp.py; 'perfield' = per field: tag byte + uvarint |blob| + min of
                           zstd-9(raw), zstd-9(shuffled), pco Auto (>=16-bit fields), as bench/baselines_alp.py
  frames   = bench/common_frames.frames_blob (varint + zstd-9), empty when the table has no frame table
Keys: b5_<codec>_floats (float section only, informational) and b5_<codec>_plus_discrete (complete file); each
gets _exact from a decode in a NEW process pool (bench/fresh_verify.two_pool), which runs a separate JVM to decode
the float section and compares every record word bitwise with the source re-loaded through adapters/registry.py
(f32 fields: the decoded doubles are narrowed to f32 and compared as f32 words = the record as defined).

Usage (from the project root, creatis python):
  python -B bench/baselines_b5_java.py build
  python -B bench/baselines_b5_java.py selftest
  python -B bench/baselines_b5_java.py rate <dataset> <split> --workers 4 [--files a,b] [--codecs ...]
                                           [--batch 16] [--resume] [--merge]
  python -B bench/baselines_b5_java.py timing <dataset> <split> [--files a,b] [--reps 5] [--warmup 3] [--cpu 2]
Outputs: results/<ds>/<split>/baselines/b5_java.jsonl (rows also appended to b5_java.jsonl.partial after every batch;
--resume continues from it; --files / --merge runs replace only their files / codec keys in an existing output, see
merge_row); timing: results/<ds>/<split>/timing/b5_<codec>.jsonl (one file per codec, rewritten by each timing run of
that codec). Every invocation uses its own scratch directory (run_<pid>_<time>), so runs on the same dataset/split do
not delete each other's files; two runs must still not write the same output file at the same time.
Timing runs on Windows (no JDK in WSL, no password-less sudo): the JVM is started with `cmd start /affinity` on one
logical CPU (default 2), -XX:+UseSerialGC, JIT warm-up = 3 full passes (PROTOCOL B5), 5 timed repetitions; on a
timeout the whole process tree (cmd + java) is killed with `taskkill /T /F`.

Row states per codec <c> (key K = b5_<c>_floats / b5_<c>_plus_discrete), mutually exclusive:
  ran, exact       K present, K_exact true
  ran, not exact   K present, K_exact false (decoded, but a float record word differs, _b5_<c>_record_mismatch_words
                   > 0, or, for plus_discrete only, the schema / discrete fields / frame table differ)
  failed           error_b5_<c> = 'encode: ...' | 'decode: ...' | 'file: ...' and NO K / K_exact / K_widened; the
                   encoded sizes of a decode failure are kept as _b5_<c>_floats_bytes_unverified /
                   _b5_<c>_plus_discrete_bytes_unverified (diagnostic only)
A whole-file failure (every codec of the run) is {file, error, codecs_run}. Decode diagnostics (all codecs):
_b5_<c>_record_mismatch_words / _b5_<c>_record_max_ulp = float record words that differ and their largest ULP distance
in the field's own precision (f32 ULPs for f4 fields, f64 ULPs for f8 fields); bundle codecs only:
_b5_<c>_f64_mismatch_words / _b5_<c>_f64_max_ulp = the same on the f64 words the bundle codes (widened f32 or f64).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "adapters"))
sys.path.insert(0, str(ROOT / "bench"))

from common_frames import frames_blob, frames_bytes, frames_decode  # noqa: E402
from fresh_verify import two_pool  # noqa: E402

def shuf(a):
    a = np.ascontiguousarray(a)
    return a.view(np.uint8).reshape(-1, a.dtype.itemsize).T.copy().tobytes() if a.dtype.itemsize > 1 else a.tobytes()


JAVA_HOME = Path(os.environ.get("B5_JAVA_HOME", os.environ.get("JAVA_HOME", "")))
JAVA = JAVA_HOME / "bin" / "java.exe"
JAVAC = JAVA_HOME / "bin" / "javac.exe"
DEXOR_SRC = ROOT / "baselines" / "src" / "DeXOR"
ELF_SRC = ROOT / "baselines" / "src" / "elf"
DEXOR_COMMIT = "06128b3df57cc1e8c53681231e235e22eb508c8d"
ELF_COMMIT = "64e0d6004be322d9d8eaf9931e371df202f1a0eb"
DEXOR_CLASSES = DEXOR_SRC / "target" / "b5-classes"
JBUILD = ROOT / "bench" / "java" / "build"
ELF_CLASSES = JBUILD / "elf-classes"
HARNESS_CLASSES = JBUILD / "harness-classes"
HARNESS_SRC = ROOT / "bench" / "java" / "src" / "b5"
M2 = ROOT / "envs" / "java" / "m2repo"
JARS = [M2 / "it/unimi/dsi/dsiutils/2.7.0/dsiutils-2.7.0.jar", M2 / "it/unimi/dsi/fastutil/8.5.8/fastutil-8.5.8.jar"]
CP = ";".join(str(p) for p in [HARNESS_CLASSES, DEXOR_CLASSES, ELF_CLASSES, *JARS])

BUNDLE = ["gorilla", "chimp", "chimp128", "elf", "elfplus", "camel", "dexor", "alpjava"]
CODECS = BUNDLE + ["elfofficial"]
JVM_RATE = ["-Xmx3g", "-XX:+UseSerialGC", "-XX:CICompilerCount=2"]
JVM_TIMING = ["-Xms3g", "-Xmx3g", "-XX:+UseSerialGC"]
DTYPES = ["u1", "i1", "u2", "i2", "u4", "i4", "u8", "i8", "f4", "f8"]
ROUTES = {"typesplit": 0, "perfield": 1, "none": 2}
DESIGN_SPLIT = {"nuscenes": "development", "radarscenes": "fit", "imu": "fit3", "radarscenes_odo": "fit",
                "radarscenes_full": "fit", "synthetic": "planted"}
Z9 = zstd.ZstdCompressor(level=9)
UZ = zstd.ZstdDecompressor()


# --------------------------------------------------------------------------- small helpers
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


def get_uvarint(a: bytes, pos: int):
    x = s = 0
    while True:
        b = a[pos]
        pos += 1
        x |= (b & 0x7F) << s
        if not b & 0x80:
            return x, pos
        s += 7


def take(a: bytes, pos: int):
    ln, pos = get_uvarint(a, pos)
    if pos + ln > len(a):
        raise ValueError("truncated section")
    return a[pos:pos + ln], pos + ln


def dcode(dt: np.dtype) -> str:
    return dt.kind + str(dt.itemsize) if dt.kind in "uif" else "?"


def load_table(dataset, split, fid, max_rows=0):
    """registry.load, optionally cut to the first max_rows records (whole frames) - smoke tests only."""
    import registry
    t = registry.load(dataset, split, fid)
    if not max_rows or t.n <= max_rows:
        return t
    from slr.codec import Table
    frames = None
    n = max_rows
    if t.frames is not None:
        cs = np.cumsum(np.asarray(t.frames, dtype=np.int64))
        k = max(1, int(np.searchsorted(cs, max_rows, side="right")))
        n = int(cs[k - 1])
        frames = np.asarray(t.frames)[:k].copy()
    return Table([np.ascontiguousarray(c[:n]) for c in t.cols], list(t.names), frames)


def _short_cmd(cmd) -> str:
    """The b5.B5 subcommand and its arguments (without java path, JVM flags and classpath)."""
    s = list(map(str, cmd))
    return " ".join(s[s.index("b5.B5"):] if "b5.B5" in s else s)[:300]


def run(cmd, timeout, cwd=None):
    try:  # java is the direct child here, so subprocess.run's timeout kill reaches the JVM itself
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"timed out after {timeout} s (JVM killed); cmd: {_short_cmd(cmd)}") from None
    if r.returncode != 0:
        out = r.stdout + r.stderr
        exc = [l.strip() for l in out.splitlines() if "Exception" in l or "Error" in l][:2]
        raise RuntimeError(f"exit {r.returncode}: {' | '.join(exc) if exc else out[-400:]} "
                           f"|| cmd: {_short_cmd(cmd)} || output tail: {out[-800:]}")
    return r


def run_tree(cmdline, timeout):
    """Run a command line whose real work happens in a grandchild (cmd /c start /b /wait java ...). On timeout the
    whole tree is killed (taskkill /T /F), so no JVM keeps running pinned to the timing CPU."""
    p = subprocess.Popen(cmdline, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        so, se = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        k = subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True, text=True)
        so, se = p.communicate()
        raise RuntimeError(f"timed out after {timeout} s; process tree of PID {p.pid} killed "
                           f"(taskkill exit {k.returncode}: {(k.stdout + k.stderr).strip()[:300]})")
    return p.returncode, so + se


def run_tag() -> str:
    return f"run_{os.getpid()}_{time.strftime('%Y%m%d-%H%M%S')}"


def write_atomic(p: Path, text: str):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


# --------------------------------------------------------------------------- discrete route (PROTOCOL 3.3)
def disc_typesplit(cols):
    out = bytearray()
    for w in (1, 2, 4, 8):
        g = [c for c in cols if c.dtype.itemsize == w]
        if g:
            blob = Z9.compress(b"".join(shuf(c) for c in g))
            out += uvarint(len(blob)) + blob
    return bytes(out)


def disc_perfield(cols):
    from pcodec import ChunkConfig
    from pcodec import standalone as pco
    out = bytearray()
    for c in cols:
        c = np.ascontiguousarray(c)
        cand = [(0, Z9.compress(c.tobytes())), (1, Z9.compress(shuf(c)))]
        if c.dtype.itemsize >= 2:
            cand.append((2, pco.simple_compress(c, ChunkConfig())))
        tag, blob = min(cand, key=lambda x: len(x[1]))
        out += bytes([tag]) + uvarint(len(blob)) + blob
    return bytes(out)


def unshuf(raw: bytes, dt: np.dtype, n: int):
    w = dt.itemsize
    if len(raw) != n * w:
        raise ValueError("discrete length mismatch")
    if w == 1:
        return np.frombuffer(raw, dtype=dt).copy()
    return np.frombuffer(raw, dtype=np.uint8).reshape(w, n).T.copy().view(dt).reshape(n)


def disc_decode(blob: bytes, dts, n: int, route: str):
    out = [None] * len(dts)
    pos = 0
    if route == "typesplit":
        for w in (1, 2, 4, 8):
            g = [k for k, dt in enumerate(dts) if dt.itemsize == w]
            if g:
                b, pos = take(blob, pos)
                raw = UZ.decompress(b)
                if len(raw) != n * w * len(g):
                    raise ValueError("type-split group length mismatch")
                for j, k in enumerate(g):
                    out[k] = unshuf(raw[j * n * w:(j + 1) * n * w], dts[k], n)
    elif route == "perfield":
        from pcodec import standalone as pco
        for k, dt in enumerate(dts):
            tag = blob[pos]
            b, pos = take(blob, pos + 1)
            if tag == 0:
                out[k] = np.frombuffer(UZ.decompress(b), dtype=dt).copy()
            elif tag == 1:
                out[k] = unshuf(UZ.decompress(b), dt, n)
            elif tag == 2:
                out[k] = np.ascontiguousarray(pco.simple_decompress(b)).view(dt).reshape(-1)
            else:
                raise ValueError(f"bad discrete tag {tag}")
    elif dts:
        raise ValueError(f"route {route} with {len(dts)} discrete fields")
    if pos != len(blob):
        raise ValueError("trailing bytes in discrete section")
    return out


def route_sizes(dataset, split, fid, max_rows=0):
    t = load_table(dataset, split, fid, max_rows)
    disc = [np.ascontiguousarray(c) for c in t.cols if c.dtype.kind != "f"]
    return len(disc), len(disc_typesplit(disc)), len(disc_perfield(disc))


def _route_job(a):
    return route_sizes(*a)


def route_for_dataset(dataset, split, workers, work_root: Path, max_files=0, max_rows=0, log=print):
    """PROTOCOL 3.3: the discrete route is chosen once per dataset, on DESIGN data (pooled bytes over the DESIGN
    split's files; ties -> typesplit). Datasets without a DESIGN split (HELD-OUT/CONTROL only) are decided on the
    pooled bytes of the evaluated split, which can only favour the baseline (logged as 'basis')."""
    import registry
    from multiprocessing import Pool
    basis_split, files = DESIGN_SPLIT.get(dataset), None
    if basis_split:
        try:
            files = registry.list_files(dataset, basis_split)
        except Exception as e:  # e.g. a secondary view without that split name
            log(f"route: DESIGN split {dataset}/{basis_split} unavailable ({e}); using {split}")
            files = None
    if not files:
        basis_split, files = split, registry.list_files(dataset, split)
    if max_files:
        files = files[:max_files]
    cache = work_root / "routes" / f"{dataset}__{basis_split}__{len(files)}__{max_rows}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    t0 = load_table(dataset, basis_split, files[0], max_rows=1)
    if all(c.dtype.kind == "f" for c in t0.cols):  # float-only schema: nothing to decide (b5_encode re-checks per file)
        return dict(dataset=dataset, route="none", basis=f"no discrete fields ({dataset}/{basis_split} schema)")
    with Pool(max(1, min(workers, len(files)))) as p:
        res = p.map(_route_job, [(dataset, basis_split, f, max_rows) for f in files])
    nd = max(r[0] for r in res) if res else 0
    ts, pf = sum(r[1] for r in res), sum(r[2] for r in res)
    route = "none" if nd == 0 else ("typesplit" if ts <= pf else "perfield")
    kind = "DESIGN" if basis_split == DESIGN_SPLIT.get(dataset) else "evaluated split (no DESIGN split)"
    dec = dict(dataset=dataset, route=route, basis=f"{kind} {dataset}/{basis_split}, {len(files)} files pooled",
               typesplit_bytes=ts, perfield_bytes=pf, discrete_fields=nd, max_rows=max_rows)
    write_atomic(cache, json.dumps(dec, indent=1))  # concurrent runs on one dataset compute the same decision
    return dec


# --------------------------------------------------------------------------- archive
def schema_blob(t, route):
    out = bytearray(uvarint(t.n) + uvarint(len(t.cols)))
    out += bytes([ROUTES[route], 1 if t.frames is not None else 0])
    for name, c in zip(t.names, t.cols):
        nb = name.encode("utf-8")
        out += bytes([DTYPES.index(dcode(c.dtype))]) + uvarint(len(nb)) + nb
    return bytes(out)


def parse_schema(b: bytes):
    n, pos = get_uvarint(b, 0)
    F, pos = get_uvarint(b, pos)
    route = {v: k for k, v in ROUTES.items()}[b[pos]]
    has_frames = bool(b[pos + 1])
    pos += 2
    fields = []
    for _ in range(F):
        dt = np.dtype("<" + DTYPES[b[pos]])
        name, pos = take(b, pos + 1)
        fields.append((name.decode("utf-8"), dt))
    if pos != len(b):
        raise ValueError("trailing bytes in schema")
    return n, fields, route, has_frames


def assemble(schema: bytes, floats: bytes, disc: bytes, frames: bytes) -> bytes:
    return uvarint(len(schema)) + schema + uvarint(len(floats)) + floats + uvarint(len(disc)) + disc + frames


def split_archive(a: bytes):
    schema, pos = take(a, 0)
    floats, pos = take(a, pos)
    disc, pos = take(a, pos)
    return schema, floats, disc, a[pos:]


# --------------------------------------------------------------------------- per-file encode / decode (two_pool)
def _cfg(blobdir: Path) -> dict:
    return json.loads((Path(blobdir).parent / "b5_cfg.json").read_text(encoding="utf-8"))


def write_inputs(t, indir: Path):
    """Float columns -> LE f64 (f32 widened) and native files + manifest for the JVM."""
    indir.mkdir(parents=True, exist_ok=True)
    lines, types = [], []
    fl = [i for i, c in enumerate(t.cols) if c.dtype.kind == "f"]
    for j, i in enumerate(fl):
        c = t.cols[i]
        p64 = indir / f"col_{j}.f64"
        np.ascontiguousarray(c, dtype="<f8").tofile(p64)
        if c.dtype.itemsize == 4:
            pn = indir / f"col_{j}.f32"
            np.ascontiguousarray(c, dtype="<f4").tofile(pn)
            typ = "f"
        elif c.dtype.itemsize == 8:
            pn, typ = p64, "d"
        else:
            raise ValueError(f"unsupported float width {c.dtype}")
        types.append(typ)
        lines.append(f"{j}\t{typ}\t{t.n}\t{p64}\t{pn}")
    man = indir / "manifest.tsv"
    man.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return man, fl, types


def b5_encode(dataset, split, fid, blobdir: Path):
    cfg = _cfg(blobdir)
    t = load_table(dataset, split, fid, cfg["max_rows"])
    route = cfg["route"]
    man, fl, types = write_inputs(t, blobdir / "in")
    jdir = blobdir / "jvm"
    res_path = blobdir / "encode_result.json"
    t0 = time.perf_counter()
    spec = ",".join(k + (f"@{cfg['warmup_override'][k]}" if k in cfg["warmup_override"] else "") for k in cfg["codecs"])
    run([str(JAVA), *JVM_RATE, "-cp", CP, "b5.B5", "encode", str(man), str(jdir), spec, str(cfg["warmup"]),
         str(res_path)], timeout=cfg["timeout"])
    jvm_s = time.perf_counter() - t0
    res = json.loads(res_path.read_text(encoding="utf-8"))
    disc_cols = [np.ascontiguousarray(c) for c in t.cols if c.dtype.kind != "f"]
    d_ts, d_pf = disc_typesplit(disc_cols), disc_perfield(disc_cols)
    disc = {"typesplit": d_ts, "perfield": d_pf, "none": b""}[route]
    if route == "none" and disc_cols:
        raise ValueError("route 'none' but the table has discrete fields")
    fr = frames_blob(t.frames)
    assert len(fr) == frames_bytes(t.frames)  # frames_bytes asserts the varint+zstd round trip
    schema = schema_blob(t, route)
    widened = any(t.cols[i].dtype.itemsize == 4 for i in fl)
    sizes = {}
    extra = dict(n=int(t.n), route=route, jvm=res["jvm"]["java_version"] + " " + res["jvm"]["vendor"],
                 _schema_bytes=len(schema), _disc_bytes=len(disc), _disc_typesplit_bytes=len(d_ts),
                 _disc_perfield_bytes=len(d_pf), _frames_bytes=len(fr), _float_fields=len(fl),
                 _jvm_encode_wall_s=round(jvm_s, 3))
    for k in cfg["codecs"]:
        r = res["codecs"][k]
        if r["error"] is not None:
            extra[f"error_b5_{k}"] = "encode: " + r["error"]
            continue
        flt = (jdir / f"{k}.flt").read_bytes()
        arch = assemble(schema, flt, disc, fr)
        (blobdir / f"{k}.b5").write_bytes(arch)
        sizes[f"b5_{k}_floats"] = len(flt)
        sizes[f"b5_{k}_plus_discrete"] = len(arch)
        if k in BUNDLE and widened:
            extra[f"b5_{k}_floats_widened"] = True
            extra[f"b5_{k}_plus_discrete_widened"] = True
        cols = r["cols"]
        extra[f"_b5_{k}_warmup"] = r["warmup"]
        if r["warmup"] > 0:
            extra[f"_b5_{k}_deterministic"] = all(c["deterministic"] for c in cols)
        if k in BUNDLE:  # the bundle's own file writer/reader on the first 2048 values of every column
            sp = [c["stock_prefix"] for c in cols]
            extra[f"_b5_{k}_stock_writer_identical"] = all(s["writer_identical"] for s in sp)
            extra[f"_b5_{k}_stock_reader_identical"] = all(s["reader_identical"] for s in sp)
            extra[f"_b5_{k}_stock_prefix_f64_exact"] = all(s["stock_exact"] for s in sp)
    shutil.rmtree(blobdir / "in", ignore_errors=True)
    shutil.rmtree(jdir, ignore_errors=True)
    return dict(sizes=sizes, extra=extra)


def _ulp_stats(dec: np.ndarray, ref: np.ndarray):
    """(mismatching words, max ULP distance) between two float arrays of the same dtype (f4 or f8), in units of
    that dtype. ULP distance = difference of the IEEE words mapped to a monotonic integer order (sign-magnitude ->
    two's complement), so it is defined across signs (+0.0 and -0.0 are 1 apart) and exact up to 2^64-1."""
    if dec.dtype.itemsize != ref.dtype.itemsize or dec.size != ref.size:
        raise ValueError("ulp_stats: shape/dtype mismatch")
    it = np.int32 if ref.dtype.itemsize == 4 else np.int64
    a, b = np.ascontiguousarray(dec).view(it), np.ascontiguousarray(ref).view(it)
    m = a != b
    cnt = int(m.sum())
    if not cnt:
        return 0, 0
    a, b = a[m].astype(np.int64), b[m].astype(np.int64)
    if it is np.int32:  # 32-bit: monotonic keys fit easily in int64
        ka = np.where(a < 0, -(a & 0x7FFFFFFF) - 1, a)
        kb = np.where(b < 0, -(b & 0x7FFFFFFF) - 1, b)
        return cnt, int(np.abs(ka - kb).max())
    mask = np.int64(0x7FFFFFFFFFFFFFFF)
    ka = np.where(a < 0, a ^ mask, a)
    kb = np.where(b < 0, b ^ mask, b)
    hi, lo = np.maximum(ka, kb), np.minimum(ka, kb)
    return cnt, int((hi.view(np.uint64) - lo.view(np.uint64)).max())  # wraps mod 2^64 -> exact difference


def b5_decode(dataset, split, fid, blobdir: Path):
    cfg = _cfg(blobdir)
    t = load_table(dataset, split, fid, cfg["max_rows"])
    flags, stats = {}, {}
    for k in cfg["codecs"]:
        p = Path(blobdir) / f"{k}.b5"
        if not p.exists():
            continue
        st = stats.setdefault(k, {})
        try:
            schema, floats, disc, fr = split_archive(p.read_bytes())
            n, fields, route, has_frames = parse_schema(schema)
            schema_ok = (n == t.n and [f[0] for f in fields] == list(t.names)
                         and all(dt == np.dtype(c.dtype).newbyteorder("<") for (_, dt), c in zip(fields, t.cols)))
            fidx = [i for i, (_, dt) in enumerate(fields) if dt.kind == "f"]
            types = ",".join("f" if fields[i][1].itemsize == 4 else "d" for i in fidx)
            ddir = Path(blobdir) / f"dec_{k}"
            ddir.mkdir(exist_ok=True)
            cont = ddir / "floats.flt"
            cont.write_bytes(floats)
            res_path = ddir / "decode_result.json"
            run([str(JAVA), *JVM_RATE, "-cp", CP, "b5.B5", "decode", k, str(cont), types, str(n), str(ddir),
                 str(res_path)], timeout=cfg["timeout"])
            dres = json.loads(res_path.read_text(encoding="utf-8"))
            # record words: the field's own dtype (bundle on f32: decoded doubles narrowed to f32); f64 words: the
            # bundle's codec domain (widened f32 or native f64), bundle codecs only
            rec_mis, rec_ulp, w64_mis, w64_ulp = 0, 0, 0, 0
            for j, i in enumerate(fidx):
                src = np.ascontiguousarray(t.cols[i]).astype("<f4" if t.cols[i].dtype.itemsize == 4 else "<f8")
                path = ddir / f"col_{j}.bin"
                if k == "elfofficial":  # native f32 / f64 output
                    dec = np.fromfile(path, dtype=src.dtype)
                    if dec.size != src.size:
                        raise ValueError("decoded length mismatch")
                    rm, ru = _ulp_stats(dec, src)
                else:
                    dec = np.fromfile(path, dtype="<f8")
                    if dec.size != src.size:
                        raise ValueError("decoded length mismatch")
                    wm, wu = _ulp_stats(dec, src.astype("<f8"))
                    w64_mis += wm
                    w64_ulp = max(w64_ulp, wu)
                    if src.dtype.itemsize == 4:  # record = f32: narrow the decoded doubles
                        with np.errstate(over="ignore", invalid="ignore"):  # garbage doubles may overflow f32
                            narrowed = dec.astype("<f4")
                        rm, ru = _ulp_stats(narrowed, src)
                    else:
                        rm, ru = wm, wu
                rec_mis += rm
                rec_ulp = max(rec_ulp, ru)
                path.unlink()
            float_ok = rec_mis == 0
            dts = [dt for _, dt in fields if dt.kind != "f"]
            dcols = disc_decode(disc, dts, n, route)
            dsrc = [np.ascontiguousarray(c) for c in t.cols if c.dtype.kind != "f"]
            disc_ok = len(dcols) == len(dsrc) and all(
                a.dtype == b.dtype and a.tobytes() == b.tobytes() for a, b in zip(dcols, dsrc))
            if t.frames is None:
                frames_ok = (not has_frames) and fr == b""
            else:
                back = frames_decode(fr)
                frames_ok = has_frames and back is not None and np.array_equal(back, np.asarray(t.frames).astype(np.uint64))
            flags[f"b5_{k}_floats"] = bool(schema_ok and float_ok)
            flags[f"b5_{k}_plus_discrete"] = bool(schema_ok and float_ok and disc_ok and frames_ok)
            st.update(record_mismatch=rec_mis, record_max_ulp=rec_ulp, schema_ok=bool(schema_ok),
                      disc_ok=bool(disc_ok), frames_ok=bool(frames_ok),
                      stock_prefix_reader_identical=dres.get("stock_prefix_reader_identical"))
            if k != "elfofficial":
                st.update(f64word_mismatch=w64_mis, f64_max_ulp=w64_ulp)
            shutil.rmtree(ddir, ignore_errors=True)
        except Exception as e:  # reported in the row, never dropped
            flags[f"b5_{k}_floats"] = False
            flags[f"b5_{k}_plus_discrete"] = False
            st["error"] = f"{type(e).__name__}: {str(e)[:500]}"
    sd = Path(cfg["stats_dir"])
    sd.mkdir(parents=True, exist_ok=True)
    (sd / f"{fid}.json").write_text(json.dumps(stats), encoding="utf-8")
    return flags


# --------------------------------------------------------------------------- commands
def cmd_build(a):
    def git(repo, *args):
        return subprocess.run(["git", "-c", "safe.directory=*", "-C", str(repo), *args], capture_output=True,
                              text=True).stdout.strip()
    info = dict(date=time.strftime("%Y-%m-%d %H:%M:%S"))
    for repo, want, key in ((DEXOR_SRC, DEXOR_COMMIT, "dexor"), (ELF_SRC, ELF_COMMIT, "elf")):
        head = git(repo, "rev-parse", "HEAD")
        dirty = [l for l in git(repo, "status", "--porcelain").splitlines() if not l.endswith("target/")]
        if head != want or dirty:
            raise SystemExit(f"{repo}: HEAD {head} (want {want}), modified: {dirty}")
        info[key] = dict(commit=head, clean=True)
    for j in JARS:
        if not j.exists():
            raise SystemExit(f"missing {j}: run `mvn dependency:get -Dartifact=it.unimi.dsi:dsiutils:2.7.0 "
                             f"-Dmaven.repo.local={M2}` (see PROTOCOL_CHANGES request)")
    for d in (DEXOR_CLASSES, ELF_CLASSES, HARNESS_CLASSES):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    base = [str(JAVAC), "--release", "8", "-encoding", "UTF-8", "-nowarn", "-implicit:class"]
    jars = ";".join(map(str, JARS))
    dsrc = DEXOR_SRC / "src" / "main" / "java"
    run(base + ["-sourcepath", str(dsrc), "-d", str(DEXOR_CLASSES), str(dsrc / "algorithms" / "AlgorithmsManager.java")],
        timeout=600)
    esrc = ELF_SRC / "src" / "main" / "java"
    e = esrc / "org" / "urbcomp" / "startdb" / "compress" / "elf"
    run(base + ["-cp", jars, "-sourcepath", str(esrc), "-d", str(ELF_CLASSES),
                *(str(e / p) for p in ("compressor32/ElfCompressor32.java", "decompressor32/ElfDecompressor32.java",
                                       "compressor/ElfCompressor.java", "decompressor/ElfDecompressor.java"))],
        timeout=600)
    hsrc = sorted(HARNESS_SRC.glob("*.java"))
    run(base + ["-cp", ";".join(map(str, [DEXOR_CLASSES, ELF_CLASSES, *JARS])), "-d", str(HARNESS_CLASSES),
                *map(str, hsrc)], timeout=600)
    jv = subprocess.run([str(JAVAC), "-version"], capture_output=True, text=True)
    rv = subprocess.run([str(JAVA), "-version"], capture_output=True, text=True)
    info.update(javac=(jv.stdout + jv.stderr).strip(), java=(rv.stdout + rv.stderr).strip().splitlines(),
                flags="javac --release 8 -encoding UTF-8 (Java 8 API/class files; JVM is the creatis JDK)",
                dexor_classes=len(list(DEXOR_CLASSES.rglob("*.class"))),
                elf_classes=len(list(ELF_CLASSES.rglob("*.class"))),
                harness_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in hsrc},
                jars={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in JARS},
                classpath=CP)
    (JBUILD / "BUILD_INFO.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info, indent=1))


def cmd_selftest(a):
    sd = Path(a.scratch)
    sd.mkdir(parents=True, exist_ok=True)
    r = run([str(JAVA), *JVM_RATE, "-cp", CP, "b5.B5", "selftest", str(sd)], timeout=3600)
    print(r.stdout)


def owned(key: str, k: str) -> bool:
    """True if a row key belongs to codec k. Exact for the error key; the size/diagnostic prefixes end in '_' and
    codec names contain no '_', so 'elf' never matches elfplus/elfofficial keys and 'chimp' never chimp128 keys."""
    return key == f"error_b5_{k}" or key.startswith(f"b5_{k}_") or key.startswith(f"_b5_{k}_")


def row_codecs(row: dict) -> list:
    """Codecs a row covers: codecs_run if present; legacy rows: whole-file error -> all, else codecs with a key."""
    if row.get("codecs_run"):
        return [k for k in row["codecs_run"].split(",") if k]
    if "error" in row:
        return list(CODECS)
    return [k for k in CODECS if any(owned(key, k) for key in row)]


def finalize_row(row: dict, codecs, stats: dict, basis) -> dict:
    """Attach the decode diagnostics and enforce the row states of the module docstring: a codec whose decode
    failed (exception in the decode JVM / Python comparison, or the whole decode job) loses its size keys, which are
    kept only as _b5_<c>_*_bytes_unverified, and gets error_b5_<c> = 'decode: ...'."""
    row["codecs_run"] = ",".join(codecs)
    if "error" in row:
        return row
    file_err = row.pop("decode_error", None)  # two_pool: decode_fn raised outside the per-codec try -> per codec
    for k in codecs:
        if f"error_b5_{k}" in row:  # encode failure: no size keys were emitted
            continue
        st = stats.get(k, {})
        if "error" in st or "record_mismatch" not in st:
            why = st.get("error") or file_err or "no decode result"
            row[f"error_b5_{k}"] = "decode: " + why
            for suf in ("floats", "plus_discrete"):
                key = f"b5_{k}_{suf}"
                if key in row:
                    row[f"_b5_{k}_{suf}_bytes_unverified"] = row.pop(key)
                row.pop(key + "_exact", None)
                row.pop(key + "_widened", None)
            continue
        row[f"_b5_{k}_record_mismatch_words"] = st["record_mismatch"]
        row[f"_b5_{k}_record_max_ulp"] = st["record_max_ulp"]
        if "f64word_mismatch" in st:
            row[f"_b5_{k}_f64_mismatch_words"] = st["f64word_mismatch"]
            row[f"_b5_{k}_f64_max_ulp"] = st["f64_max_ulp"]
        if st.get("stock_prefix_reader_identical") is not None:
            row[f"_b5_{k}_stock_prefix_reader_identical_dec"] = st["stock_prefix_reader_identical"]
    row["route_basis"] = basis
    return row


def merge_row(old: dict, new: dict, codecs) -> dict:
    """Merge the row of a codec-subset (--merge) or file-subset (--files) run into an existing row of the same file.
    This run's codecs take their keys from `new` (results or failures); the other codecs of `old` keep theirs.
    A whole-file failure never erases the other run's results and never hides its reason."""
    mine = set(codecs)
    rest = [k for k in row_codecs(old) if k not in mine]
    union = ",".join(k for k in CODECS if k in mine or k in rest)
    if not rest:  # this run covers every codec of the old row: plain replacement
        return dict(new)
    if "error" in new and "error" in old:
        return dict(file=new["file"], error=f"this run ({','.join(codecs)}): {new['error']} || earlier run "
                                            f"({','.join(rest)}): {old['error']}", codecs_run=union)
    if "error" in new:  # keep the other codecs' results; this run's codecs failed for the whole file
        out = {key: v for key, v in old.items() if not any(owned(key, k) for k in mine)}
        for k in codecs:
            out[f"error_b5_{k}"] = "file: " + new["error"]
    elif "error" in old:  # this run's results; the earlier codecs failed for the whole file
        out = dict(new)
        for k in rest:
            out[f"error_b5_{k}"] = "file: " + old["error"]
    else:
        out = {key: v for key, v in old.items() if not any(owned(key, k) for k in mine)}
        out.update(new)
    out["codecs_run"] = union
    return out


def cmd_rate(a):
    import registry
    codecs = a.codecs.split(",")
    bad = [c for c in codecs if c not in CODECS]
    if bad:
        raise SystemExit(f"unknown codecs {bad}")
    if a.route == "auto":
        dec = route_for_dataset(a.dataset, a.split, a.workers, Path(a.work_root), a.route_max_files, a.max_rows)
    else:
        dec = dict(dataset=a.dataset, route=a.route, basis="fixed on the command line")
    print("discrete route:", json.dumps(dec))
    out = Path(a.out) if a.out else ROOT / "results" / a.dataset / a.split / "baselines" / "b5_java.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    old = {}
    if (a.files or a.merge) and out.exists():  # subset or codec-subset run: merged into the existing file at the end
        old = {json.loads(l)["file"]: json.loads(l) for l in out.read_text(encoding="utf-8").splitlines() if l}
        clash = sorted({r.get("route") for r in old.values() if "error" not in r} - {dec["route"]})
        if clash:  # plus_discrete keys of different codecs must use the same discrete route
            raise SystemExit(f"merge refused: {out} uses route(s) {clash}, this run uses {dec['route']!r}")
    # per-invocation scratch: concurrent runs on the same dataset/split cannot delete each other's files
    blob_root = Path(a.blob_root) / run_tag()
    base = blob_root / a.dataset / a.split
    base.mkdir(parents=True, exist_ok=True)
    stats_dir = base / "_stats"
    wo = {k: int(w) for k, w in (x.split("@") for x in a.warmup_override.split(",") if x)}
    cfg = dict(codecs=codecs, warmup=a.warmup, warmup_override=wo, route=dec["route"], max_rows=a.max_rows,
               timeout=a.timeout, stats_dir=str(stats_dir))
    (base / "b5_cfg.json").write_text(json.dumps(cfg), encoding="utf-8")
    all_files = registry.list_files(a.dataset, a.split)
    files = a.files.split(",") if a.files else all_files
    partial = out.with_name(out.name + ".partial")  # never *.jsonl, so tables cannot read a half-finished run
    rows = {}
    if a.resume and partial.exists():
        for line in partial.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "error" not in r and set(row_codecs(r)) == set(codecs):
                rows[r["file"]] = r
        print(f"resume: {len(rows)} files already done in {partial}")
    elif partial.exists():
        partial.unlink()
    todo = [f for f in files if f not in rows]
    t0 = time.time()
    try:
        for b in range(0, len(todo), a.batch):
            jobs = [(a.dataset, a.split, f) for f in todo[b:b + a.batch]]
            got = two_pool(jobs, b5_encode, b5_decode, workers=a.workers, blob_root=str(blob_root), keep=a.keep)
            for fid, row in got.items():
                sp = stats_dir / f"{fid}.json"
                stats = json.loads(sp.read_text(encoding="utf-8")) if sp.exists() else {}
                rows[fid] = finalize_row(row, codecs, stats, dec.get("basis"))
            with partial.open("a", encoding="utf-8") as f:
                for fid in sorted(got):
                    f.write(json.dumps(rows[fid]) + "\n")
            print(f"batch {b // a.batch + 1}: {min(b + a.batch, len(todo))}/{len(todo)} files, "
                  f"{time.time() - t0:.0f} s", flush=True)
    finally:
        if not a.keep:
            shutil.rmtree(blob_root, ignore_errors=True)
    final = dict(rows)
    for fid, r in rows.items():
        if fid in old:
            final[fid] = merge_row(old[fid], r, codecs)
    for fid, r in old.items():
        final.setdefault(fid, r)
    order = {f: i for i, f in enumerate(all_files)}
    with out.open("w", encoding="utf-8") as f:
        for fid in sorted(final, key=lambda x: (order.get(x, 1 << 30), x)):
            f.write(json.dumps(final[fid]) + "\n")
    if partial.exists():
        partial.unlink()
    print(f"{len(rows)} files this run, {len(final)} rows -> {out}  ({time.time() - t0:.1f} s)")
    ok_rows = [r for r in rows.values() if "error" not in r]
    N = sum(r["n"] for r in ok_rows) or 1
    for k in codecs:
        for suf in ("floats", "plus_discrete"):
            key = f"b5_{k}_{suf}"
            have = [r for r in ok_rows if key in r]
            ex = [r for r in have if r.get(key + "_exact")]
            nn = sum(r["n"] for r in ex)
            rate = f"{sum(r[key] for r in ex) / nn:9.4f} B/rec (exact files)" if nn else "       -- (no exact file)"
            print(f"{key:32s} exact {len(ex)}/{len(rows)}  {rate}")


def cmd_timing(a):
    import registry
    codecs = a.codecs.split(",")
    bad = [c for c in codecs if c not in CODECS]
    if bad:
        raise SystemExit(f"unknown codecs {bad}")
    files = a.files.split(",") if a.files else registry.list_files(a.dataset, a.split)
    # per-invocation scratch: two timing runs on one dataset/split (e.g. ALP-Java and the rest) cannot wipe each other
    scratch = Path(a.scratch) / a.dataset / a.split / run_tag()
    out_dir = Path(a.out_root) / a.dataset / a.split / "timing"
    out_dir.mkdir(parents=True, exist_ok=True)
    outs = {k: (out_dir / f"b5_{k}.jsonl").open("w", encoding="utf-8") for k in codecs}
    mask = format(1 << a.cpu, "X")
    pin = f"Windows process affinity mask 0x{mask} (cmd start /affinity), not WSL taskset"

    def base_row(fid, t, fl, k):
        return dict(file=fid, codec=f"b5_{k}", n=int(t.n), raw_bytes=int(sum(t.cols[i].nbytes for i in fl)),
                    reps=a.reps, warmup=a.warmup, pin_cpu=a.cpu, compress_s_median=None, compress_s_iqr=None,
                    decompress_s_median=None, decompress_s_iqr=None, exact=False, exact_f64_words=None, error=None,
                    pin_method=pin, io="in-memory input and output (bundle file I/O replaced by MemStreamWriter/Reader)",
                    scope=("float columns only; f32 widened to f64 before timing (widening not timed)"
                           if k != "elfofficial" else "float columns only; native f32/f64, blocks of 1000"),
                    _raw_bytes_codec_input=int(sum(t.n * (8 if k != "elfofficial" else t.cols[i].dtype.itemsize)
                                                   for i in fl)))
    try:
        for fid in files:
            t = load_table(a.dataset, a.split, fid, a.max_rows)
            shutil.rmtree(scratch, ignore_errors=True)
            man, fl, types = write_inputs(t, scratch / "in")
            res_path = scratch / "timing_result.json"
            # Windows: start the JVM with its affinity mask set at creation (single logical CPU a.cpu)
            cmdline = (f'cmd /c start "b5timing" /affinity {mask} /b /wait "{JAVA}" {" ".join(JVM_TIMING)} -cp "{CP}" '
                       f'b5.B5 timing "{man}" {",".join(codecs)} {a.warmup} {a.reps} "{scratch / "jvm"}" "{res_path}"')
            try:
                rc, log = run_tree(cmdline, a.timeout)
                if rc != 0 or not res_path.exists():
                    raise RuntimeError(f"timing JVM failed (exit {rc}, result file "
                                       f"{'present' if res_path.exists() else 'missing'}): {log[-500:]}")
                res = json.loads(res_path.read_text(encoding="utf-8"))
            except Exception as e:  # reported as a row per codec, the run goes on
                for k in codecs:
                    row = base_row(fid, t, fl, k)
                    row["error"] = f"{type(e).__name__}: {e}"
                    outs[k].write(json.dumps(row) + "\n")
                    outs[k].flush()
                print(fid, "TIMING-ERROR", e, flush=True)
                continue
            for k in codecs:
                r = res["codecs"][k]
                cs, ds = np.asarray(r["compress_s"]), np.asarray(r["decompress_s"])
                ok = r["error"] is None
                med = (lambda x: float(np.median(x)) if ok else None)
                iqr = (lambda x: float(np.percentile(x, 75) - np.percentile(x, 25)) if ok else None)
                row = base_row(fid, t, fl, k)
                row.update(compress_s_median=med(cs), compress_s_iqr=iqr(cs),
                           decompress_s_median=med(ds), decompress_s_iqr=iqr(ds), exact=bool(r["exact"]),
                           # f64-word exactness exists only for the bundle (f64 codec domain); elfofficial: n/a
                           exact_f64_words=bool(r.get("exact_f64", r["exact"])) if k != "elfofficial" else None,
                           error=r["error"],
                           platform=f"Windows 11 JVM {res['jvm']['java_version']} ({res['jvm']['vendor']})",
                           jvm_available_processors=res["jvm"]["available_processors"],
                           _stream_bytes=int(r["stream_bytes"]), _compress_s=r["compress_s"],
                           _decompress_s=r["decompress_s"])
                outs[k].write(json.dumps(row) + "\n")
                outs[k].flush()
            print(fid, {k: (round(float(np.median(res['codecs'][k]['compress_s'])), 4),
                            round(float(np.median(res['codecs'][k]['decompress_s'])), 4), res['codecs'][k]['exact'])
                        for k in codecs}, "cpus seen by JVM:", res["jvm"]["available_processors"], flush=True)
    finally:
        for f in outs.values():
            f.close()
        shutil.rmtree(scratch, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    s = sub.add_parser("selftest")
    s.add_argument("--scratch", default=str(ROOT / "work" / "b5_java" / "selftest"))
    r = sub.add_parser("rate")
    r.add_argument("dataset")
    r.add_argument("split")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--files", default="")
    r.add_argument("--codecs", default=",".join(CODECS))
    r.add_argument("--warmup", type=int, default=3)
    r.add_argument("--warmup-override", default="alpjava@0",
                   help="per-codec JIT warm-ups for rate runs (bytes do not depend on them). Measured for the "
                        "bundle's ALP-Java (Windows, 1 CPU): after 3 warm-up passes ~0.022 s per 10240-value row "
                        "group on nuScenes (2.3 s per scene) and ~0.035 s on IMU (one zero-padded group per "
                        "column); with 1 warm-up pass 0.069 s and 0.136 s. Each warm-up is a full extra encode of "
                        "every column, so ALP-Java's are skipped by default (its bytes vary between runs anyway)")
    r.add_argument("--route", default="auto", choices=["auto", "typesplit", "perfield", "none"])
    r.add_argument("--route-max-files", type=int, default=0, help="smoke only: cap the route-decision files")
    r.add_argument("--max-rows", type=int, default=0, help="smoke only: cut every table to its first rows")
    r.add_argument("--blob-root", default=str(ROOT / "work" / "b5_java" / "blobs"))
    r.add_argument("--work-root", default=str(ROOT / "work" / "b5_java"))
    r.add_argument("--out", default="")
    r.add_argument("--timeout", type=int, default=6 * 3600)
    r.add_argument("--keep", action="store_true")
    r.add_argument("--batch", type=int, default=16, help="files per two_pool round; rows go to <out>.partial")
    r.add_argument("--resume", action="store_true", help="skip files already in <out>.partial (same settings!)")
    r.add_argument("--merge", action="store_true",
                   help="replace only this run's codec keys in an existing output (codec-subset runs)")
    m = sub.add_parser("timing")
    m.add_argument("dataset")
    m.add_argument("split")
    m.add_argument("--files", default="")
    m.add_argument("--codecs", default=",".join(CODECS))
    m.add_argument("--reps", type=int, default=5)
    m.add_argument("--warmup", type=int, default=3)
    m.add_argument("--cpu", type=int, default=2)
    m.add_argument("--max-rows", type=int, default=0, help="smoke only")
    m.add_argument("--scratch", default=str(ROOT / "work" / "b5_java" / "timing"))
    m.add_argument("--out-root", default=str(ROOT / "results"))
    m.add_argument("--timeout", type=int, default=6 * 3600)
    a = ap.parse_args()
    dict(build=cmd_build, selftest=cmd_selftest, rate=cmd_rate, timing=cmd_timing)[a.cmd](a)


if __name__ == "__main__":
    main()
