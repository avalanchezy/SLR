"""ALP benchmark binaries (D9, CONTROL): one column file = one table with F = 1 (field 'value').

Which columns: the dataset lists of cwida/ALP at commit 31ca0ed (data/include/...), i.e.
  - 30 f64 columns      double/alp_dataset.hpp   (members of complete_binaries.zip, ALP Google Drive folder
                                                  167faTwZJjqJMKM9Yc6E7KF5LUbsitxJS)
  - 4 f32 ML weights    float/sp.hpp             (sp_*.bin members of the same zip; ALP benchmarks them as float)
  - 20 f32 hurricane    float/hurricane_isabel.hpp (NOT in the zip; fetched from the SDRBench Hurricane ISABEL
                                                  100x500x500 release, Hugging Face mirror sdrbench/hurricane-isabel,
                                                  pinned revision, sha256 checked against the LFS oid)
Zip members that no ALP list references (dummy2.bin, air_sensor_f.bin, sp_electra_small.bin, sp_lvm3.bin,
sp_wav2vec2_base_960h.bin) are not used; they are listed in the MANIFEST.

Files are headerless little-endian arrays (f64 '.bin'; f32 'sp_*.bin' and '*.bin.f32').
Chunking: a column with more than CHUNK = 2^24 values is cut into consecutive parts of CHUNK values
(file id '<stem>__p<iii>'); a column with <= CHUNK values is one file (file id '<stem>'). Identical for every
method. stem = file name without '.bin'/'.bin.f32', '.' -> '_'. frames = None.

Commands (from the project root; all idempotent: present downloads are skipped, verified derived files are not
rewritten, files are written to a temporary name and then os.replace'd, and an unreachable HF API keeps the
previously recorded LFS oids instead of overwriting them):
  python -B -I adapters/alpbin.py download   # gdown --no-cookies the zip; curl the 20 hurricane files (skips present)
  python -B -I adapters/alpbin.py manifest   # data/public/alp_binaries/MANIFEST.json (url, size, sha256, date)
  python -B -I adapters/alpbin.py derive     # data_derived/alpbin/<stem>.npy (+ MANIFEST.json, equality checks)
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from slr.codec import Table  # noqa: E402

PUB = ROOT / "data" / "public" / "alp_binaries"
ZIP = PUB / "raw" / "complete_binaries.zip"
HURR = PUB / "hurricane_isabel"
DER = ROOT / "data_derived" / "alpbin"
CHUNK = 1 << 24
BLOCK = 1 << 24  # bytes per streamed block

ZIP_URL = "https://drive.google.com/uc?id=1-S7NJHIu9V8qPYnIUO3JIwie_2BLRt6N"
ZIP_FOLDER = "https://drive.google.com/drive/folders/167faTwZJjqJMKM9Yc6E7KF5LUbsitxJS"
HF_REV = "147f5278fe9122ee5eff5be467007fcb9e4389dd"
HF_URL = "https://huggingface.co/datasets/sdrbench/hurricane-isabel/resolve/" + HF_REV + "/100x500x500/{}"

# (file, ALP display name)
F64 = [("neon_air_pressure.bin", "Air-Pressure"), ("arade4.bin", "Arade/4"), ("basel_temp_f.bin", "Basel-Temp"),
       ("basel_wind_f.bin", "Basel-Wind"), ("bird_migration_f.bin", "Bird-Mig"), ("bitcoin_f.bin", "Btc-Price"),
       ("bitcoin_transactions_f.bin", "Blockchain"), ("city_temperature_f.bin", "City-Temp"), ("cms1.bin", "CMS/1"),
       ("cms9.bin", "CMS/9"), ("cms25.bin", "CMS/25"), ("neon_dew_point_temp.bin", "Dew-Temp"),
       ("neon_bio_temp_c.bin", "Bio-Temp"), ("food_prices.bin", "Food-prices"), ("gov10.bin", "Gov/10"),
       ("gov26.bin", "Gov/26"), ("gov30.bin", "Gov/30"), ("gov31.bin", "Gov/31"), ("gov40.bin", "Gov/40"),
       ("medicare1.bin", "Medicare/1"), ("medicare9.bin", "Medicare/9"), ("neon_pm10_dust.bin", "PM10-dust"),
       ("nyc29.bin", "NYC/29"), ("poi_lat.bin", "POI-lat"), ("poi_lon.bin", "POI-lon"),
       ("ssd_hdd_benchmarks_f.bin", "SD-bench"), ("stocks_de.bin", "Stocks-DE"), ("stocks_uk.bin", "Stocks-UK"),
       ("stocks_usa_c.bin", "Stocks-USA"), ("neon_wind_dir.bin", "Wind-dir")]
SP = [("sp_dino_vitb16.bin", "Dino-Vitb16"), ("sp_gpt2.bin", "GPT2"), ("sp_grammarly_coedit_lg.bin", "Grammarly-lg"),
      ("sp_w2v.bin", "W2V Tweets")]
HURRICANE = ["CLOUDf48.bin.f32", "CLOUDf48.log10.bin.f32", "PRECIPf48.bin.f32", "PRECIPf48.log10.bin.f32",
             "Pf48.bin.f32", "QCLOUDf48.bin.f32", "QCLOUDf48.log10.bin.f32", "QGRAUPf48.bin.f32",
             "QGRAUPf48.log10.bin.f32", "QICEf48.bin.f32", "QICEf48.log10.bin.f32", "QRAINf48.bin.f32",
             "QRAINf48.log10.bin.f32", "QSNOWf48.bin.f32", "QSNOWf48.log10.bin.f32", "QVAPORf48.bin.f32",
             "TCf48.bin.f32", "Uf48.bin.f32", "Vf48.bin.f32", "Wf48.bin.f32"]
UNUSED_ZIP = ["dummy2.bin", "air_sensor_f.bin", "sp_electra_small.bin", "sp_lvm3.bin", "sp_wav2vec2_base_960h.bin"]
EXPECTED_COLUMNS = len(F64) + len(SP) + len(HURRICANE)  # 54
EXPECTED_FILES = 238  # 16 columns of <= 2^24 values + 222 parts of the 38 larger columns

GDOWN = "gdown 6.4.1 (creatis), --no-cookies"
# curl flags used on 2026-12-03 and by download(); the URL is HF_URL.format(<file>)
CURL_FLAGS = ["-sSL", "--fail", "--retry", "3", "--max-time", "1800"]
# What was actually run on 2026-12-03 (commands recovered verbatim from the session transcript; times UTC).
DOWNLOAD_LOG = {
    "zip": dict(run_utc="2026-12-03T01:28:41Z", cwd="work/smoke/fcbench",
                cmd=('python -B -m gdown --no-cookies "https://drive.google.com/uc?id=1-S7NJHIu9V8qPYnIUO3JIwie_2BLRt6N"'
                     ' -O data/public/alp_binaries/raw/'),
                log="work/smoke/fcbench/dl_alp.log"),
    "hurricane": dict(run_utc="2026-12-03T01:35:54Z", cwd="data/public/alp_binaries/hurricane_isabel",
                      cmd=('bash loop over the 20 HURRICANE file names f: curl ' + " ".join(CURL_FLAGS) +
                           ' -o "$f.part" "https://huggingface.co/datasets/sdrbench/hurricane-isabel/resolve/'
                           + HF_REV + '/100x500x500/$f" && mv "$f.part" "$f"'),
                      log="work/smoke/fcbench/dl_hurricane.log ('<file> exit=<code> <bytes>' per file)",
                      note=("download() runs the same curl command (same flags, .part then rename), except that its "
                            "working directory is work/, not the download directory; that code path has not been "
                            "exercised because all 20 files were present when it was written")),
}


def stem(fn):
    s = fn[: -len(".bin.f32")] if fn.endswith(".bin.f32") else fn[: -len(".bin")]
    return s.replace(".", "_")


def columns():
    """[(stem, source kind, file name, dtype, ALP group, ALP display name)] in ALP list order."""
    out = [(stem(f), "zip", f, "<f8", "alp_dataset (f64)", nm) for f, nm in F64]
    out += [(stem(f), "zip", f, "<f4", "sp (f32 ML weights)", nm) for f, nm in SP]
    out += [(stem(f), "hurricane", f, "<f4", "hurricane_isabel (f32)", f.replace(".bin.f32", ""))
            for f in HURRICANE]
    return out


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(BLOCK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _mtime(p: Path) -> str:
    return _dt.datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(timespec="seconds")


def _write_json(p: Path, obj):
    """Atomic: readers never see a truncated manifest."""
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, p)


# ---------------------------------------------------------------- acquisition
def download():
    """Fetch what is missing: the zip with gdown (anonymous), the hurricane files with curl at the pinned revision
    (the same curl flags as the 2026-12-03 download, see DOWNLOAD_LOG). The data are untrusted: only bytes are
    read, nothing in them is executed."""
    (PUB / "raw").mkdir(parents=True, exist_ok=True)
    if ZIP.exists():
        print("present", ZIP.name, flush=True)
    else:
        cmd = [sys.executable, "-B", "-m", "gdown", "--no-cookies", ZIP_URL, "-O", str(PUB / "raw") + "/"]
        print("RUN", " ".join(cmd), flush=True)
        r = subprocess.run(cmd, cwd=str(ROOT / "work"))
        if r.returncode != 0 or not ZIP.exists():
            print("BLOCKER complete_binaries.zip gdown exit", r.returncode, flush=True)
    HURR.mkdir(parents=True, exist_ok=True)
    curl = shutil.which("curl")
    for f in HURRICANE:
        p = HURR / f
        if p.exists():
            print("present", f, flush=True)
            continue
        if not curl:
            print("BLOCKER", f, "curl not found on PATH", flush=True)
            continue
        tmp = p.with_name(p.name + ".part")
        cmd = [curl, *CURL_FLAGS, "-o", str(tmp), HF_URL.format(f)]
        print("RUN", " ".join(cmd), flush=True)
        r = subprocess.run(cmd, cwd=str(ROOT / "work"))
        if r.returncode == 0 and tmp.exists():
            os.replace(tmp, p)
            print(f, f"exit={r.returncode}", p.stat().st_size, flush=True)
        else:
            print("BLOCKER", f, "curl exit", r.returncode, flush=True)


# ---------------------------------------------------------------- download manifest
def _hf_oids():
    """LFS sha256 of the hurricane files at the pinned revision (HF tree API); None if offline."""
    import urllib.request
    url = f"https://huggingface.co/api/datasets/sdrbench/hurricane-isabel/tree/{HF_REV}/100x500x500"
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            tree = json.loads(r.read().decode("utf-8"))
        return {Path(e["path"]).name: (e.get("lfs") or {}).get("oid") for e in tree if e.get("type") == "file"}
    except Exception as e:  # recorded, never hidden
        return {"_error": repr(e)}


def manifest():
    man_path = PUB / "MANIFEST.json"
    prev = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
    prev_rows = {r.get("file"): r for r in prev.get("files", [])}
    rows = []
    if ZIP.exists():
        with zipfile.ZipFile(ZIP) as z:
            members = [dict(name=i.filename, size=i.file_size, compress_size=i.compress_size, crc32=f"{i.CRC:08x}")
                       for i in z.infolist()]
        rows.append(dict(file="raw/complete_binaries.zip", url=ZIP_URL, folder=ZIP_FOLDER, size=ZIP.stat().st_size,
                         sha256=_sha256(ZIP), date=_mtime(ZIP), downloader=GDOWN, download=DOWNLOAD_LOG["zip"],
                         members=members, unused_members=UNUSED_ZIP))
    else:
        rows.append(dict(file="raw/complete_binaries.zip", url=ZIP_URL, error="missing"))
    oids = _hf_oids()
    now = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    if "_error" in oids:
        # HF API unreachable: keep the LFS oids recorded earlier (with the date they were fetched) instead of
        # overwriting good provenance with None / False
        pt = prev.get("hf_tree")
        fetched = pt.get("oids_fetched") if isinstance(pt, dict) else "2026-12-03 (first manifest)"
        hf_tree = dict(status=f"unreachable on {now}: {oids['_error']}; LFS oids kept from the previous manifest",
                       oids_fetched=fetched)
    else:
        hf_tree = dict(status="ok", oids_fetched=now)
    for f in HURRICANE:
        p = HURR / f
        key = f"hurricane_isabel/{f}"
        if not p.exists():
            rows.append(dict(file=key, url=HF_URL.format(f), error="missing"))
            continue
        sha = _sha256(p)
        oid = oids.get(f) if "_error" not in oids else (prev_rows.get(key) or {}).get("hf_lfs_sha256")
        rows.append(dict(file=key, url=HF_URL.format(f), size=p.stat().st_size, sha256=sha,
                         hf_lfs_sha256=oid, sha256_matches_hf_lfs=(oid is not None and sha == oid), date=_mtime(p),
                         downloader="curl " + " ".join(CURL_FLAGS), download=DOWNLOAD_LOG["hurricane"]))
    man = dict(source=("ALP (Afroozeh, Kuffo, Boncz, SIGMOD 2024) benchmark binaries, cwida/ALP BENCHMARKING.md "
                       "@31ca0ed; hurricane: SDRBench Hurricane ISABEL 100x500x500 (HF mirror sdrbench/hurricane-isabel"
                       f" @ {HF_REV}), the files ALP's hurricane_isabel.hpp expects"),
               note=("dates are file mtimes (Drive Last-Modified for the zip; local write time for the hurricane "
                     "files, curl was run without -R); downloaded 2026-12-03"),
               hf_tree=hf_tree, files=rows)
    _write_json(man_path, man)
    print(json.dumps([{k: r.get(k) for k in ("file", "size", "sha256_matches_hf_lfs", "error")} for r in rows], indent=0))


# ---------------------------------------------------------------- derivation
def _copy_into_npy(src_stream, dst: Path, dtype, nbytes):
    """Stream bytes into a .npy (memmap); return sha256 of the streamed source bytes."""
    it = np.dtype(dtype).itemsize
    if nbytes % it:
        raise ValueError(f"{dst.name}: {nbytes} bytes is not a multiple of {it}")
    mm = np.lib.format.open_memmap(dst, mode="w+", dtype=np.dtype(dtype), shape=(nbytes // it,))
    raw = mm.view(np.uint8).reshape(-1)
    h = hashlib.sha256()
    pos = 0
    while True:
        b = src_stream.read(BLOCK)
        if not b:
            break
        h.update(b)
        raw[pos: pos + len(b)] = np.frombuffer(b, dtype=np.uint8)
        pos += len(b)
    if pos != nbytes:
        raise ValueError(f"{dst.name}: read {pos} of {nbytes} bytes")
    mm.flush()
    del raw, mm
    return h.hexdigest()


def _data_sha256(p: Path):
    a = np.load(p, mmap_mode="r")
    b = a.view(np.uint8).reshape(-1)
    h = hashlib.sha256()
    for i in range(0, b.size, BLOCK):
        h.update(b[i: i + BLOCK].tobytes())
    return h.hexdigest(), a.dtype.str, int(a.size), int((~np.isfinite(a)).sum()) if a.size < (1 << 31) else None


def derive(only=None):
    DER.mkdir(parents=True, exist_ok=True)
    man_path = DER / "MANIFEST.json"
    man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
    man.setdefault("columns", {})
    man.update(chunk_values=CHUNK, record="one column file = one table, F = 1, field 'value'; frames None",
               alp_commit="31ca0ed11c93c99d3f5b5c30e01a3e1c3832d3ce")
    pub = json.loads((PUB / "MANIFEST.json").read_text(encoding="utf-8"))
    pub_sha = {r["file"]: r.get("sha256") for r in pub["files"]}
    z = zipfile.ZipFile(ZIP)
    zinfo = {i.filename: i for i in z.infolist()}
    for st, kind, fn, dt, group, disp in columns():
        if only and st not in only:
            continue
        dst = DER / f"{st}.npy"
        old = man["columns"].get(st)
        if old and dst.exists() and old.get("equal_to_source") and _sha256(dst) == old.get("derived_sha256"):
            print(st, "present, derived sha256 verified (not rewritten)", flush=True)
            continue
        tmp = DER / f"{st}.npy.tmp"  # written and checked under a temporary name, then os.replace'd
        if kind == "zip":
            info = zinfo[fn]
            if "/" in info.filename or "\\" in info.filename or info.filename != fn:
                raise SystemExit(f"unexpected member name {info.filename!r}")
            with z.open(info) as s:  # ZipExtFile verifies the member CRC-32 at EOF
                src_sha = _copy_into_npy(s, tmp, dt, info.file_size)
            src = dict(source=f"data/public/alp_binaries/raw/complete_binaries.zip!{fn}", member_crc32=f"{info.CRC:08x}",
                       source_bytes=info.file_size, source_sha256=src_sha)
        else:
            p = HURR / fn
            with open(p, "rb") as s:
                src_sha = _copy_into_npy(s, tmp, dt, p.stat().st_size)
            if pub_sha.get(f"hurricane_isabel/{fn}") != src_sha:
                tmp.unlink()
                raise SystemExit(f"{fn}: sha256 differs from data/public/alp_binaries/MANIFEST.json")
            src = dict(source=f"data/public/alp_binaries/hurricane_isabel/{fn}", source_bytes=p.stat().st_size,
                       source_sha256=src_sha)
        dsha, ddt, n, nonfinite = _data_sha256(tmp)
        eq = dsha == src_sha and ddt == np.dtype(dt).str
        if not eq:
            tmp.unlink()
            raise SystemExit(f"{st}: derived data differ from source")
        os.replace(tmp, dst)
        parts = (n + CHUNK - 1) // CHUNK
        man["columns"][st] = dict(src, alp_group=group, alp_name=disp, dtype=np.dtype(dt).str, values=n,
                                  derived=f"{st}.npy", derived_sha256=_sha256(dst), derived_data_sha256=dsha,
                                  equal_to_source=eq, nonfinite=nonfinite, parts=parts,
                                  file_ids=_file_ids(st, n))
        print(st, dt, n, "parts", parts, "equal", eq, flush=True)
        _write_json(man_path, man)
    z.close()


def _file_ids(st, n):
    parts = (n + CHUNK - 1) // CHUNK
    return [st] if parts == 1 else [f"{st}__p{i:03d}" for i in range(parts)]


# ---------------------------------------------------------------- adapter interface
_meta = {}


def _man():
    if "m" not in _meta:
        _meta["m"] = json.loads((DER / "MANIFEST.json").read_text(encoding="utf-8"))
    return _meta["m"]


def files(split="all"):
    """All file ids, in ALP list order. Refuses (ValueError) instead of silently shrinking the split when a
    column is missing from the manifest, not verified equal to its source, or inconsistent with the chunk rule."""
    if split != "all":
        raise ValueError("alpbin has the single split 'all'")
    m = _man()["columns"]
    cols = columns()
    missing = [st for st, *_ in cols if st not in m]
    unequal = [st for st, *_ in cols if st in m and m[st].get("equal_to_source") is not True]
    badids = [st for st, *_ in cols if st in m and m[st].get("file_ids") != _file_ids(st, m[st]["values"])]
    if missing or unequal or badids:
        raise ValueError(f"alpbin/all not usable: missing {missing}, not equal_to_source {unequal}, "
                         f"file_ids inconsistent {badids}")
    out = []
    for st, *_ in cols:
        out += m[st]["file_ids"]
    if len(out) != EXPECTED_FILES:
        raise ValueError(f"alpbin/all has {len(out)} files, expected {EXPECTED_FILES}")
    return out


def load(split, fid):
    if split != "all":
        raise ValueError("alpbin has the single split 'all'")
    st, _, part = fid.partition("__p")
    e = _man()["columns"].get(st)
    if not e or fid not in e["file_ids"]:
        if e and not part:
            raise ValueError(f"{fid} has more than {CHUNK} values; use its parts {e['file_ids'][0]}..")
        raise ValueError(f"{fid} is not an alpbin file id")
    a = np.load(DER / f"{st}.npy", mmap_mode="r")
    if a.size != e["values"]:
        raise ValueError(f"{st}.npy has {a.size} values, manifest says {e['values']}")
    if part:
        i = int(part)
        a = a[i * CHUNK: (i + 1) * CHUNK]
    return Table([np.array(a)], ["value"], None)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "download":
        download()
    elif cmd == "manifest":
        manifest()
    elif cmd == "derive":
        derive(set(sys.argv[2:]) or None)
    else:
        raise SystemExit("usage: alpbin.py download|manifest|derive [stem ...]")
