"""Tier B timing table (PROTOCOL 4.3 / 4.4 / 8; A12): Python reference encode (with discovery), discovery alone,
encode minus discovery, and decode, per file of a run, plus encoder effort. Never compared with Tier A numbers.

python -B bench/timing_tierb.py <dataset> <split> <config> [--root results] [--out-root DIR]
python -B bench/timing_tierb.py --all [--root results] [--out-root DIR]
      [--retime-decode [--reps 5] [--warmup 1] [--files a,b | --sample K]]

Sources: reports/<fid>.json  seconds (encode incl. roots, discovery, planning, fallback; excludes the adapter load),
         discovery.seconds, root_seconds, load_seconds, discovery.evalA/evalB/evalC (template instances evaluated);
         verify.json rows   decode_seconds (decode only, measured in the verify Pool);
         run_manifest.json  encode worker count (legacy runs: unknown).
These are single measurements taken inside multi-process pools, so they carry the load of the other workers; the
conditions are recorded. --retime-decode re-measures decode in this one process, sequentially, in memory, with
warm-up + reps (median and IQR per file) and stores it next to the pool numbers (decode_retimed_*); use it on an
idle machine. Output: <out-root>/<ds>/<split>/<config>/tierb.json (out-root defaults to --root).
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "adapters"))
sys.path.insert(0, str(ROOT / "bench"))


def atomic_json(path: Path, obj, retries: int = 20):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    for k in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if k == retries - 1:
                raise
            time.sleep(0.25)


def med_iqr(x):
    x = np.asarray([v for v in x if v is not None], dtype=float)
    if not x.size:
        return dict(n=0, median=None, iqr=None, total=None)
    return dict(n=int(x.size), median=float(np.median(x)),
                iqr=float(np.percentile(x, 75) - np.percentile(x, 25)), total=float(x.sum()))


def retime(path: Path, reps: int, warm: int):
    from slr.codec import decode
    buf = path.read_bytes()
    ts = []
    for k in range(warm + reps):
        t0 = time.perf_counter()
        decode(buf)
        dt = time.perf_counter() - t0
        if k >= warm:
            ts.append(dt)
    return dict(decode_retimed_s=ts, decode_retimed_median=float(np.median(ts)),
                decode_retimed_iqr=float(np.percentile(ts, 75) - np.percentile(ts, 25)), reps=reps, warmup=warm,
                archive_sha256=hashlib.sha256(buf).hexdigest())


def tierb(od: Path, a):
    reps = {}
    for p in sorted((od / "reports").glob("*.json")):
        try:
            reps[p.stem] = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    ver = json.loads((od / "verify.json").read_text(encoding="utf-8")) if (od / "verify.json").exists() else {}
    vrow = {r["file"]: r for r in ver.get("rows", [])}
    man = json.loads((od / "run_manifest.json").read_text(encoding="utf-8")) if (od / "run_manifest.json").exists() \
        else None
    sel = None
    if a.retime_decode:
        names = sorted(reps)
        if a.files:
            names = [f for f in names if f in set(a.files.split(","))]
        if a.sample and len(names) > a.sample:
            names = [names[i] for i in sorted(set(np.round(np.linspace(0, len(names) - 1, a.sample)).astype(int)))]
        sel = set(names)
    rows = []
    for fid, r in reps.items():
        disc = r.get("discovery") or {}
        enc = r.get("seconds")
        ds_ = disc.get("seconds") if isinstance(disc, dict) else None
        v = vrow.get(fid, {})
        row = dict(file=fid, n=r.get("n"), raw_bytes=r.get("raw_bytes"), archive_bytes=r.get("bytes"),
                   encode_s=enc, discovery_s=ds_,
                   encode_minus_discovery_s=(enc - (ds_ or 0.0)) if enc is not None else None,
                   root_s=r.get("root_seconds"), load_s=r.get("load_seconds"),
                   decode_s=v.get("decode_seconds"), decode_exact=v.get("exact"),
                   evalA=disc.get("evalA"), evalB=disc.get("evalB"), evalC=disc.get("evalC"),
                   freeze_digest=r.get("freeze_digest"))
        if sel is not None and fid in sel:
            row.update(retime(od / "archives" / f"{fid}.slr", a.reps, a.warmup))
        rows.append(row)
    N = sum(r["n"] or 0 for r in rows)
    raw = sum(r["raw_bytes"] or 0 for r in rows)

    def tot(k):
        v = [r[k] for r in rows if r.get(k) is not None]
        return float(sum(v)) if len(v) == len(rows) and rows else None

    T = {k: tot(k) for k in ("encode_s", "discovery_s", "encode_minus_discovery_s", "decode_s", "root_s")}
    rate = lambda s: (raw / 1e6 / s) if s else None  # noqa: E731
    out = dict(dataset=od.parent.parent.name, split=od.parent.name, config=od.name,
               generated=_dt.datetime.now().astimezone().isoformat(timespec="seconds"),
               tier="B (Python reference implementation; reported separately, never in a Tier A column)",
               conditions=dict(encode_workers=[x.get("workers") for x in man.get("runs", [])] if man else None,
                               verify_workers=ver.get("workers"), python=sys.version.split()[0],
                               note="single measurement per file inside a multi-process pool (other workers and "
                                    "jobs running); encode excludes the adapter load; decode excludes source load "
                                    "and comparison"),
               files=len(rows), n=N, raw_MB=raw / 1e6,
               totals_s=T, MBps=dict(encode=rate(T["encode_s"]), encode_minus_discovery=rate(T["encode_minus_discovery_s"]),
                                     decode=rate(T["decode_s"])),
               Mrec_per_s=dict(decode=(N / 1e6 / T["decode_s"]) if T["decode_s"] else None,
                               encode=(N / 1e6 / T["encode_s"]) if T["encode_s"] else None),
               per_file=dict(encode_s=med_iqr(r["encode_s"] for r in rows),
                             discovery_s=med_iqr(r["discovery_s"] for r in rows),
                             decode_s=med_iqr(r["decode_s"] for r in rows)),
               effort=dict(evalA=med_iqr(r["evalA"] for r in rows), evalB=med_iqr(r["evalB"] for r in rows),
                           evalC=med_iqr(r["evalC"] for r in rows)),
               missing_decode=sorted(r["file"] for r in rows if r["decode_s"] is None),
               retimed=dict(files=len(sel), reps=a.reps, warmup=a.warmup,
                            decode_s=med_iqr(r.get("decode_retimed_median") for r in rows)) if sel is not None else None,
               rows=sorted(rows, key=lambda r: r["file"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?")
    ap.add_argument("split", nargs="?")
    ap.add_argument("config", nargs="?")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--root", default=str(ROOT / "results"))
    ap.add_argument("--out-root", default="")
    ap.add_argument("--retime-decode", action="store_true")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--files", default="")
    ap.add_argument("--sample", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.root)
    out_root = Path(a.out_root) if a.out_root else root
    if a.all:
        try:
            from run_slr import CONFIGS
            known = set(CONFIGS)
        except Exception:
            known = set()
        runs = [p for p in sorted(root.glob("*/*/*")) if p.is_dir() and (p / "reports").is_dir()
                and (p.name in known or p.name.startswith("abl-"))]
    else:
        if not (a.dataset and a.split and a.config):
            raise SystemExit("give <dataset> <split> <config> or --all")
        runs = [root / a.dataset / a.split / a.config]
    for od in runs:
        t = tierb(od, a)
        if not t["files"]:
            print(f"TIERB {od} skipped: no reports", flush=True)
            continue
        dst = out_root / t["dataset"] / t["split"] / t["config"] / "tierb.json"
        atomic_json(dst, t)
        T = t["totals_s"]
        print(f"TIERB {t['dataset']}/{t['split']}/{t['config']} files={t['files']} encode={T['encode_s']}s "
              f"discovery={T['discovery_s']}s decode={T['decode_s']}s -> {dst}", flush=True)


if __name__ == "__main__":
    main()
