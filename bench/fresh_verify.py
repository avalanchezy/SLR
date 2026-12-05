"""Fresh-process exactness for baselines (PROTOCOL 3.2 / 4.2).

two_pool(jobs, encode_fn, decode_fn, workers, blob_root, keep=False) -> {fid: row}
  jobs       list of (dataset, split, fid)
  encode_fn  module-level f(dataset, split, fid, blobdir: Path) -> dict(sizes={key: int}, extra={...})
             writes one blob (or several) per size key under blobdir; must charge every byte needed to reconstruct
             the exact record (incl. frame table via bench/common_frames.py, headers, metadata).
  decode_fn  module-level f(dataset, split, fid, blobdir: Path) -> {key: bool}; decodes each blob and compares the
             words bitwise with the source re-loaded through adapters/registry.py.
Encoding runs in Pool #1. After Pool #1 is closed, decoding runs in a NEW Pool #2, so no decode happens in a process
that encoded. Every size key K gets a flag K_exact (False if missing from decode_fn's answer). Blobs are deleted
unless keep=True. Rows carry n (records) from the encode side if encode_fn returns extra['n'].
"""
from __future__ import annotations

import shutil
from functools import partial
from multiprocessing import Pool
from pathlib import Path


def _enc(encode_fn, blob_root, job):
    ds, split, fid = job
    bd = Path(blob_root) / ds / split / fid
    bd.mkdir(parents=True, exist_ok=True)
    try:
        r = encode_fn(ds, split, fid, bd)
        return fid, r, None
    except Exception as e:  # reported, never silently dropped
        return fid, None, f"{type(e).__name__}: {e}"


def _dec(decode_fn, blob_root, job):
    ds, split, fid = job
    bd = Path(blob_root) / ds / split / fid
    try:
        return fid, decode_fn(ds, split, fid, bd), None
    except Exception as e:
        return fid, {}, f"{type(e).__name__}: {e}"


def two_pool(jobs, encode_fn, decode_fn, workers=4, blob_root="work/blobs", keep=False, log=print):
    blob_root = Path(blob_root)
    rows, errors = {}, {}
    with Pool(workers) as p1:
        for fid, r, err in p1.imap_unordered(partial(_enc, encode_fn, str(blob_root)), jobs):
            if err:
                errors[fid] = "encode " + err
                log(f"{fid} ENCODE-ERROR {err}")
                continue
            rows[fid] = dict(file=fid, **r.get("extra", {}), **r["sizes"])
            rows[fid]["_keys"] = list(r["sizes"].keys())
    ok_jobs = [j for j in jobs if j[2] in rows]
    with Pool(workers) as p2:  # fresh processes: none of them encoded anything
        for fid, flags, err in p2.imap_unordered(partial(_dec, decode_fn, str(blob_root)), ok_jobs):
            row = rows[fid]
            for k in row.pop("_keys"):
                row[k + "_exact"] = bool(flags.get(k, False))
            if err:
                row["decode_error"] = err
                log(f"{fid} DECODE-ERROR {err}")
    for fid, e in errors.items():
        rows[fid] = dict(file=fid, error=e)
    if not keep:
        for j in jobs:
            shutil.rmtree(blob_root / j[0] / j[1] / j[2], ignore_errors=True)
    return rows
