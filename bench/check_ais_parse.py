"""AIS audit (D5, PROTOCOL 2): the derived npz equals the NOAA CSV text, bitwise, for every row and every recorded field.

python -I -B bench/check_ais_parse.py [--rows N] [--write-manifest] [--out PATH] [--chunk 500000]
  default: all 8,156,509 rows (--all is accepted as an alias); --rows N audits only the first N rows (smoke).
  --write-manifest stores the result as "equality_check" in data_derived/ais/MANIFEST.json (refused unless every row
  was checked); the result is always written to --out (default work/smoke/exactness/ais_parse_check.json).

Independent of the pandas parse in adapters/ais.py: the CSV is read with the csv module (quoted fields handled),
columns are located by header name, and
  - MMSI: decimal text (digits only) -> int, equal to the npz u32 value, and < 2^32;
  - BaseDateTime: strict 'YYYY-MM-DDTHH:MM:SS' -> seconds since 1970-01-01 (UTC, proleptic Gregorian via
    datetime.date), equal to the npz int64;
  - LAT LON SOG COG Heading Length Width Draft: Python float() of the text (correctly rounded), empty -> NaN,
    compared as 64-bit words with the npz f64 (NaN-vs-NaN with a different payload is counted separately).
Also checked: CSV row count == npz length == manifest rows, field count per row, empty-text counts == the manifest
nan_counts, sha256 of the zip == manifest source_sha256 and of the npz == manifest npz_sha256.
The zip is untrusted input: run with python -I; it is only read and parsed, nothing in it is executed.
"""
from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import io
import itertools
import json
import os
import time
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "public" / "ais_noaa_2023_01_01" / "AIS_2023_01_01.zip"
DER = ROOT / "data_derived" / "ais"
NPZ = DER / "AIS_2023_01_01.npz"
FLOATS = ["LAT", "LON", "SOG", "COG", "Heading", "Length", "Width", "Draft"]
EPOCH = _dt.date(1970, 1, 1).toordinal()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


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


_day_cache = {}


def parse_dt(s: str):
    """Strict ISO 'YYYY-MM-DDTHH:MM:SS' -> epoch seconds, or None if malformed."""
    if len(s) != 19 or s[4] != "-" or s[7] != "-" or s[10] != "T" or s[13] != ":" or s[16] != ":":
        return None
    d = s[:10]
    day = _day_cache.get(d)
    if day is None:
        try:
            if not (d[:4].isdigit() and d[5:7].isdigit() and d[8:10].isdigit()):
                return None
            day = _dt.date(int(d[:4]), int(d[5:7]), int(d[8:10])).toordinal() - EPOCH
        except ValueError:
            return None
        _day_cache[d] = day
    hh, mm, ss = s[11:13], s[14:16], s[17:19]
    if not (hh.isdigit() and mm.isdigit() and ss.isdigit()):
        return None
    h, m, sec = int(hh), int(mm), int(ss)
    if h > 23 or m > 59 or sec > 59:
        return None
    return day * 86400 + h * 3600 + m * 60 + sec


def _examples(s, diff, lo, txt, npz_col, conv):
    for j in np.flatnonzero(diff)[:max(0, 5 - len(s["examples"]))]:
        s["examples"].append(dict(row=int(lo + j), text=txt[j], npz=conv(npz_col[lo + j])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--all", action="store_true", help="alias of the default (every row)")
    ap.add_argument("--chunk", type=int, default=500_000)
    ap.add_argument("--write-manifest", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "work" / "smoke" / "exactness" / "ais_parse_check.json"))
    a = ap.parse_args()
    t0 = time.time()
    man = json.loads((DER / "MANIFEST.json").read_text(encoding="utf-8"))
    npz_sha = sha256_file(NPZ)
    src_sha = sha256_file(SRC)
    z = np.load(NPZ)
    D = {k: z[k] for k in z.files}
    n_npz = int(D["MMSI"].shape[0])
    words = {c: D[c].view(np.uint64) for c in FLOATS}
    limit = a.rows or None
    fields = ["MMSI", "BaseDateTime"] + FLOATS
    st = {c: dict(mismatches=0, nan_payload_only=0, empty_text=0, parse_errors=0, examples=[]) for c in fields}
    bad_rows, i, rest = 0, 0, 0
    nan = float("nan")
    with zipfile.ZipFile(SRC) as zf:
        name = zf.namelist()[0]
        with zf.open(name) as raw:  # zipfile verifies the member's CRC-32 when the stream is read to EOF
            f = io.TextIOWrapper(raw, encoding="utf-8", newline="")
            rd = csv.reader(f)
            header = next(rd)
            idx = {c: header.index(c) for c in fields}
            width = len(header)
            while True:
                take = a.chunk if limit is None else min(a.chunk, limit - i)
                if take <= 0:
                    break
                rows = list(itertools.islice(rd, take))
                if not rows:
                    break
                k = len(rows)
                short = [j for j, r in enumerate(rows) if len(r) != width]
                if short:
                    bad_rows += len(short)
                    for j in short:
                        rows[j] = (rows[j] + [""] * width)[:width]
                cols = list(zip(*rows))
                lo, hi = i, i + k
                if hi > n_npz:
                    raise SystemExit(f"CSV has more rows than the npz ({hi} > {n_npz})")
                # MMSI: digits only, < 2^32, equal to the u32 value
                txt = cols[idx["MMSI"]]
                ok = np.fromiter((t.isdigit() for t in txt), bool, k)
                vals = np.fromiter((int(t) if o else -1 for t, o in zip(txt, ok)), np.int64, k)
                ok &= (vals >= 0) & (vals < 2 ** 32)
                s = st["MMSI"]
                s["parse_errors"] += int((~ok).sum())
                diff = ~ok | (vals != D["MMSI"][lo:hi].astype(np.int64))
                s["mismatches"] += int(diff.sum())
                _examples(s, diff, lo, txt, D["MMSI"], int)
                # BaseDateTime: strict ISO text -> epoch seconds
                txt = cols[idx["BaseDateTime"]]
                parsed = [parse_dt(t) for t in txt]
                ok = np.fromiter((p is not None for p in parsed), bool, k)
                vals = np.fromiter((p if p is not None else 0 for p in parsed), np.int64, k)
                s = st["BaseDateTime"]
                s["parse_errors"] += int((~ok).sum())
                diff = ~ok | (vals != D["BaseDateTime"][lo:hi])
                s["mismatches"] += int(diff.sum())
                _examples(s, diff, lo, txt, D["BaseDateTime"], int)
                # floats: float(text) bitwise, empty -> NaN
                for c in FLOATS:
                    txt = cols[idx[c]]
                    s = st[c]
                    out = np.empty(k, np.float64)
                    perr = empty = 0
                    for j, t in enumerate(txt):
                        if t:
                            try:
                                out[j] = float(t)
                            except ValueError:
                                out[j] = nan
                                perr += 1
                        else:
                            out[j] = nan
                            empty += 1
                    s["parse_errors"] += perr
                    s["empty_text"] += empty
                    neq = out.view(np.uint64) != words[c][lo:hi]
                    both_nan = np.isnan(out) & np.isnan(D[c][lo:hi])
                    s["nan_payload_only"] += int((neq & both_nan).sum())
                    diff = neq & ~both_nan
                    s["mismatches"] += int(diff.sum())
                    _examples(s, diff, lo, txt, D[c], float)
                i = hi
                print(f"rows {i:,} checked ({time.time() - t0:.0f}s)", flush=True)
            if limit is None:
                rest = sum(1 for _ in rd)  # must be 0: every CSV row was compared
    full = limit is None
    csv_rows = i + rest if full else None
    total = sum(s["mismatches"] + s["nan_payload_only"] + s["parse_errors"] for s in st.values())
    nan_ok = {c: st[c]["empty_text"] == man.get("nan_counts", {}).get(c) for c in FLOATS} if full else None
    res = dict(check="AIS npz vs NOAA CSV text, every recorded field, bitwise",
               script="bench/check_ais_parse.py", script_sha256=sha256_file(Path(__file__)),
               date=_dt.datetime.now().astimezone().isoformat(timespec="seconds"),
               method="csv module + int()/strict ISO-8601/float() per value; f64 compared as 64-bit words",
               rows_checked=i, rows_csv=csv_rows, rows_npz=n_npz, rows_manifest=man.get("rows"),
               full_coverage=bool(full and csv_rows == i == n_npz == man.get("rows")), malformed_rows=bad_rows,
               source_sha256_ok=src_sha == man.get("source_sha256"), npz_sha256_ok=npz_sha == man.get("npz_sha256"),
               empty_text_equals_manifest_nan_counts=nan_ok, mismatches_total=total, fields=st,
               seconds=round(time.time() - t0, 1))
    res["pass"] = bool(res["full_coverage"] and total == 0 and bad_rows == 0 and res["source_sha256_ok"]
                       and res["npz_sha256_ok"] and all((nan_ok or {}).values()))
    atomic_json(Path(a.out), res)
    print("rows checked", i, "mismatches", total, "pass", res["pass"], "->", a.out)
    for c, s in st.items():
        print(f"  {c:13s} mismatches={s['mismatches']} nan_payload_only={s['nan_payload_only']} "
              f"parse_errors={s['parse_errors']} empty={s['empty_text']}")
    if a.write_manifest:
        if not full:
            raise SystemExit("--write-manifest needs a full audit (no --rows)")
        man = json.loads((DER / "MANIFEST.json").read_text(encoding="utf-8"))  # re-read: keep every existing key
        man["equality_check"] = res
        atomic_json(DER / "MANIFEST.json", man)
        print("equality_check written to", DER / "MANIFEST.json")
    if total or bad_rows:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
