"""UCI individual household electric power consumption adapter (D10, HELD-OUT CONTROL).

Source: the official UCI archive, dataset 235
  https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip
  -> data/public/uci/individual_household_electric_power_consumption.zip (MANIFEST.json there: url, size, sha256, date),
  member household_power_consumption.txt (';'-separated, CRLF, 2,075,259 data rows, minute cadence 2006-12-16..2010-11-26).

Record (PROTOCOL 2, "9 columns"): the 9 text columns become 8 numeric fields, in file order:
  t                      int64  Date (d/m/yyyy, not zero-padded) + Time (hh:mm:ss) as naive seconds since 1970-01-01
                                (the timestamps are local wall-clock time; they are converted as if UTC, no DST shift)
  Global_active_power, Global_reactive_power, Voltage, Global_intensity, Sub_metering_1, Sub_metering_2,
  Sub_metering_3         f64    correctly rounded parse of the decimal text (Python float()); missing -> NaN
                                (the canonical quiet NaN 0x7FF8000000000000)
Missing values: 25,979 rows carry '?' in the first six numeric columns and an empty string in Sub_metering_3. The derive
step checks that this token rule holds on every row, so the numeric record (NaN) determines the text token.
Round trip: every parsed value is formatted back with the number of decimals of its text (f"{v:.{d}f}") and compared
with the text; every timestamp is formatted back to the Date/Time text and compared. Counts go into the MANIFEST.

Chunking: files of 2^20 rows (c000, c001), identical for every method (same rule as adapters/ais.py).
derive() writes data_derived/uci/household_power.npz + data_derived/uci/MANIFEST.json, after check_source() has matched the
download with data/public/uci/MANIFEST.json (size + sha256). CLI: python -B adapters/uci.py [derive|check].
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from slr.codec import Table  # noqa: E402

SRC = ROOT / "data" / "public" / "uci" / "individual_household_electric_power_consumption.zip"
DL_MANIFEST = ROOT / "data" / "public" / "uci" / "MANIFEST.json"
MEMBER = "household_power_consumption.txt"
DER = ROOT / "data_derived" / "uci"
NPZ = DER / "household_power.npz"
VALS = ["Global_active_power", "Global_reactive_power", "Voltage", "Global_intensity", "Sub_metering_1",
        "Sub_metering_2", "Sub_metering_3"]
NAMES = ["t"] + VALS
CHUNK = 1 << 20
MISSING_TOKEN = ["?"] * 6 + [""]   # per numeric column, checked on every row by derive()
_cache = {}
_EPOCH_DAY0 = datetime(1970, 1, 1, tzinfo=timezone.utc).toordinal()


def _date_secs(date_s: str, time_s: str) -> int:
    d, m, y = date_s.split("/")
    hh, mm, ss = time_s.split(":")
    days = datetime(int(y), int(m), int(d)).toordinal() - _EPOCH_DAY0
    return days * 86400 + int(hh) * 3600 + int(mm) * 60 + int(ss)


def _fmt_t(t: int) -> str:
    dt = datetime.fromtimestamp(int(t), tz=timezone.utc)
    return f"{dt.day}/{dt.month}/{dt.year};{dt.hour:02d}:{dt.minute:02d}:{dt.second:02d}"


def _top_counts(x, k):
    u, c = np.unique(x, return_counts=True)
    o = np.argsort(-c, kind="stable")[:k]
    return {str(int(u[i])): int(c[i]) for i in o}


def derive():
    src_sha = check_source()
    DER.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(SRC) as z:
        info = z.getinfo(MEMBER)
        txt = z.read(MEMBER).decode("ascii")          # zipfile verifies the CRC-32
    lines = txt.split("\r\n")
    header = lines[0]
    assert header == "Date;Time;" + ";".join(VALS), header
    body = [ln for ln in lines[1:] if ln]
    assert len(body) == len(lines) - 2 and lines[-1] == "", "unexpected blank lines inside the file"
    n = len(body)
    t = np.empty(n, "<i8")
    v = np.empty((len(VALS), n), "<f8")
    rt_mismatch = [0] * len(VALS)
    t_mismatch = 0
    token_violation = 0
    n_missing = [0] * len(VALS)
    for i, ln in enumerate(body):
        p = ln.split(";")
        assert len(p) == 9, (i, ln)
        t[i] = _date_secs(p[0], p[1])
        if _fmt_t(t[i]) != p[0] + ";" + p[1]:
            t_mismatch += 1
        for j in range(len(VALS)):
            s = p[2 + j]
            if s in ("?", ""):
                v[j, i] = np.nan
                n_missing[j] += 1
                if s != MISSING_TOKEN[j]:
                    token_violation += 1
                continue
            x = float(s)                                 # correctly rounded decimal -> binary64
            v[j, i] = x
            d = len(s.split(".")[1]) if "." in s else 0
            if f"{x:.{d}f}" != s:
                rt_mismatch[j] += 1
    # a row is either fully missing (all 7 numeric) or fully present
    miss = np.isnan(v)
    mixed = int(((miss.sum(0) > 0) & (miss.sum(0) < len(VALS))).sum())
    out = {"t": t}
    for j, k in enumerate(VALS):
        out[k] = np.ascontiguousarray(v[j])
    # NaN words must all be the canonical quiet NaN (np.nan)
    nan_words = {k: sorted({int(w) for w in out[k].view("<u8")[np.isnan(out[k])]}) for k in VALS}
    np.savez(NPZ, **out)
    back = np.load(NPZ)
    reload_equal = all(np.array_equal(back[k].view(np.uint8), out[k].view(np.uint8)) for k in NAMES)
    man = dict(
        source_url="https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip",
        source=str(SRC.relative_to(ROOT)).replace("\\", "/"),
        source_sha256=src_sha, member=MEMBER, member_bytes=info.file_size,
        member_crc32=info.CRC, rows=n, fields=NAMES, dtypes=[str(out[k].dtype) for k in NAMES],
        npz=str(NPZ.relative_to(ROOT)).replace("\\", "/"), npz_sha256=hashlib.sha256(NPZ.read_bytes()).hexdigest(),
        chunk_rows=CHUNK, files=[f"c{i:03d}" for i in range((n + CHUNK - 1) // CHUNK)],
        nan_counts={k: int(np.isnan(out[k]).sum()) for k in VALS}, nan_words=nan_words,
        checks=dict(values_checked=int(n * len(VALS) - sum(n_missing)), value_text_roundtrip_mismatch=rt_mismatch,
                    timestamps_checked=n, timestamp_text_roundtrip_mismatch=t_mismatch,
                    missing_token_rule=MISSING_TOKEN, missing_token_violations=token_violation,
                    partially_missing_rows=mixed, npz_reload_equal=bool(reload_equal),
                    t_strictly_increasing=bool((np.diff(t) > 0).all()),
                    t_step_counts=_top_counts(np.diff(t), 20)),
        ok=bool(sum(rt_mismatch) == 0 and t_mismatch == 0 and token_violation == 0 and reload_equal),
        derived_on=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    (DER / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps({k: man[k] for k in ("rows", "nan_counts", "checks", "ok")}, indent=1))
    if not man["ok"]:
        raise SystemExit("UCI derive checks FAILED (see MANIFEST.json)")


def _all():
    if "d" not in _cache:
        z = np.load(NPZ)
        _cache["d"] = {k: z[k] for k in z.files}
    return _cache["d"]


def files(split="all"):
    if split != "all":
        raise ValueError(split)
    n = int(json.loads((DER / "MANIFEST.json").read_text(encoding="utf-8"))["rows"])
    return [f"c{i:03d}" for i in range((n + CHUNK - 1) // CHUNK)]


def load(split, fid):
    if split != "all":
        raise ValueError(split)
    d = _all()
    i = int(fid[1:])
    sl = slice(i * CHUNK, (i + 1) * CHUNK)
    return Table([np.ascontiguousarray(d[k][sl]) for k in NAMES], list(NAMES), None)


def check_source() -> str:
    """Download integrity: size and sha256 of SRC vs DL_MANIFEST (data/public/<ds>/MANIFEST.json). SystemExit on any
    mismatch, so derive() never reads a corrupted or replaced download. Returns the sha256."""
    want = json.loads(DL_MANIFEST.read_text(encoding="utf-8"))
    h, size = hashlib.sha256(), 0
    with SRC.open("rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
            size += len(b)
    got = h.hexdigest()
    ok = got == want["sha256"] and size == int(want["size"])
    print(f"{SRC.name}: size {size} (manifest {want['size']}) sha256 {got} -> {'OK' if ok else 'MISMATCH'}")
    if not ok:
        raise SystemExit(f"download check FAILED for {SRC} against {DL_MANIFEST}")
    return got


if __name__ == "__main__":
    # python -B adapters/uci.py [derive|check]   (default derive; both start with check_source())
    if sys.argv[1:] == ["check"]:
        check_source()
    elif sys.argv[1:] in ([], ["derive"]):
        derive()
    else:
        raise SystemExit("usage: uci.py [derive|check]")
