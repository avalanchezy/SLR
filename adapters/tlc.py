"""NYC TLC High Volume FHV trip records 2023-04 adapter (D6, HELD-OUT).

Source: https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_2023-04.parquet
  -> data/public/tlc/fhvhv_tripdata_2023-04.parquet (MANIFEST.json there: url, size, sha256, date).
  19,144,903 rows, one row group, 24 columns (parquet-cpp-arrow 12.0.0).

Record (PROTOCOL 2, "numeric fare/time columns as stored in the parquet"): every non-string column, in parquet order,
with its stored physical type:
  request_datetime, on_scene_datetime, pickup_datetime, dropoff_datetime   int64  (timestamp[us], stored INT64 microseconds)
  PULocationID, DOLocationID                                               int32  (stored INT32)
  trip_miles                                                               f64
  trip_time                                                                int64  (seconds)
  base_passenger_fare, tolls, bcf, sales_tax, congestion_surcharge, airport_fee, tips, driver_pay   f64 (dollars)
  = 16 fields, 120 B/row.
Drop rule: every string column is excluded (8 columns: hvfhs_license_num, dispatching_base_num, originating_base_num,
  shared_request_flag, shared_match_flag, access_a_ride_flag, wav_request_flag, wav_match_flag). No method sees them.
Null rule: only on_scene_datetime has nulls (5,138,317 rows). A null is stored as INT64_MIN (numpy's NaT word); derive()
  asserts that no non-null value equals INT64_MIN and that every other numeric column has no null, so the mapping is a
  bijection on this file. f64 values are kept bitwise as stored (no NaN occurs; counted in the MANIFEST).
Chunking: files of 2^20 rows in file order (c000 ... c018, the last has 270,535 rows), identical for every method;
  the same rule as adapters/ais.py.

derive() writes data_derived/tlc/cNNN/<field>.npy + data_derived/tlc/MANIFEST.json (source sha256, per-chunk sha256, and an
equality check: an independent second read of the parquet is compared bitwise with every chunk, incl. the null mask),
after check_source() has matched the download with data/public/tlc/MANIFEST.json (size + sha256).
CLI: python -B adapters/tlc.py [derive|check]   (check = download integrity only; exits non-zero on mismatch).
"""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from slr.codec import Table  # noqa: E402

SRC = ROOT / "data" / "public" / "tlc" / "fhvhv_tripdata_2023-04.parquet"
DL_MANIFEST = ROOT / "data" / "public" / "tlc" / "MANIFEST.json"
URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_2023-04.parquet"
DER = ROOT / "data_derived" / "tlc"
FIELDS = [("request_datetime", "<i8"), ("on_scene_datetime", "<i8"), ("pickup_datetime", "<i8"),
          ("dropoff_datetime", "<i8"), ("PULocationID", "<i4"), ("DOLocationID", "<i4"), ("trip_miles", "<f8"),
          ("trip_time", "<i8"), ("base_passenger_fare", "<f8"), ("tolls", "<f8"), ("bcf", "<f8"), ("sales_tax", "<f8"),
          ("congestion_surcharge", "<f8"), ("airport_fee", "<f8"), ("tips", "<f8"), ("driver_pay", "<f8")]
NAMES = [k for k, _ in FIELDS]
MONEY = ["base_passenger_fare", "tolls", "bcf", "sales_tax", "congestion_surcharge", "airport_fee", "tips", "driver_pay"]
TIMES = ["request_datetime", "on_scene_datetime", "pickup_datetime", "dropoff_datetime"]
NULL_I8 = np.iinfo(np.int64).min
CHUNK = 1 << 20
_cache = {}


def _column_words(table, name, dt):
    """Stored values of one parquet column as a numpy array of dtype dt; nulls -> NULL_I8 (int64 only)."""
    import pyarrow as pa
    col = table.column(name)
    typ = col.type
    if pa.types.is_timestamp(typ):
        assert typ.unit == "us", (name, typ)
        col = col.cast(pa.int64())
    if col.null_count:
        assert np.dtype(dt) == np.dtype("<i8"), f"nulls in non-int64 column {name}"
        mask = col.is_null().to_numpy(zero_copy_only=False)
        x = col.fill_null(0).to_numpy(zero_copy_only=False).astype(dt, copy=True)
        assert not (x[~mask] == NULL_I8).any(), f"{name}: a stored value equals the null sentinel"
        x[mask] = NULL_I8
        return x, int(mask.sum())
    x = col.to_numpy(zero_copy_only=False)
    assert x.dtype == np.dtype(dt), (name, x.dtype, dt)
    return np.ascontiguousarray(x), 0


def derive():
    """Column-at-a-time (peak memory ~0.5 GB): each column is read, mapped, and cut into the chunk files."""
    src_sha = check_source()
    import pyarrow as pa
    import pyarrow.parquet as pq
    DER.mkdir(parents=True, exist_ok=True)
    pf = pq.ParquetFile(SRC)
    schema = pf.schema_arrow
    strings = [f.name for f in schema if pa.types.is_string(f.type) or pa.types.is_large_string(f.type)]
    numeric = [f.name for f in schema if f.name not in strings]
    assert numeric == NAMES, numeric
    n = pf.metadata.num_rows
    nfiles = (n + CHUNK - 1) // CHUNK
    nulls, nans, sha = {}, {}, {f"c{i:03d}": {} for i in range(nfiles)}
    for k, dt in FIELDS:
        x, nulls[k] = _column_words(pf.read(columns=[k]), k, dt)
        assert x.size == n
        if np.dtype(dt).kind == "f":
            nans[k] = int(np.isnan(x).sum())
        for i in range(nfiles):
            d = DER / f"c{i:03d}"
            d.mkdir(exist_ok=True)
            np.save(d / f"{k}.npy", np.ascontiguousarray(x[i * CHUNK:(i + 1) * CHUNK]))
            sha[f"c{i:03d}"][k] = hashlib.sha256((d / f"{k}.npy").read_bytes()).hexdigest()
        del x
        print("wrote", k, flush=True)
    files = [dict(file=f"c{i:03d}", rows=int(min(n, (i + 1) * CHUNK) - i * CHUNK), npy_sha256=sha[f"c{i:03d}"])
             for i in range(nfiles)]
    # equality check: an independent second read of the parquet (pq.read_table, raw arrow arrays) vs every chunk
    eq = {}
    for k, dt in FIELDS:
        col = pq.read_table(SRC, columns=[k]).column(k)
        if pa.types.is_timestamp(col.type):
            col = col.cast(pa.int64())
        valid = col.is_valid().to_numpy(zero_copy_only=False)
        ref = col.fill_null(0).to_numpy(zero_copy_only=False) if col.null_count else col.to_numpy(zero_copy_only=False)
        ok = True
        for i in range(nfiles):
            sl = slice(i * CHUNK, (i + 1) * CHUNK)
            got = np.load(DER / f"c{i:03d}" / f"{k}.npy")
            r, v = ref[sl], valid[sl]
            ok &= got.dtype == np.dtype(dt) and got.size == r.size
            ok &= bool(np.array_equal(got[v].view(np.uint8), np.ascontiguousarray(r[v]).astype(dt).view(np.uint8)))
            ok &= bool((got[~v] == NULL_I8).all())
        eq[k] = bool(ok)
        del col, ref, valid
        print("equal", k, ok, flush=True)
    man = dict(source_url=URL, source=str(SRC.relative_to(ROOT)).replace("\\", "/"),
               source_sha256=src_sha, rows=int(n), fields=NAMES,
               dtypes=[np.dtype(dt).str for _, dt in FIELDS], dropped_string_columns=strings,
               null_rule="null -> INT64_MIN (only on_scene_datetime has nulls); no other column has nulls",
               null_counts=nulls, nan_counts=nans, chunk_rows=CHUNK, layout="data_derived/tlc/<file>/<field>.npy",
               files=files,
               equality_check=dict(method="second pyarrow read of each column vs every chunk file, bitwise, "
                                          "incl. null mask -> INT64_MIN", per_column=eq, ok=all(eq.values())),
               derived_on=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    (DER / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(json.dumps({k: man[k] for k in ("rows", "null_counts", "nan_counts", "equality_check")}, indent=1))
    if not man["equality_check"]["ok"]:
        raise SystemExit("TLC derive equality check FAILED")


def _manifest():
    if "m" not in _cache:
        _cache["m"] = json.loads((DER / "MANIFEST.json").read_text(encoding="utf-8"))
    return _cache["m"]


def files(split="all"):
    if split != "all":
        raise ValueError(split)
    return [f["file"] for f in _manifest()["files"]]


def load(split, fid):
    if split != "all":
        raise ValueError(split)
    cols = [np.ascontiguousarray(np.load(DER / fid / f"{k}.npy")) for k in NAMES]
    for c, (k, dt) in zip(cols, FIELDS):
        assert c.dtype == np.dtype(dt), (k, c.dtype)
    return Table(cols, list(NAMES), None)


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
    # python -B adapters/tlc.py [derive|check]   (default derive; both start with check_source())
    if sys.argv[1:] == ["check"]:
        check_source()
    elif sys.argv[1:] in ([], ["derive"]):
        derive()
    else:
        raise SystemExit("usage: tlc.py [derive|check]")
