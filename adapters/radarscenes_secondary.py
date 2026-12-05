"""RadarScenes secondary record definitions (D2 secondary; PROTOCOL 2).

Source: data_derived/radarscenes/<sequence>/radar_data.h5, the CRC-checked byte copies of the Zenodo 4559821 zip members
(sha256 per sequence in data_derived/radarscenes/MANIFEST.json, written by adapters/radarscenes.extract()). Read-only;
data/public/radarscenes/RadarScenes.zip is not reopened. adapters/radarscenes.py is imported read-only for the split
definition and the primary loader. Splits are identical to the primary: fit = ids divisible by 10 (15 sequences),
heldout = the other 143 (also heldout_mod3).

Two views, dispatched by adapters/registry.py through view(dataset):

radarscenes_odo   The `odometry` table of each sequence, 6 fields as stored, row order as stored:
                  timestamp int64, x_seq, y_seq, yaw_seq, vx, yaw_rate f32 (8 + 5*4 = 28 B/row raw). frames = None.
radarscenes_full  "Full row" = the primary 11-field record + the annotation side-car (uuid S32, track_id S32,
                  label_id u1). slr.codec.Table cannot hold strings, so:
                    load(split, fid)            -> the primary 11-field record, identical to registry.load('radarscenes')
                    annotation_bytes(split, fid)-> bytes of ONE fixed generic route, charged to EVERY method:
                  ANNOTATION ROUTE "rsa1-fieldsplit-zstd9": b"RSA1" + uvarint(n) + for uuid, track_id, label_id in that
                  order: uvarint(len(blob)) + blob, blob = zstandard level-9 (default parameters, one frame) of the
                  column's raw HDF5 words (S32: n*32 bytes incl. NUL padding; label_id: n bytes).
                  full-row bytes(method, seq) = primary bytes(method, seq) + annotation_bytes(split, seq).
                  The primary bytes are REUSED from the primary runs (results/radarscenes/<split>/<config>/reports/<seq>.json
                  "bytes", and results/radarscenes/<split>/baselines/*.jsonl); no method is re-run on radarscenes_full.
                  annotation_exact(split, fid): the route decoded in a fresh process (bench/fresh_verify.two_pool) and
                  compared bytewise with the HDF5 columns; stored by the `annot` command in
                  data_derived/radarscenes_secondary/annotation_<split>.jsonl, one row per sequence:
                  {file, n, annotation_bytes, annotation_exact, route, _uuid_bytes, _track_id_bytes, _label_id_bytes,
                   _header_bytes, _raw_bytes, _sha256}; a failed sequence has {file, error|decode_error, route,
                   annotation_exact: false}.
                  The accessors read ONLY that stored run: annotation_exact() is False and annotation_bytes() is None
                  when the row is missing or failed (annotation_status() says which); nothing is recomputed unless
                  allow_inprocess=True (smoke only, not a PROTOCOL 4.2 check).

CLI:
  python -B adapters/radarscenes_secondary.py odo [--rehash]         MANIFEST.json (odometry rows/sha256 per sequence;
                                                                      --rehash re-hashes every h5 against the primary MANIFEST)
  python -B adapters/radarscenes_secondary.py annot <split> [--workers W] [--files a,b] [--out DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "adapters"))
sys.path.insert(0, str(ROOT / "bench"))
from slr.codec import Table  # noqa: E402

SRC = ROOT / "data_derived" / "radarscenes"
DER = ROOT / "data_derived" / "radarscenes_secondary"
ODO_FIELDS = ["timestamp", "x_seq", "y_seq", "yaw_seq", "vx", "yaw_rate"]
ODO_DTYPES = ["<i8", "<f4", "<f4", "<f4", "<f4", "<f4"]
ANNOT = ["uuid", "track_id", "label_id"]
ANNOT_DTYPES = ["S32", "S32", "u1"]
ROUTE = "rsa1-fieldsplit-zstd9"
MAGIC = b"RSA1"
_cache = {}


def _rs():
    import radarscenes  # read-only import of the primary adapter (split rule + primary loader)
    return radarscenes


def sequences(split):
    return _rs().sequences(split)


def _h5(seq):
    return SRC / seq / "radar_data.h5"


# ---------------------------------------------------------------- odometry view
def load_odometry(seq) -> Table:
    import h5py
    with h5py.File(_h5(seq), "r") as f:
        R = f["odometry"][()]
    assert list(R.dtype.names) == ODO_FIELDS, R.dtype
    cols = []
    for k, dt in zip(ODO_FIELDS, ODO_DTYPES):
        c = np.ascontiguousarray(R[k])
        assert c.dtype.newbyteorder("<") == np.dtype(dt), (k, c.dtype)
        cols.append(np.ascontiguousarray(c.astype(np.dtype(dt))))
    return Table(cols, list(ODO_FIELDS), None)


# ---------------------------------------------------------------- annotation side-car
def load_annotations(seq) -> dict:
    import h5py
    with h5py.File(_h5(seq), "r") as f:
        d = f["radar_data"]
        assert [d.dtype[k].str.lstrip("|<>") for k in ANNOT] == ["S32", "S32", "u1"], d.dtype
        R = d.fields(ANNOT)[()]
    return {k: np.ascontiguousarray(R[k]) for k in ANNOT}


def _uvarint(x: int) -> bytes:
    out = bytearray()
    while True:
        b = x & 0x7F
        x >>= 7
        if x:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _read_uvarint(buf, pos):
    x = s = 0
    while True:
        b = buf[pos]
        pos += 1
        x |= (b & 0x7F) << s
        if not b & 0x80:
            return x, pos
        s += 7


def annot_encode(A: dict):
    import zstandard as zstd
    z = zstd.ZstdCompressor(level=9)
    n = int(A[ANNOT[0]].size)
    head = MAGIC + _uvarint(n)
    out, parts = [head], {"_header_bytes": len(head)}
    for k in ANNOT:
        assert A[k].size == n
        blob = z.compress(np.ascontiguousarray(A[k]).tobytes())
        lb = _uvarint(len(blob))
        out += [lb, blob]
        parts[f"_{k}_bytes"] = len(blob) + len(lb)
    return b"".join(out), parts


def annot_decode(buf: bytes) -> dict:
    import zstandard as zstd
    assert buf[:4] == MAGIC
    n, pos = _read_uvarint(buf, 4)
    out = {}
    for k, dt in zip(ANNOT, ANNOT_DTYPES):
        L, pos = _read_uvarint(buf, pos)
        raw = zstd.ZstdDecompressor().decompress(buf[pos:pos + L])
        pos += L
        out[k] = np.frombuffer(raw, dtype=np.dtype(dt))
        assert out[k].size == n
    assert pos == len(buf)
    return out


def annot_equal(a: dict, b: dict) -> bool:
    return all(a[k].dtype == b[k].dtype and a[k].size == b[k].size
               and np.ascontiguousarray(a[k]).tobytes() == np.ascontiguousarray(b[k]).tobytes() for k in ANNOT)


def _annot_enc_job(ds, split, fid, blobdir: Path):          # bench/fresh_verify.two_pool encode_fn (Pool #1)
    A = load_annotations(fid)
    buf, parts = annot_encode(A)
    (blobdir / "annot.rsa1").write_bytes(buf)
    raw = sum(int(A[k].nbytes) for k in ANNOT)
    return dict(sizes={"annot": len(buf)}, extra=dict(n=int(A[ANNOT[0]].size), _raw_bytes=raw,
                                                       _sha256=hashlib.sha256(buf).hexdigest(), **parts))


def _annot_dec_job(ds, split, fid, blobdir: Path):          # decode_fn (fresh Pool #2)
    back = annot_decode((blobdir / "annot.rsa1").read_bytes())
    return {"annot": annot_equal(back, load_annotations(fid))}


def _annot_path(split) -> Path:
    return DER / f"annotation_{split}.jsonl"


def _annot_table(split):
    """Rows of data_derived/radarscenes_secondary/annotation_<split>.jsonl by file (re-read when the file changes)."""
    p = _annot_path(split)
    stamp = (p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None
    key = ("annot", split)
    if key not in _cache or _cache[key][0] != stamp:
        rows = {}
        if p.exists():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    rows[r["file"]] = r
        _cache[key] = (stamp, rows)
    return _cache[key][1]


def annotation_status(split, fid) -> str:
    """'ok' | 'missing' (no stored row: `annot <split>` not run for it) | 'encode_error' | 'decode_error' | 'not_exact'.

    Only the stored fresh-process run counts (PROTOCOL 4.2); nothing is recomputed here."""
    r = _annot_table(split).get(fid)
    if r is None:
        return "missing"
    if "error" in r or "annotation_bytes" not in r:
        return "encode_error"
    if "decode_error" in r:
        return "decode_error"
    return "ok" if r.get("annotation_exact") is True else "not_exact"


def annotation_bytes(split, fid, allow_inprocess=False):
    """Bytes of the fixed annotation route for one sequence (charged identically to every method), read from the
    stored `annot` run. None if the sequence has no stored row or its encode failed, so a table prints the gap.
    allow_inprocess=True (SMOKE ONLY) encodes in this process when no row is stored; never use it for tables."""
    r = _annot_table(split).get(fid)
    if r is not None and "error" not in r and "annotation_bytes" in r:
        return int(r["annotation_bytes"])
    if r is None and allow_inprocess:
        buf, _ = annot_encode(load_annotations(fid))
        return len(buf)
    return None


def annotation_exact(split, fid, allow_inprocess=False) -> bool:
    """Fresh-process exactness flag of the stored `annot` run. False if the row is missing, the encode or decode
    failed, or the decode differed. allow_inprocess=True (SMOKE ONLY, not a PROTOCOL 4.2 check) runs an in-process
    round trip when no row is stored."""
    if annotation_status(split, fid) == "ok":
        return True
    if allow_inprocess and annotation_status(split, fid) == "missing":
        A = load_annotations(fid)
        return annot_equal(annot_decode(annot_encode(A)[0]), A)
    return False


def full_row_bytes(primary_bytes, split, fid):
    """Primary bytes of a method + the stored annotation bytes; None if either part is missing."""
    a = annotation_bytes(split, fid)
    if primary_bytes is None or a is None:
        return None
    return int(primary_bytes) + a


# ---------------------------------------------------------------- registry views
class _View:
    def __init__(self, dataset):
        if dataset not in ("radarscenes_odo", "radarscenes_full"):
            raise ValueError(dataset)
        self.dataset = dataset

    def files(self, split):
        return sequences(split)

    def load(self, split, fid):
        if fid not in sequences(split):
            raise ValueError(f"{fid} not in split {split}")
        if self.dataset == "radarscenes_odo":
            return load_odometry(fid)
        return _rs().load(fid)

    # radarscenes_full only (stored fresh-process run; see the module functions)
    def annotation_bytes(self, split, fid, allow_inprocess=False):
        return annotation_bytes(split, fid, allow_inprocess)

    def annotation_exact(self, split, fid, allow_inprocess=False):
        return annotation_exact(split, fid, allow_inprocess)

    def annotation_status(self, split, fid):
        return annotation_status(split, fid)


def view(dataset):
    return _View(dataset)


# ---------------------------------------------------------------- derive / CLI
def derive_odo(rehash=False):
    DER.mkdir(parents=True, exist_ok=True)
    prim = {f["sequence"]: f for f in json.loads((SRC / "MANIFEST.json").read_text(encoding="utf-8"))["files"]}
    rows, ok = [], True
    for split in ("fit", "heldout"):
        for seq in sequences(split):
            p = _h5(seq)
            size_ok = p.stat().st_size == prim[seq]["bytes"]
            r = dict(sequence=seq, split=split, h5=str(p.relative_to(ROOT)).replace("\\", "/"),
                     h5_sha256_primary_manifest=prim[seq]["sha256"], h5_size_ok=bool(size_ok))
            if rehash:
                h = hashlib.sha256()
                with p.open("rb") as f:
                    for b in iter(lambda: f.read(1 << 24), b""):
                        h.update(b)
                r["h5_sha256_rehash_ok"] = h.hexdigest() == prim[seq]["sha256"]
            t = load_odometry(seq)
            hh = hashlib.sha256()
            for c in t.cols:
                hh.update(c.tobytes())
            r.update(odometry_rows=t.n, odometry_sha256=hh.hexdigest(),
                     odometry_ts_strictly_increasing=bool((np.diff(t.cols[0]) > 0).all()))
            ok &= size_ok and r.get("h5_sha256_rehash_ok", True)
            rows.append(r)
            print(seq, t.n, flush=True)
    man = dict(source=str(SRC.relative_to(ROOT)).replace("\\", "/"), source_manifest="data_derived/radarscenes/MANIFEST.json",
               odometry=dict(fields=ODO_FIELDS, dtypes=ODO_DTYPES, order="as stored",
                             raw_bytes_per_row=int(sum(np.dtype(d).itemsize for d in ODO_DTYPES))),
               annotation_route=dict(name=ROUTE, fields=ANNOT, dtypes=ANNOT_DTYPES,
                                     spec="b'RSA1' + uvarint(n) + per field (uuid, track_id, label_id): uvarint(len) + "
                                          "zstd-9(raw HDF5 words)", results="annotation_<split>.jsonl"),
               equality_check=("h5 copies: size vs primary MANIFEST" + (" + full sha256 re-hash" if rehash else "")
                               + "; odometry: sha256 of the loaded words recorded per sequence"),
               rehash=bool(rehash), ok=bool(ok), sequences=rows,
               derived_on=datetime.now(timezone.utc).strftime("%Y-%m-%d"))
    (DER / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print("sequences", len(rows), "odometry rows", sum(r["odometry_rows"] for r in rows), "ok", ok)
    if not ok:
        raise SystemExit("radarscenes_secondary derive checks FAILED")


def finalize_annot_rows(res: dict, seqs) -> list:
    """two_pool rows -> jsonl rows. Every requested sequence gets a row with an explicit boolean annotation_exact:
    encode errors ({file, error}) and decode errors (decode_error) are False, so the jsonl alone gives the count."""
    from radarscenes import seq_id
    res = dict(res)
    for s in seqs:                     # two_pool already returns every job; guard anyway
        res.setdefault(s, dict(file=s, error="no row returned by two_pool"))
    rows = [res[s] for s in sorted(res, key=seq_id)]
    for r in rows:
        r["route"] = ROUTE
        if "annot" in r:  # two_pool key -> explicit names (not a method key)
            r["annotation_bytes"] = r.pop("annot")
            r["annotation_exact"] = r.pop("annot_exact", False) is True and "decode_error" not in r
        else:             # encode failed in Pool #1: no bytes, explicitly not exact
            r["annotation_exact"] = False
    return rows


def run_annot(split, workers=4, files=None, out=None):
    from fresh_verify import two_pool
    seqs = sequences(split)
    if files:
        unknown = set(files) - set(seqs)
        if unknown:
            raise SystemExit(f"not in split {split}: {sorted(unknown)}")
        if not out:   # a partial jsonl must never replace the stored per-split run the accessors read
            raise SystemExit("--files is a smoke option: give --out")
        seqs = [s for s in seqs if s in set(files)]
    out = Path(out) if out else DER
    out.mkdir(parents=True, exist_ok=True)
    jobs = [("radarscenes_full", split, s) for s in seqs]
    res = two_pool(jobs, _annot_enc_job, _annot_dec_job, workers=workers, blob_root=str(out / "_blobs"))
    rows = finalize_annot_rows(res, seqs)
    dst = out / f"annotation_{split}.jsonl"
    with dst.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    ok = [r for r in rows if r["annotation_exact"] is True]
    bad = [r["file"] for r in rows if r["annotation_exact"] is not True]
    N = sum(r.get("n", 0) for r in ok)
    B = sum(r["annotation_bytes"] for r in ok)
    print(f"{split}: files {len(rows)} exact {len(ok)}/{len(rows)} n(exact)={N} annotation_bytes(exact)={B} "
          f"B/row={B / max(N, 1):.4f} -> {dst}")
    if bad:
        print("NOT EXACT / FAILED:", ", ".join(bad))
    shutil.rmtree(out / "_blobs", ignore_errors=True)
    if bad:
        raise SystemExit("annotation route: not every sequence is exact (see the jsonl)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["odo", "annot"])
    ap.add_argument("split", nargs="?", default="heldout")
    ap.add_argument("--rehash", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--files", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.cmd == "odo":
        derive_odo(a.rehash)
    else:
        run_annot(a.split, a.workers, [s for s in a.files.split(",") if s], a.out or None)


if __name__ == "__main__":
    main()
