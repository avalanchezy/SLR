"""MAN TruckScenes mini adapter (D3, HELD-OUT; third radar vendor: Continental ARS548 4D, 6 sensors).

Source: the RADAR_* members of man-truckscenes_sensordata_v1.2-mini.zip, range-extracted and CRC-checked by
bench/fetch_truckscenes.py into data/public/truckscenes/members/ (MANIFEST.json there: URLs, sizes, sha256),
plus the v1.2-mini metadata zip (scene / sample / sample_data / calibrated_sensor / sensor tables).

Record definition (PROTOCOL 2, D3): the binary PCD fields exactly as stored, in stored order and stored dtype
(v1.2-mini: x, y, z, vrel_x, vrel_y, vrel_z, rcs, all little-endian f4 = 28 B/point). One sweep (one PCD
file) = one segment, so frames = points per sweep (zero-point sweeps are kept as empty segments).
No point is dropped, reordered or converted.

File unit: one file per (scene, radar channel) = all sweeps of one sensor in one scene, in timestamp order
(ties broken by member name). 10 scenes x 6 radars = 60 files of ~5 MB raw each (~0.19 M points),
comparable to one nuScenes scene (~5.5 MB) and smaller than a RadarScenes sequence. File id:
"<scene name>__<channel>". Scene membership: sample_data.sample_token -> sample.scene_token.

derive() writes data_derived/truckscenes/<fid>.npz (one array per field; '_frames' u4 points per sweep;
'_timestamps' i8 sweep timestamps and '_fields' field order, both metadata only, not part of the record) and
MANIFEST.json with the source members (name, sha256, timestamp, points), npz sha256 and a recorded-vs-source
equality check: after writing,
the npz is re-read and every sweep's rows are re-packed into the PCD row layout and compared byte-for-byte
with the binary DATA section re-read from the member PCD.

Pinning: derive() and check() refuse a data/public/truckscenes/MANIFEST.json that is not the D3 acquired on
2026-12-03 (PINNED_* below; the same values as PINNED / PINNED_RADAR in bench/fetch_truckscenes.py): the radar
member list hash (recomputed from the listed member sha256 values), member count and bytes, the metadata zip
sha256 (recorded and on disk) and the sensordata S3 version id / ETag / size. So a re-fetch from a changed
bucket object cannot silently become a different D3 even if a new MANIFEST was written.

Run derive with:  python -B -I adapters/truckscenes.py derive
Re-check without writing:  python -B -I adapters/truckscenes.py check [--files fid1,fid2]
  (pins; derived MANIFEST bound to the public MANIFEST; npz sha256 as recorded; recorded-vs-source equality
  re-run from the PCDs for the selected files, default all)
(-I: the downloaded members are untrusted data; they are only parsed, never executed.)
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from slr.codec import Table  # noqa: E402

PUB = ROOT / "data" / "public" / "truckscenes"
MEMBERS = PUB / "members"
META_ZIP = PUB / "man-truckscenes_metadata_v1.2-mini.zip"
META_DIR = "man-truckscenes/v1.2-mini/"
ARCH_PREFIX = "man-truckscenes/"
DER = ROOT / "data_derived" / "truckscenes"
SPLITS = ("all",)

# D3 identity pins (first acquisition 2026-12-03T01:28:52Z); must equal bench/fetch_truckscenes.py PINNED*.
PINNED_RADAR = dict(count=23439, bytes=315030978,
                    sha256_of_list="996a77ed3447730a55f91b93e33d882c2d21fe72cfa36aff99d9591bbf41fd77")
PINNED_META_SHA256 = "c10a60433b57ccef8aa97250e0be4727c5b27370bcc478c96a4068a9f7ec156c"
PINNED_SENS = {"size": 9625794846, "etag": '"31cc75c897b7e253245c7b25c2fffdaf-1148"',
               "x-amz-version-id": "EMWWdwGSgxBOrZQqgovL4UKyCh.FI8bn", "x-amz-checksum-crc64nvme": "A9vzK5IXJS0="}
SENS_NAME = "man-truckscenes_sensordata_v1.2-mini.zip"
META_NAME = "man-truckscenes_metadata_v1.2-mini.zip"

# PCD TYPE/SIZE -> numpy dtype (binary PCD is little-endian on the x86 recording platform; stated, not inferred)
_PCD_DT = {("F", 4): "<f4", ("F", 8): "<f8", ("U", 1): "u1", ("U", 2): "<u2", ("U", 4): "<u4", ("U", 8): "<u8",
           ("I", 1): "i1", ("I", 2): "<i2", ("I", 4): "<i4", ("I", 8): "<i8"}
_HDR_KEYS = ("VERSION", "FIELDS", "SIZE", "TYPE", "COUNT", "WIDTH", "HEIGHT", "VIEWPOINT", "POINTS", "DATA")


# ---------------------------------------------------------------- PCD parsing (binary only)
def parse_pcd(buf: bytes):
    """Return (fields, dtype, points, body_bytes) of a binary PCD; raise on anything unexpected."""
    pos, hdr = 0, {}
    while True:
        nl = buf.index(b"\n", pos)
        line = buf[pos:nl].decode("ascii").strip()
        pos = nl + 1
        if not line or line.startswith("#"):
            continue
        key, _, val = line.partition(" ")
        if key not in _HDR_KEYS or key in hdr:
            raise ValueError(f"unexpected PCD header line {line!r}")
        hdr[key] = val.split()
        if key == "DATA":
            break
    if hdr["DATA"] != ["binary"]:
        raise ValueError(f"PCD DATA {hdr['DATA']} is not 'binary'")
    fields = hdr["FIELDS"]
    if not (len(fields) == len(hdr["SIZE"]) == len(hdr["TYPE"]) == len(hdr.get("COUNT", ["1"] * len(fields)))):
        raise ValueError("PCD FIELDS/SIZE/TYPE/COUNT lengths differ")
    if any(c != "1" for c in hdr.get("COUNT", [])):
        raise ValueError("PCD COUNT != 1 is not supported")
    if len(set(fields)) != len(fields):
        raise ValueError("duplicate PCD field names")
    dts = [_PCD_DT[(t, int(s))] for t, s in zip(hdr["TYPE"], hdr["SIZE"])]
    dtype = np.dtype([(f, d) for f, d in zip(fields, dts)])  # packed, no padding
    pts = int(hdr["POINTS"][0])
    if int(hdr["WIDTH"][0]) * int(hdr["HEIGHT"][0]) != pts:
        raise ValueError("PCD WIDTH*HEIGHT != POINTS")
    body = buf[pos:]
    if len(body) != pts * dtype.itemsize:
        raise ValueError(f"PCD body {len(body)} B != POINTS*rowsize {pts * dtype.itemsize} B")
    return fields, dtype, pts, body


def _member_path(member: str) -> Path:
    parts = member.split("/")
    if any(p in ("", ".", "..") or ":" in p for p in parts):
        raise ValueError(member)
    return MEMBERS.joinpath(*parts)


# ---------------------------------------------------------------- grouping from metadata
def _meta_tables():
    with zipfile.ZipFile(META_ZIP) as z:
        def L(n):
            return json.loads(z.read(META_DIR + n + ".json"))
        return L("scene"), L("sample"), L("sample_data"), L("calibrated_sensor"), L("sensor")


def plan():
    """{fid: dict(scene, scene_token, channel, sweeps=[(timestamp, member, sample_data_token), ...])}."""
    scenes, samples, sds, cals, sensors = _meta_tables()
    scene_by_tok = {s["token"]: s for s in scenes}
    sample_scene = {s["token"]: s["scene_token"] for s in samples}
    chan = {s["token"]: s["channel"] for s in sensors}
    cal_chan = {c["token"]: chan[c["sensor_token"]] for c in cals}
    out = {}
    for d in sds:
        ch = cal_chan[d["calibrated_sensor_token"]]
        if not ch.startswith("RADAR_"):
            continue
        if not d["filename"].startswith(("samples/" + ch + "/", "sweeps/" + ch + "/")):
            raise ValueError(f"radar sample_data filename {d['filename']} does not match channel {ch}")
        sc = scene_by_tok[sample_scene[d["sample_token"]]]
        fid = f"{sc['name']}__{ch}"
        e = out.setdefault(fid, dict(scene=sc["name"], scene_token=sc["token"], channel=ch, sweeps=[]))
        e["sweeps"].append((int(d["timestamp"]), ARCH_PREFIX + d["filename"], d["token"]))
    sd_by_tok = {d["token"]: d for d in sds}
    for e in out.values():
        e["sweeps"].sort(key=lambda t: (t[0], t[1]))
        toks = [t for _, _, t in e["sweeps"]]
        # informational: does the devkit prev/next chain visit the sweeps in the same (timestamp) order?
        e["chain_matches_timestamp_order"] = bool(
            sd_by_tok[toks[0]]["prev"] == "" and sd_by_tok[toks[-1]]["next"] == ""
            and all(sd_by_tok[a]["next"] == b for a, b in zip(toks, toks[1:])))
    return dict(sorted(out.items()))


# ---------------------------------------------------------------- pins
def check_public_manifest(pub_man_bytes: bytes):
    """Parse data/public/truckscenes/MANIFEST.json and assert it is the pinned D3; return {member: sha256}."""
    pub = json.loads(pub_man_bytes)
    rm = pub["radar_members"]
    files = sorted(rm["files"], key=lambda f: f["member"])
    lst = hashlib.sha256("".join(f"{f['member']}\t{f['sha256']}\n" for f in files).encode()).hexdigest()
    errs = []
    if lst != rm["sha256_of_list"]:
        errs.append(f"radar member list hash {lst} != recorded {rm['sha256_of_list']}")
    got = dict(count=len(files), bytes=sum(int(f["bytes"]) for f in files), sha256_of_list=lst)
    if got != PINNED_RADAR:
        errs.append(f"radar members {got} != pinned {PINNED_RADAR}")
    if len({f["member"] for f in files}) != len(files):
        errs.append("duplicate member names in MANIFEST")
    if pub["archives"][META_NAME]["sha256"] != PINNED_META_SHA256:
        errs.append("recorded metadata zip sha256 != pin")
    sens = pub["archives"][SENS_NAME]
    sgot = dict(sens["head"], size=sens["size"])
    bad = {k: (sgot.get(k), v) for k, v in PINNED_SENS.items() if sgot.get(k) != v}
    if bad:
        errs.append(f"sensordata object (got, pinned) {bad}")
    meta_sha = hashlib.sha256(META_ZIP.read_bytes()).hexdigest()
    if meta_sha != PINNED_META_SHA256:
        errs.append(f"{META_ZIP.name} on disk sha256 {meta_sha} != pin")
    if errs:
        raise SystemExit("data/public/truckscenes is not the pinned D3: " + "; ".join(errs))
    return {f["member"]: f["sha256"] for f in files}


# ---------------------------------------------------------------- derive
def _equal_to_source(tab, names, dtype, members):
    """Recorded-vs-source: dtypes, sum(frames) == n, and each sweep's rows re-packed into the PCD row dtype equal
    the binary DATA section re-read from the member PCD, byte for byte."""
    ok = tab.names == names and [c.dtype.str for c in tab.cols] == [dtype[nm].str for nm in names]
    ok = ok and int(tab.frames.sum()) == tab.n and tab.frames.size == len(members)
    if not ok:
        return False
    start = 0
    for k, m in enumerate(members):
        _, dt2, pts, body = parse_pcd(_member_path(m["member"]).read_bytes())
        ok = ok and pts == int(tab.frames[k]) == m["points"]
        row = np.empty(pts, dtype=dt2)
        for nm, c in zip(tab.names, tab.cols):
            row[nm] = c[start:start + pts]
        ok = ok and row.tobytes() == body
        start += pts
    return bool(ok and start == tab.n)


def _derive_one(fid, e, pub_sha):
    names, dtype = None, None
    parts, frames, stamps, members = [], [], [], []
    for ts, member, sdtok in e["sweeps"]:
        raw = _member_path(member).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if pub_sha.get(member) != sha:
            raise ValueError(f"{member}: sha256 differs from data/public/truckscenes/MANIFEST.json")
        f, dt, pts, body = parse_pcd(raw)
        if names is None:
            names, dtype = f, dt
        elif f != names or dt != dtype:
            raise ValueError(f"{fid}: PCD schema changes at {member}")
        parts.append(np.frombuffer(body, dtype=dtype))
        frames.append(pts)
        stamps.append(ts)
        members.append(dict(member=member, sha256=sha, timestamp=ts, points=pts, sample_data_token=sdtok))
    rec = np.concatenate(parts) if parts else np.zeros(0, dtype)
    arrays = {nm: np.ascontiguousarray(rec[nm]) for nm in names}
    arrays["_fields"] = np.asarray(names, dtype="<U64")
    arrays["_frames"] = np.asarray(frames, dtype="<u4")
    arrays["_timestamps"] = np.asarray(stamps, dtype="<i8")
    dst = DER / f"{fid}.npz"
    tmp = DER / f"{fid}.tmp.npz"
    np.savez(tmp, **arrays)
    tmp.replace(dst)
    npz_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
    # recorded-vs-source equality: re-read npz and PCDs, re-pack rows, compare the DATA bytes exactly
    tab = load("all", fid, _path=dst)
    ok = tab.n == int(rec.size) and _equal_to_source(tab, names, dtype, members)
    return dict(file=fid, scene=e["scene"], scene_token=e["scene_token"], channel=e["channel"], n=int(tab.n),
                F=len(names), sweeps=len(members), empty_sweeps=int(sum(1 for m in members if m["points"] == 0)),
                fields=names, dtypes=[dtype[nm].str for nm in names], raw_bytes=int(tab.bytes_raw()),
                max_points_per_sweep=int(max(frames) if frames else 0),
                t_first=stamps[0] if stamps else None, t_last=stamps[-1] if stamps else None,
                chain_matches_timestamp_order=e["chain_matches_timestamp_order"],
                npz=f"data_derived/truckscenes/{fid}.npz", npz_sha256=npz_sha,
                recorded_vs_source_equal=bool(ok), members=members)


def derive():
    DER.mkdir(parents=True, exist_ok=True)
    pub_man_path = PUB / "MANIFEST.json"
    pub_man_bytes = pub_man_path.read_bytes()
    pub_sha = check_public_manifest(pub_man_bytes)  # aborts unless this is the pinned D3
    P = plan()
    referenced = [m for e in P.values() for _, m, _ in e["sweeps"]]
    if len(referenced) != len(set(referenced)):
        raise ValueError("a radar member is referenced by more than one sample_data record")
    unref = sorted(set(pub_sha) - set(referenced))
    missing = sorted(set(referenced) - set(pub_sha))
    if missing:
        raise ValueError(f"{len(missing)} sample_data radar files are not in the fetched members, e.g. {missing[:3]}")
    rows = []
    for fid, e in P.items():
        r = _derive_one(fid, e, pub_sha)
        rows.append(r)
        print(f"{fid} n={r['n']} F={r['F']} sweeps={r['sweeps']} raw={r['raw_bytes']} "
              f"equal={r['recorded_vs_source_equal']}", flush=True)
    man = dict(
        dataset="D3 MAN TruckScenes mini v1.2, RADAR_* (HELD-OUT)",
        source_manifest="data/public/truckscenes/MANIFEST.json",
        source_manifest_sha256=hashlib.sha256(pub_man_bytes).hexdigest(),
        metadata_zip=str(META_ZIP.relative_to(ROOT)).replace("\\", "/"),
        metadata_zip_sha256=hashlib.sha256(META_ZIP.read_bytes()).hexdigest(),
        record_definition="binary PCD fields as stored (order, dtype); one sweep = one segment (frames = points/sweep)",
        file_unit="one file per (scene, radar channel); sweeps in (timestamp, member name) order",
        scene_membership="sample_data.sample_token -> sample.scene_token",
        equality_check=("npz re-read; each sweep's rows re-packed into the PCD row dtype and compared byte-for-byte "
                        "with the DATA section re-read from the member PCD; plus sum(frames) == n and dtypes"),
        files_total=len(rows), points_total=int(sum(r["n"] for r in rows)),
        sweeps_total=int(sum(r["sweeps"] for r in rows)),
        all_equal=bool(all(r["recorded_vs_source_equal"] for r in rows)),
        unreferenced_members=unref,
        files=rows,
    )
    (DER / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(f"files={len(rows)} points={man['points_total']} sweeps={man['sweeps_total']} "
          f"all_equal={man['all_equal']} unreferenced_members={len(unref)}", flush=True)
    if not man["all_equal"]:
        raise SystemExit("recorded-vs-source equality FAILED")


def check(only=None):
    """Re-validate the existing derived data without writing anything; SystemExit(1) on any failure."""
    pub_man_bytes = (PUB / "MANIFEST.json").read_bytes()
    pub_sha = check_public_manifest(pub_man_bytes)
    print(f"public MANIFEST equals the D3 pins: {PINNED_RADAR['count']} members, list sha256 "
          f"{PINNED_RADAR['sha256_of_list']}; sensordata version {PINNED_SENS['x-amz-version-id']}", flush=True)
    der = json.loads((DER / "MANIFEST.json").read_text(encoding="utf-8"))
    errs = []
    if der["source_manifest_sha256"] != hashlib.sha256(pub_man_bytes).hexdigest():
        errs.append("derived MANIFEST is bound to a different public MANIFEST (re-derive)")
    if der["metadata_zip_sha256"] != PINNED_META_SHA256:
        errs.append("derived MANIFEST metadata_zip_sha256 != pin")
    if not der.get("all_equal"):
        errs.append("derived MANIFEST all_equal is not true")
    P = plan()
    rows = {r["file"]: r for r in der["files"]}
    if list(P) != list(rows):
        errs.append(f"derived file set differs from plan(): {sorted(set(P) ^ set(rows))[:5]}")
    for fid, e in P.items():
        r = rows.get(fid)
        if r is not None and [(m["timestamp"], m["member"], m["sample_data_token"]) for m in r["members"]] != \
                [tuple(s) for s in e["sweeps"]]:
            errs.append(f"{fid}: recorded sweep list differs from the metadata plan")
    print(f"derived MANIFEST: {len(rows)} files bound to the public MANIFEST and to plan(): {not errs}", flush=True)
    sel = [f for f in rows if only is None or f in only]
    if only is not None and set(only) - set(rows):
        errs.append(f"unknown file ids {sorted(set(only) - set(rows))}")
    for fid in sel:
        r = rows[fid]
        e = []
        if hashlib.sha256((DER / f"{fid}.npz").read_bytes()).hexdigest() != r["npz_sha256"]:
            e.append("npz sha256 != MANIFEST")
        for m in r["members"]:
            disk = hashlib.sha256(_member_path(m["member"]).read_bytes()).hexdigest()
            if not (m["sha256"] == pub_sha.get(m["member"]) == disk):
                e.append(f"member {m['member']} sha256 differs")
                break
        dtype = np.dtype([(f, d) for f, d in zip(r["fields"], r["dtypes"])])
        tab = load("all", fid)
        eq = tab.n == r["n"] and tab.F == r["F"] and _equal_to_source(tab, r["fields"], dtype, r["members"])
        if not eq:
            e.append("recorded-vs-source equality FAILED")
        print(f"{fid} n={tab.n} F={tab.F} sweeps={tab.frames.size} npz_sha_ok={'npz sha256 != MANIFEST' not in e} "
              f"recorded_vs_source_equal={eq}", flush=True)
        errs += [f"{fid}: {x}" for x in e]
    print(f"checked {len(sel)} files: {'OK' if not errs else 'FAILED'}", flush=True)
    if errs:
        raise SystemExit("truckscenes check FAILED: " + "; ".join(errs[:10]))


# ---------------------------------------------------------------- adapter interface
_FILES = {}


def files(split="all"):
    if split not in SPLITS:
        raise ValueError(f"truckscenes split must be 'all', got {split!r}")
    if "all" not in _FILES:
        man = json.loads((DER / "MANIFEST.json").read_text(encoding="utf-8"))
        _FILES["all"] = [(r["file"], r["fields"]) for r in man["files"]]
    return [f for f, _ in _FILES["all"]]


def load(split, fid, _path=None):
    if split not in SPLITS:
        raise ValueError(f"truckscenes split must be 'all', got {split!r}")
    path = _path or DER / f"{fid}.npz"
    with np.load(path, allow_pickle=False) as z:
        names = [str(k) for k in z["_fields"]]
        cols = [np.ascontiguousarray(z[k]) for k in names]
        frames = z["_frames"].copy()
    return Table(cols, names, frames)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "derive":
        derive()
    elif len(sys.argv) > 1 and sys.argv[1] == "check":
        sel = None
        if len(sys.argv) > 3 and sys.argv[2] == "--files":
            sel = [s for s in sys.argv[3].split(",") if s]
        check(sel)
    else:
        print(__doc__)
