"""D3 MAN TruckScenes mini (PROTOCOL 2, HELD-OUT): fetch only the RADAR_* members of the public mini archive.

Source: AWS Open Data registry entry "man-truckscenes" (https://registry.opendata.aws/man-truckscenes/),
anonymous S3 bucket man-truckscenes (eu-central-1), prefix release/mini/ (licence CC BY-NC-SA 4.0).
  - man-truckscenes_metadata_v1.2-mini.zip    (13.7 MB)  downloaded whole, sha256 recorded
  - man-truckscenes_sensordata_v1.2-mini.zip  (9.63 GB)  NOT downloaded whole: its tail (EOCD + central
    directory) is fetched with HTTP Range, then every member whose path contains '/RADAR_' is fetched with
    coalesced ranged GETs, inflated with zlib, and checked against the central-directory CRC-32 and size.
The archive-level sha256 of the 9.63 GB zip therefore cannot be computed; MANIFEST.json records its S3
ETag, FULL_OBJECT CRC64NVME, version id and size from a HEAD, plus the sha256 of the fetched central
directory and the sha256/CRC-32 of every extracted member.

Pinning (reproducibility): D3 is the exact pair of S3 object versions acquired on 2026-12-03 (PINNED below, copied
from that first acquisition). Every request (HEAD, whole GET, ranged GET) names the pinned version with
'?versionId=<id>' AND sends 'If-Match: <pinned ETag>', so S3 answers 412/404 instead of serving different bytes if
the object was replaced. Every HEAD is compared with the pins (size, ETag, version id, CRC64NVME); the metadata zip
sha256, the central-directory tail sha256, the member counts and the sha256 of the radar member list are asserted
equal to the pins before anything is written. A re-run therefore either rebuilds the identical D3 or aborts; it can
never silently produce a different D3. Acquiring a different object is a protocol change: edit PINNED and log it.

Everything downloaded is untrusted data: stdlib only, no code from the archives is executed, member paths
are sanitised, and nothing outside data/public/truckscenes/ is written. Run with python -B -I.

  python -B -I bench/fetch_truckscenes.py index              # metadata zip + sensordata central directory
  python -B -I bench/fetch_truckscenes.py fetch --threads 6  # RADAR_* members (resumable)
  python -B -I bench/fetch_truckscenes.py manifest           # data/public/truckscenes/MANIFEST.json
  python -B -I bench/fetch_truckscenes.py all --threads 6
  python -B -I bench/fetch_truckscenes.py pincheck           # 2 HEADs + local checks against PINNED (no download)
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import io
import json
import os
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "public" / "truckscenes"
MEMBERS = DEST / "members"          # extracted RADAR_* PCDs, archive paths preserved (sanitised)
BASE = "https://man-truckscenes.s3.eu-central-1.amazonaws.com/release/mini/"
META_NAME = "man-truckscenes_metadata_v1.2-mini.zip"
SENS_NAME = "man-truckscenes_sensordata_v1.2-mini.zip"
UA = "slr-bench-fetch/1.0"
GAP = 1 << 18          # merge member spans separated by <= 256 KiB
CHUNK_MAX = 48 << 20   # at most 48 MiB per ranged GET

# The exact S3 object versions that define D3 (first acquisition 2026-12-03T01:28:52Z; values from its HEADs and
# from data/public/truckscenes/MANIFEST.json written then). adapters/truckscenes.py repeats the derived-data pins.
PINNED = {
    META_NAME: {
        "content-length": "13679356",
        "etag": '"2d14559121bbff0011e580098d84d0d3"',
        "x-amz-version-id": "t9K8fu4E7TYepCdClxfg8vi7TfSS7Nx3",
        "x-amz-checksum-crc64nvme": "ru/QhET9c9U=",
        "sha256": "c10a60433b57ccef8aa97250e0be4727c5b27370bcc478c96a4068a9f7ec156c",
    },
    SENS_NAME: {
        "content-length": "9625794846",
        "etag": '"31cc75c897b7e253245c7b25c2fffdaf-1148"',
        "x-amz-version-id": "EMWWdwGSgxBOrZQqgovL4UKyCh.FI8bn",
        "x-amz-checksum-crc64nvme": "A9vzK5IXJS0=",
        "tail_start": 9619082477,
        "tail_bytes": 6712369,
        "tail_sha256": "cb5ea605954e4eb2405bed02b66243f4885f02a4dcb7fd18c72d7785e9f5e276",
        "n_members": 43591,
    },
}
PINNED_RADAR = dict(count=23439, bytes=315030978,
                    sha256_of_list="996a77ed3447730a55f91b93e33d882c2d21fe72cfa36aff99d9591bbf41fd77")
_HEAD_PIN_KEYS = ("content-length", "etag", "x-amz-version-id", "x-amz-checksum-crc64nvme")


class PinError(SystemExit):
    """The remote or local object is not the pinned D3 object: abort, never retry, never write."""


# ---------------------------------------------------------------- HTTP (always the pinned version)
def obj_url(name):
    return BASE + name + "?versionId=" + urllib.parse.quote(PINNED[name]["x-amz-version-id"], safe="")


def _req(name, method="GET", rng=None, extra=None):
    h = {"User-Agent": UA, "If-Match": PINNED[name]["etag"]}
    if rng is not None:
        h["Range"] = f"bytes={rng[0]}-{rng[1] - 1}"
    if extra:
        h.update(extra)
    return urllib.request.Request(obj_url(name), method=method, headers=h)


def _fatal_http(name, e):
    """4xx other than 408/429 means the pinned version / ETag is not served (412 = replaced, 404/400 = gone)."""
    if isinstance(e, urllib.error.HTTPError) and 400 <= e.code < 500 and e.code not in (408, 429):
        raise PinError(f"{name}: HTTP {e.code} {e.reason} for the pinned version "
                       f"{PINNED[name]['x-amz-version-id']} / If-Match {PINNED[name]['etag']}; the D3 object is not "
                       "available as acquired. Do not substitute another object without a PROTOCOL_CHANGES entry.")


def check_head(name, hd):
    bad = {k: (hd.get(k), PINNED[name][k]) for k in _HEAD_PIN_KEYS if hd.get(k) != PINNED[name][k]}
    if bad:
        raise PinError(f"{name}: HEAD differs from the pinned D3 object (got, pinned): {bad}")


def head(name):
    try:
        with urllib.request.urlopen(_req(name, "HEAD", extra={"x-amz-checksum-mode": "ENABLED"}), timeout=120) as r:
            hd = {k.lower(): v for k, v in r.headers.items()}
    except urllib.error.HTTPError as e:
        _fatal_http(name, e)
        raise
    keep = ("content-length", "etag", "last-modified", "x-amz-checksum-crc64nvme", "x-amz-checksum-type",
            "x-amz-version-id", "content-type")
    out = {k: hd.get(k) for k in keep}
    check_head(name, out)
    return out


def get_range(name, lo, hi, tries=6):
    """Bytes [lo, hi) of the pinned object; retries transient errors, and insists on a 206 of exactly that length
    carrying the pinned ETag and version id."""
    err = None
    for t in range(tries):
        try:
            with urllib.request.urlopen(_req(name, rng=(lo, hi)), timeout=300) as r:
                if r.status != 206:
                    raise IOError(f"HTTP {r.status} for a ranged GET")
                hd = {k.lower(): v for k, v in r.headers.items()}
                for k in ("etag", "x-amz-version-id"):
                    if hd.get(k) != PINNED[name][k]:
                        raise PinError(f"{name}: ranged GET returned {k}={hd.get(k)!r}, pinned {PINNED[name][k]!r}")
                buf = r.read()
            if len(buf) != hi - lo:
                raise IOError(f"short read {len(buf)} != {hi - lo}")
            return buf
        except PinError:
            raise
        except urllib.error.HTTPError as e:
            _fatal_http(name, e)
            err = e
        except Exception as e:  # noqa: BLE001 - network errors are retried, then re-raised
            err = e
        time.sleep(2 * (t + 1))
    raise IOError(f"range {lo}-{hi} failed after {tries} tries: {err!r}")


def get_whole(name, dst: Path, sha256: str):
    """Download the pinned object to dst; dst is replaced only if the sha256 equals the pinned one."""
    tmp = dst.with_suffix(dst.suffix + ".part")
    h = hashlib.sha256()
    n = 0
    try:
        with urllib.request.urlopen(_req(name), timeout=300) as r, tmp.open("wb") as out:
            hd = {k.lower(): v for k, v in r.headers.items()}
            for k in ("etag", "x-amz-version-id"):
                if hd.get(k) != PINNED[name][k]:
                    raise PinError(f"{name}: GET returned {k}={hd.get(k)!r}, pinned {PINNED[name][k]!r}")
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                h.update(b)
                out.write(b)
                n += len(b)
    except urllib.error.HTTPError as e:
        tmp.unlink(missing_ok=True)
        _fatal_http(name, e)
        raise
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    if h.hexdigest() != sha256 or n != int(PINNED[name]["content-length"]):
        tmp.unlink(missing_ok=True)
        raise PinError(f"{name}: downloaded {n} B sha256 {h.hexdigest()} != pinned {sha256}")
    os.replace(tmp, dst)
    return n, h.hexdigest()


# ---------------------------------------------------------------- zip tail via a sparse file object
class NeedBytes(Exception):
    pass


class TailFile(io.RawIOBase):
    """Read-only file of length `size` of which only [start, size) is present; reads before start raise."""

    def __init__(self, size, start, data):
        self.size, self.start, self.data, self.pos = size, start, data, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if self.pos < self.start:
            raise NeedBytes(self.pos)
        a = self.pos - self.start
        b = self.data[a:a + n]
        self.pos += len(b)
        return b

    def readinto(self, b):
        d = self.read(len(b))
        b[:len(d)] = d
        return len(d)


def central_directory(name, size):
    """Fetch the smallest tail that zipfile can parse; return (tail_start, tail_bytes, ZipFile)."""
    start = max(0, size - (1 << 20))
    data = get_range(name, start, size)
    while True:
        try:
            z = zipfile.ZipFile(TailFile(size, start, data))
            return start, data, z
        except NeedBytes as e:
            new = max(0, min(int(e.args[0]), start - (1 << 20)))
            data = get_range(name, new, start) + data
            start = new


def safe_rel(name: str) -> Path:
    parts = name.replace("\\", "/").split("/")
    if name.startswith("/") or any(p in ("", ".", "..") or ":" in p for p in parts):
        raise ValueError(f"unsafe member path {name!r}")
    return Path(*parts)


def is_radar(name: str) -> bool:
    return "/RADAR_" in "/" + name and name.lower().endswith(".pcd")


# ---------------------------------------------------------------- steps
def step_index():
    DEST.mkdir(parents=True, exist_ok=True)
    info = {"date_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")}
    for nm in (META_NAME, SENS_NAME):
        info[nm] = head(nm)  # pinned version + If-Match; aborts unless size/ETag/version/CRC64NVME equal the pins
        print(nm, info[nm], flush=True)
    # metadata: whole download (small); replaces the local copy only if its sha256 equals the pin
    meta = DEST / META_NAME
    n, sha = get_whole(META_NAME, meta, PINNED[META_NAME]["sha256"])
    assert n == int(info[META_NAME]["content-length"]), "metadata zip size differs from HEAD"
    with zipfile.ZipFile(meta) as z:
        bad = z.testzip()
        assert bad is None, f"metadata CRC failure at {bad}"
        info[META_NAME].update(sha256=sha, bytes=n, members=[(i.filename, i.file_size, i.CRC) for i in z.infolist()])
    # sensordata: tail with the central directory only
    size = int(info[SENS_NAME]["content-length"])
    start, tail, z = central_directory(SENS_NAME, size)
    infos = sorted(z.infolist(), key=lambda i: i.header_offset)
    cd_offset = min(start + len(tail), size)
    # central directory offset = start of the first central header; zipfile keeps it as z.start_dir
    cd_offset = int(getattr(z, "start_dir", cd_offset))
    tail_sha = hashlib.sha256(tail).hexdigest()
    pin = PINNED[SENS_NAME]
    got = dict(tail_start=start, tail_bytes=len(tail), tail_sha256=tail_sha, n_members=len(infos))
    bad = {k: (v, pin[k]) for k, v in got.items() if v != pin[k]}
    if bad:
        raise PinError(f"{SENS_NAME}: central directory differs from the pinned D3 object (got, pinned): {bad}")
    (DEST / "sensordata_tail.bin").write_bytes(tail)
    rows = []
    for k, i in enumerate(infos):
        end = infos[k + 1].header_offset if k + 1 < len(infos) else cd_offset
        rows.append(dict(name=i.filename, off=i.header_offset, span_end=end, csize=i.compress_size,
                         size=i.file_size, crc32=i.CRC, method=i.compress_type))
    info[SENS_NAME].update(tail_start=start, tail_bytes=len(tail), tail_sha256=tail_sha,
                           central_dir_offset=cd_offset, n_members=len(rows))
    radar = [r for r in rows if is_radar(r["name"])]
    if len(radar) != PINNED_RADAR["count"] or sum(r["size"] for r in radar) != PINNED_RADAR["bytes"]:
        raise PinError(f"radar members {len(radar)} / {sum(r['size'] for r in radar)} B != pinned "
                       f"{PINNED_RADAR['count']} / {PINNED_RADAR['bytes']} B")
    by_dir = {}
    for r in rows:
        d = "/".join(r["name"].split("/")[:-1])
        by_dir.setdefault(d, [0, 0])
        by_dir[d][0] += 1
        by_dir[d][1] += r["csize"]
    info[SENS_NAME].update(n_radar=len(radar), radar_csize=sum(r["csize"] for r in radar),
                           radar_size=sum(r["size"] for r in radar), dirs=by_dir)
    (DEST / "sensordata_index.json").write_text(json.dumps(dict(info=info, members=rows), indent=0),
                                                encoding="utf-8")
    print(f"members={len(rows)} radar={len(radar)} radar_csize={sum(r['csize'] for r in radar)}", flush=True)
    for d, (c, b) in sorted(by_dir.items()):
        print(f"  {d}: {c} files, {b} B", flush=True)


def _load_index():
    """Local index, refused unless it describes the pinned objects (offline check, no network)."""
    j = json.loads((DEST / "sensordata_index.json").read_text(encoding="utf-8"))
    info = j["info"]
    for nm in (META_NAME, SENS_NAME):
        check_head(nm, info[nm])
    if info[META_NAME].get("sha256") != PINNED[META_NAME]["sha256"]:
        raise PinError("sensordata_index.json: metadata zip sha256 != pin")
    bad = {k: (info[SENS_NAME].get(k), PINNED[SENS_NAME][k])
           for k in ("tail_start", "tail_bytes", "tail_sha256", "n_members")
           if info[SENS_NAME].get(k) != PINNED[SENS_NAME][k]}
    if bad or len(j["members"]) != PINNED[SENS_NAME]["n_members"]:
        raise PinError(f"sensordata_index.json does not describe the pinned object: {bad}")
    return info, j["members"]


def _member_ok(r):
    p = MEMBERS / safe_rel(r["name"])
    if not p.is_file() or p.stat().st_size != r["size"]:
        return False
    return zlib.crc32(p.read_bytes()) & 0xFFFFFFFF == r["crc32"]


def _extract(buf, base, r):
    """Parse the local header of member r inside buf (which starts at archive offset base)."""
    a = r["off"] - base
    sig, _ver, flag, method, _t, _d, _crc, _cs, _us, nlen, elen = struct.unpack("<IHHHHHIIIHH", buf[a:a + 30])
    if sig != 0x04034B50:
        raise IOError(f"bad local header for {r['name']}")
    name = buf[a + 30:a + 30 + nlen].decode("utf-8" if flag & 0x800 else "cp437")
    if name != r["name"]:
        raise IOError(f"local name {name!r} != central {r['name']!r}")
    if method != r["method"] or flag & 0x1:
        raise IOError(f"unexpected method/encryption for {r['name']}")
    d0 = a + 30 + nlen + elen
    comp = bytes(buf[d0:d0 + r["csize"]])
    if len(comp) != r["csize"]:
        raise IOError("truncated member data")
    if method == 0:
        raw = comp
    elif method == 8:
        dz = zlib.decompressobj(-15)
        raw = dz.decompress(comp, r["size"] + 1)
        if dz.unconsumed_tail or not dz.eof:
            raise IOError(f"inflate did not end cleanly for {r['name']}")
    else:
        raise IOError(f"unsupported compression {method} for {r['name']}")
    if len(raw) != r["size"] or (zlib.crc32(raw) & 0xFFFFFFFF) != r["crc32"]:
        raise IOError(f"CRC/size mismatch for {r['name']}")
    return raw


def _chunks(radar):
    out, cur = [], []
    for r in radar:
        if cur and (r["off"] - cur[-1]["span_end"] > GAP or r["span_end"] - cur[0]["off"] > CHUNK_MAX):
            out.append(cur)
            cur = []
        cur.append(r)
    if cur:
        out.append(cur)
    return out


def _do_chunk(name, ch):
    lo, hi = ch[0]["off"], ch[-1]["span_end"]
    buf = get_range(name, lo, hi)
    for r in ch:
        raw = _extract(buf, lo, r)
        p = MEMBERS / safe_rel(r["name"])
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".part")
        tmp.write_bytes(raw)
        os.replace(tmp, p)
    return len(ch), hi - lo


def step_fetch(threads):
    info, rows = _load_index()
    radar = sorted((r for r in rows if is_radar(r["name"])), key=lambda r: r["off"])
    for r in radar:
        safe_rel(r["name"])
    todo = [r for r in radar if not _member_ok(r)]
    chunks = _chunks(todo)
    tot = sum(c[-1]["span_end"] - c[0]["off"] for c in chunks)
    print(f"radar members={len(radar)} to fetch={len(todo)} in {len(chunks)} ranged GETs, {tot / 1e6:.1f} MB",
          flush=True)
    done_m = done_b = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=threads) as ex:
        futs = [ex.submit(_do_chunk, SENS_NAME, ch) for ch in chunks]
        for k, f in enumerate(as_completed(futs), 1):
            m, b = f.result()
            done_m += m
            done_b += b
            if k % 20 == 0 or k == len(futs):
                print(f"  {k}/{len(futs)} GETs, {done_m} members, {done_b / 1e6:.1f} MB, "
                      f"{done_b / 1e6 / max(time.time() - t0, 1e-9):.1f} MB/s", flush=True)
    bad = [r["name"] for r in radar if not _member_ok(r)]
    if bad:
        raise SystemExit(f"{len(bad)} radar members failed verification, e.g. {bad[:3]}")
    print("all radar members present and CRC-verified", flush=True)


def radar_list_sha256(files):
    """sha256 of 'member<TAB>sha256<LF>' over the radar members in name order (MANIFEST radar_members)."""
    return hashlib.sha256("".join(f"{f['member']}\t{f['sha256']}\n" for f in files).encode()).hexdigest()


def build_manifest():
    """The MANIFEST.json dict, built from the local index and members; PinError unless it is the pinned D3."""
    info, rows = _load_index()
    radar = sorted((r for r in rows if is_radar(r["name"])), key=lambda r: r["name"])
    files = []
    for r in radar:
        b = (MEMBERS / safe_rel(r["name"])).read_bytes()
        assert len(b) == r["size"] and (zlib.crc32(b) & 0xFFFFFFFF) == r["crc32"], r["name"]
        files.append(dict(member=r["name"], bytes=r["size"], crc32=r["crc32"], archive_offset=r["off"],
                          sha256=hashlib.sha256(b).hexdigest()))
    meta = DEST / META_NAME
    man = dict(
        dataset="D3 MAN TruckScenes mini v1.2, RADAR_* members only (HELD-OUT)",
        licence="CC BY-NC-SA 4.0",
        registry="https://registry.opendata.aws/man-truckscenes/",
        official_page="https://www.man.eu/truckscenes",
        fetched_utc=info["date_utc"],
        method=("HTTP range extraction: zip tail (EOCD + central directory) fetched by Range, RADAR_* members by "
                "coalesced ranged GETs; each member inflated and checked against the central-directory CRC-32 "
                "and size. The 9.63 GB sensordata archive was not downloaded whole, so no archive sha256 exists; "
                "its S3 ETag / CRC64NVME / version id identify the exact object."),
        archives={
            META_NAME: dict(url=BASE + META_NAME, size=info[META_NAME]["bytes"], sha256=info[META_NAME]["sha256"],
                            local=str(meta.relative_to(ROOT)).replace("\\", "/"),
                            head={k: v for k, v in info[META_NAME].items() if k not in ("members", "sha256", "bytes")}),
            SENS_NAME: dict(url=BASE + SENS_NAME, size=int(info[SENS_NAME]["content-length"]),
                            sha256=None, sha256_note="not computed: archive range-extracted, not downloaded whole",
                            head={k: info[SENS_NAME][k] for k in ("etag", "last-modified", "x-amz-checksum-crc64nvme",
                                                                   "x-amz-checksum-type", "x-amz-version-id")},
                            n_members=info[SENS_NAME]["n_members"],
                            central_dir_offset=info[SENS_NAME]["central_dir_offset"],
                            tail_start=info[SENS_NAME]["tail_start"], tail_bytes=info[SENS_NAME]["tail_bytes"],
                            tail_sha256=info[SENS_NAME]["tail_sha256"],
                            local_tail="data/public/truckscenes/sensordata_tail.bin"),
        },
        radar_members=dict(count=len(files), bytes=sum(f["bytes"] for f in files),
                           sha256_of_list=radar_list_sha256(files),
                           files=files),
    )
    got = {k: man["radar_members"][k] for k in PINNED_RADAR}
    if got != PINNED_RADAR:
        raise PinError(f"radar members differ from the pinned D3 (got {got}, pinned {PINNED_RADAR})")
    if meta.is_file() and hashlib.sha256(meta.read_bytes()).hexdigest() != PINNED[META_NAME]["sha256"]:
        raise PinError(f"{meta}: sha256 != pinned metadata zip sha256")
    return man


def step_manifest():
    man = build_manifest()
    data = json.dumps(man, indent=1)
    dst = DEST / "MANIFEST.json"
    if dst.is_file() and dst.read_text(encoding="utf-8") == data:
        print(f"MANIFEST unchanged: {man['radar_members']['count']} radar members, "
              f"{man['radar_members']['bytes']} B, list sha256 {man['radar_members']['sha256_of_list']}", flush=True)
        return
    tmp = dst.with_suffix(".json.part")
    tmp.write_text(data, encoding="utf-8")
    os.replace(tmp, dst)
    print(f"MANIFEST written: {man['radar_members']['count']} radar members, {man['radar_members']['bytes']} B "
          "(data_derived/truckscenes must be re-derived: its source_manifest_sha256 changes)", flush=True)


def step_pincheck(offline=False):
    """No download: HEAD both pinned objects (version id + If-Match) unless offline, then check the local index,
    the local MANIFEST.json and the metadata zip against PINNED."""
    if not offline:
        for nm in (META_NAME, SENS_NAME):
            hd = head(nm)
            print(f"remote {nm}: pinned version served, HEAD equals the pins "
                  f"({hd['x-amz-version-id']}, {hd['etag']}, {hd['content-length']} B)", flush=True)
    _load_index()
    print("local sensordata_index.json equals the pins", flush=True)
    dst = DEST / "MANIFEST.json"
    m = json.loads(dst.read_text(encoding="utf-8"))
    rm = m["radar_members"]
    if radar_list_sha256(rm["files"]) != rm["sha256_of_list"] or \
            {k: rm[k] for k in PINNED_RADAR} != PINNED_RADAR:
        raise PinError("data/public/truckscenes/MANIFEST.json radar_members differ from the pins")
    for nm in (META_NAME, SENS_NAME):
        check_head(nm, dict(m["archives"][nm]["head"], **{"content-length": str(m["archives"][nm]["size"])}))
    if m["archives"][META_NAME]["sha256"] != PINNED[META_NAME]["sha256"] or \
            hashlib.sha256((DEST / META_NAME).read_bytes()).hexdigest() != PINNED[META_NAME]["sha256"]:
        raise PinError("metadata zip sha256 (MANIFEST or local file) != pin")
    if hashlib.sha256((DEST / "sensordata_tail.bin").read_bytes()).hexdigest() != PINNED[SENS_NAME]["tail_sha256"]:
        raise PinError("sensordata_tail.bin sha256 != pinned tail_sha256")
    print(f"local MANIFEST.json equals the pins: {rm['count']} radar members, {rm['bytes']} B, "
          f"list sha256 {rm['sha256_of_list']}", flush=True)
    rebuilt = json.dumps(build_manifest(), indent=1)
    same = rebuilt == dst.read_text(encoding="utf-8")
    print(f"MANIFEST.json rebuilt from index + members on disk: identical={same}", flush=True)
    if not same:
        raise PinError("the local members/index no longer rebuild MANIFEST.json byte-for-byte")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["index", "fetch", "manifest", "all", "pincheck"])
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--offline", action="store_true", help="pincheck: skip the two HEAD requests")
    a = ap.parse_args()
    if a.step == "pincheck":
        step_pincheck(a.offline)
        return 0
    if a.step in ("index", "all"):
        step_index()
    if a.step in ("fetch", "all"):
        step_fetch(a.threads)
    if a.step in ("manifest", "all"):
        step_manifest()
    return 0


if __name__ == "__main__":
    sys.exit(main())
