"""RadarScenes adapter (D2). Primary record: 11 numeric fields of `radar_data`, file order (PROTOCOL 2).

extract(): copies each sequence's radar_data.h5 out of the verified Zenodo zip (CRC checked by zipfile)
into data_derived/radarscenes/, recording sha256 in MANIFEST.json. load(): reads the numeric fields.
Splits: fit = sequence ids divisible by 10 (15 sequences); heldout = the other 143.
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

ZIP = ROOT / "data" / "public" / "radarscenes" / "RadarScenes.zip"
DER = ROOT / "data_derived" / "radarscenes"
FIELDS = ["timestamp", "sensor_id", "range_sc", "azimuth_sc", "rcs", "vr", "vr_compensated", "x_cc", "y_cc",
          "x_seq", "y_seq"]


def seq_id(name: str) -> int:
    return int(name.split("_")[1])


def sequences(split):
    allseq = sorted((p.name for p in DER.glob("sequence_*")), key=seq_id)
    if split == "fit":
        return [s for s in allseq if seq_id(s) % 10 == 0]
    if split == "heldout":
        return [s for s in allseq if seq_id(s) % 10 != 0]
    if split == "heldout_mod3":
        return [s for s in allseq if seq_id(s) % 10 != 0 and seq_id(s) % 3 == 1]
    raise ValueError(split)


def load(seq):
    import h5py
    with h5py.File(DER / seq / "radar_data.h5", "r") as f:
        R = f["radar_data"][()]
    cols = [np.ascontiguousarray(R[k]) for k in FIELDS]
    cols = [c.astype(c.dtype.newbyteorder("<")) for c in cols]
    return Table(cols, list(FIELDS), None)


def extract():
    DER.mkdir(parents=True, exist_ok=True)
    man = []
    with zipfile.ZipFile(ZIP) as z:
        infos = [i for i in z.infolist() if i.filename.endswith("radar_data.h5")]
        for i in sorted(infos, key=lambda i: seq_id(i.filename.split("/")[2])):
            seq = i.filename.split("/")[2]
            dst = DER / seq / "radar_data.h5"
            dst.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            with z.open(i) as src, dst.open("wb") as out:  # zipfile verifies the CRC-32 at EOF
                while True:
                    b = src.read(1 << 24)
                    if not b:
                        break
                    h.update(b)
                    out.write(b)
            man.append(dict(sequence=seq, member=i.filename, bytes=i.file_size, crc32=i.CRC, sha256=h.hexdigest()))
            print(seq, i.file_size, flush=True)
        for extra in ("RadarScenes/Readme.md", "RadarScenes/data/sensors.json"):
            (DER / Path(extra).name).write_bytes(z.read(extra))
    (DER / "MANIFEST.json").write_text(json.dumps(dict(source=str(ZIP), files=man), indent=1), encoding="utf-8")


if __name__ == "__main__":
    extract()
