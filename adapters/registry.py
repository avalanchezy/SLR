"""Dataset registry: list(dataset, split) -> file ids ; load(dataset, split, fid) -> slr Table."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "adapters"))


# Datasets added after the audit (2026-12-03): each adapter module exposes files(split) and load(split, fid).
GENERIC = {
    "truckscenes": "truckscenes",            # D3 MAN TruckScenes mini, RADAR_* members (HELD-OUT)
    "tlc": "tlc",                            # D6 NYC TLC 2023-04 HVFHV (HELD-OUT)
    "fcbench": "fcbench",                    # D8 FCBench subsets (CONTROL + HELD-OUT multi-column)
    "alpbin": "alpbin",                      # D9 ALP benchmark binaries (CONTROL)
    "uci": "uci",                            # D10 UCI household power (HELD-OUT CONTROL)
    "radarscenes_odo": "radarscenes_secondary",   # D2 secondary: odometry table
    "radarscenes_full": "radarscenes_secondary",  # D2 secondary: full row incl. annotation fields
    "ais_sorted": "ais_sorted",              # D5 secondary: sorted by (MMSI, time)
}


def _mod(dataset):
    import importlib
    m = importlib.import_module(GENERIC[dataset])
    if GENERIC[dataset] == "radarscenes_secondary":
        return m.view(dataset)
    return m


def list_files(dataset, split):
    if dataset == "nuscenes":
        import nuscenes_npz as A
        return A.scenes(split)
    if dataset == "radarscenes":
        import radarscenes as A
        return A.sequences(split)
    if dataset == "dexor":
        import dexor as A
        return A.series()
    if dataset == "ais":
        import ais as A
        return A.files(split)
    if dataset == "imu":
        import imu as A
        return A.scenes(split)
    if dataset == "synthetic":
        import synthetic as A
        return A.files(split)
    if dataset in GENERIC:
        return _mod(dataset).files(split)
    raise ValueError(dataset)


def load(dataset, split, fid):
    if dataset == "nuscenes":
        import nuscenes_npz as A
        return A.load(split, fid)[0]
    if dataset == "radarscenes":
        import radarscenes as A
        return A.load(fid)
    if dataset == "dexor":
        import dexor as A
        return A.load(fid)
    if dataset == "ais":
        import ais as A
        return A.load(split, fid)
    if dataset == "imu":
        import imu as A
        return A.load(split, fid)
    if dataset == "synthetic":
        import synthetic as A
        return A.load(split, fid)
    if dataset in GENERIC:
        return _mod(dataset).load(split, fid)
    raise ValueError(dataset)
