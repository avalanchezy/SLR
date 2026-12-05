"""FREEZE (PROTOCOL 1.2): hash the SLR code + discovery configuration; write config/FREEZE.json and FREEZE.sha256.

python -B bench/freeze.py write   -> creates the freeze files (refuses to overwrite)
python -B bench/freeze.py check   -> prints the current hash and whether it equals the frozen one
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def code_hash():
    h = hashlib.sha256()
    for p in sorted((ROOT / "src" / "slr").glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def config():
    from slr import discover
    from slr.backends import LEVEL
    return dict(discover_defaults={k: (list(v) if isinstance(v, tuple) else v) for k, v in discover.DEFAULT.items()},
                zstd_level=LEVEL, policies={"SLR-zstd": [0, 1, 2], "SLR-pco": [0, 1, 2, 3]},
                planner="exact (branch and bound), greedy fallback above 2e6 combinations",
                certificate="min(plan archive, type-split archive), 1-byte mode")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    fz = ROOT / "config" / "FREEZE.json"
    cur = dict(code_sha256=code_hash(), config=config())
    blob = json.dumps(cur, sort_keys=True).encode()
    digest = hashlib.sha256(blob).hexdigest()
    if cmd == "write":
        if fz.exists():
            raise SystemExit("FREEZE.json exists; refusing to overwrite")
        fz.parent.mkdir(parents=True, exist_ok=True)
        fz.write_text(json.dumps(cur, indent=1, sort_keys=True), encoding="utf-8")
        (ROOT / "config" / "FREEZE.sha256").write_text(digest + "\n", encoding="utf-8")
        print("FROZEN", digest)
    else:
        frozen = (ROOT / "config" / "FREEZE.sha256").read_text().strip() if fz.exists() else None
        print("current", digest, "frozen", frozen, "MATCH" if digest == frozen else "DIFFERENT")


def current_digest():
    cur = dict(code_sha256=code_hash(), config=config())
    return hashlib.sha256(json.dumps(cur, sort_keys=True).encode()).hexdigest()


if __name__ == "__main__":
    main()
