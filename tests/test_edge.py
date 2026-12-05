"""Theorem 1 acceptance: lossless for every input. Random tables with planted relations, edge words
(NaN payloads, +-0, +-Inf, subnormals, max/min), constant columns, empty and one-row frames, int fields.
python -B tests/test_edge.py [n_seeds]
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from slr.backends import Policy  # noqa: E402
from slr.codec import Table, decode, equal  # noqa: E402
from slr.encoder import encode_table  # noqa: E402

EDGE32 = np.array([0x00000000, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000, 0x7FC12345, 0xFFC00001, 0x7F800001,
                   0x00000001, 0x807FFFFF, 0x7F7FFFFF, 0xFF7FFFFF], np.uint32)
EDGE64 = np.array([0, 1 << 63, 0x7FF0000000000000, 0xFFF0000000000000, 0x7FF8000000000000, 0x7FF0000000000ABC,
                   1, 0x800FFFFFFFFFFFFF, 0x7FEFFFFFFFFFFFFF], np.uint64)


def make(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 6000))
    # frames with empty and one-row frames
    k = int(rng.integers(1, 60))
    cuts = np.sort(rng.integers(0, n + 1, size=k - 1))
    frames = np.diff(np.concatenate([[0], cuts, [n]])).astype(np.uint16) if rng.random() < 0.7 else None
    x = (rng.integers(-500, 500, n) / 5).astype(np.float32)           # decimal lattice
    y = ((2 * rng.integers(-300, 300, n) + 1) / 10).astype(np.float32)  # odd lattice
    th = rng.normal(0, 3, 2)
    r = np.sqrt(x.astype(np.float64) ** 2 + y.astype(np.float64) ** 2) + 1e-9
    v = ((x * th[0] + y * th[1]) / r).astype(np.float32)               # projection-like relation
    w = (v.astype(np.float64) * y / np.where(x == 0, 1, x)).astype(np.float32)  # muldiv relation
    q = rng.normal(0, 1, n).astype(np.float64)                         # f64 noise column
    c = np.full(n, 3.25, np.float32)                                   # constant
    phi = rng.uniform(-1.5, 1.5, n).astype(np.float32)
    rho = rng.uniform(0, 80, n).astype(np.float32)
    pol = (1.2 + rho.astype(np.float64) * np.cos(phi) * 0.9).astype(np.float32)  # polar relation
    g = rng.integers(0, 5, n).astype(np.uint8)
    h = ((g * 3 + (rng.random(n) < 0.05)) % 7).astype(np.uint8)        # lookup relation
    ids = np.zeros(n, np.uint16)
    if frames is not None:
        s = 0
        for f in frames:
            ids[s:s + f] = np.arange(f)
            s += f
    big = rng.integers(-2**62, 2**62, n).astype(np.int64)
    cols = [x, y, v, w, q, c, phi, rho, pol, g, h, ids, big]
    # sprinkle edge words into the float columns
    for col in (x, y, v, w, pol, phi):
        m = rng.random(n) < 0.02
        col.view(np.uint32)[m] = rng.choice(EDGE32, m.sum())
    m = rng.random(n) < 0.02
    q.view(np.uint64)[m] = rng.choice(EDGE64, m.sum())
    names = [f"f{i}" for i in range(len(cols))]
    return Table([np.ascontiguousarray(cc) for cc in cols], names, frames)


def main():
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    fails = 0
    for s in range(seeds):
        t = make(20261203 + s)
        for pol in ("zstd", "pco"):
            buf, rep = encode_table(t, Policy(pol))
            ok = equal(t, decode(buf))
            rels = [(f["name"], f["inst"]["fam"], f["inst"]["op"]) for f in rep["fields"] if f["kind"] == "rel"]
            print(f"seed {s} n={t.n} frames={'none' if t.frames is None else len(t.frames)} {pol}: exact={ok} "
                  f"bytes={len(buf)} mode={rep['mode']} rels={rels}", flush=True)
            fails += not ok
    # degenerate tables
    for t in (Table([np.array([np.nan], np.float32)], ["a"], None),
              Table([np.array([-0.0, 0.0], np.float64), np.array([7, 7], np.uint8)], ["a", "b"], np.array([0, 2, 0], np.uint16))):
        buf, rep = encode_table(t, Policy("pco"))
        ok = equal(t, decode(buf))
        print("degenerate", t.n, "exact", ok)
        fails += not ok
    print("FAILURES", fails)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
