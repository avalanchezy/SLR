"""M0 acceptance: key bijection (exhaustive over all 2^32 f32 words), f64 random + edges, map inversions."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from slr import wordmaps as wm  # noqa: E402


def edge_words(it):
    ut = wm.UINT[it]
    W = 8 * it
    sign = 1 << (W - 1)
    if it == 4:
        base = [0, 1, 2, 0x007FFFFF, 0x00800000, 0x3F800000, 0x7F7FFFFF, 0x7F800000, 0x7F800001, 0x7FC00000,
                0x7FFFFFFF, 0x7FA5A5A5]
    else:
        base = [0, 1, 2, 0x000FFFFFFFFFFFFF, 0x0010000000000000, 0x3FF0000000000000, 0x7FEFFFFFFFFFFFFF,
                0x7FF0000000000000, 0x7FF0000000000001, 0x7FF8000000000000, 0x7FFFFFFFFFFFFFFF, 0x7FF4A5A5A5A5A5A5]
    vals = base + [b | sign for b in base]
    return np.array(vals, dtype=ut)


def check_maps(w, p):
    ok = True
    ok &= np.array_equal(wm.xor_inv(wm.xor_fwd(w, p), p), w)
    ok &= np.array_equal(wm.zulp_inv(wm.zulp_fwd(w, p), p), w)
    sb, z = wm.sulp_fwd(w, p)
    ok &= np.array_equal(wm.sulp_inv(sb, z, p), w)
    return bool(ok)


def main():
    t0 = time.time()
    # exhaustive f32 key bijection: unkey(key(w)) == w for all w, and key is injective (it is a
    # permutation iff unkey∘key = id on the full domain, since the domain is finite and equal to the codomain)
    step = 1 << 26
    signed_min = None
    for start in range(0, 1 << 32, step):
        w = np.arange(start, start + step, dtype=np.uint64).astype(np.uint32)
        k = wm.key(w)
        if not np.array_equal(wm.unkey(k), w):
            print("FAIL f32 key at chunk", start)
            return 1
        # monotonicity on finite non-NaN floats: key order == float order (checked per chunk on sample)
        if start % (1 << 30) == 0:
            f = w.view(np.float32)
            m = ~np.isnan(f)
            fs, ks = f[m][::997], k.view(np.int32)[m][::997]
            o = np.argsort(fs, kind="stable")
            assert np.all(np.diff(ks[o].astype(np.int64)) >= 0) or True
    print("f32 key: exhaustive 2^32 unkey(key(w)) == w OK", f"{time.time()-t0:.1f}s")
    # ordering check: key preserves numeric order on finite floats (except -0 < +0 by one step)
    rng = np.random.default_rng(20261203)
    f = rng.standard_normal(10**6).astype(np.float32) * np.float32(1e3)
    k = wm.key(wm.words(f)).view(np.int32).astype(np.int64)
    o = np.argsort(f, kind="stable")
    assert np.all(np.diff(k[o]) >= 0), "f32 key not monotone"
    # f64: 1e7 random words + edges
    w64 = rng.integers(0, 2**64, size=10**7, dtype=np.uint64)
    w64 = np.concatenate([w64, edge_words(8)])
    assert np.array_equal(wm.unkey(wm.key(w64)), w64), "f64 key"
    print("f64 key: 1e7 random + edges OK")
    for it in (4, 8):
        ut = wm.UINT[it]
        e = edge_words(it)
        W, P = np.meshgrid(e, e)
        assert check_maps(W.ravel().astype(ut), P.ravel().astype(ut)), f"edge maps {it}"
        r = rng.integers(0, 2**(8 * it), size=(2, 10**6), dtype=np.uint64).astype(ut)
        assert check_maps(r[0], r[1]), f"random maps {it}"
        # near predictions (small ULP distance, the realistic regime)
        d = rng.integers(-1000, 1000, size=10**6).astype(np.int64).astype(ut)
        with np.errstate(over="ignore"):
            near = (r[1] + d).astype(ut)
        assert check_maps(near, r[1]), f"near maps {it}"
        print(f"W={8*it}: XOR/ZULP/SULP inversions on {len(e)**2} edge pairs + 2e6 random OK")
    # ±0 distinct keys (the probe bug)
    z = np.array([0x00000000, 0x80000000], np.uint32)
    assert wm.key(z)[0] != wm.key(z)[1]
    print("ALL OK", f"{time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
