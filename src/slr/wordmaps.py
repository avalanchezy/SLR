"""Bijective word maps used for residual coding (DESIGN 2.2.4).

Every map below is a bijection on {0,1}^W for a fixed prediction word p, W in {32, 64}.
Words are numpy unsigned arrays (uint32 / uint64); all arithmetic is modulo 2^W.
"""
from __future__ import annotations

import numpy as np

UINT = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}
SINT = {1: np.int8, 2: np.int16, 4: np.int32, 8: np.int64}


def _consts(w: np.ndarray):
    it = w.dtype.itemsize
    W = 8 * it
    ut = UINT[it]
    sign = ut(1) << ut(W - 1)
    mask = sign - ut(1)
    return W, ut, sign, mask


def words(a: np.ndarray) -> np.ndarray:
    """Float/int array -> unsigned word view (same itemsize)."""
    a = np.ascontiguousarray(a)
    return a.view(UINT[a.dtype.itemsize])


# ---------------------------------------------------------------- ordered key
def key(w: np.ndarray) -> np.ndarray:
    """Sign-magnitude float word -> two's-complement ordered key (as unsigned).

    key(w) = w if sign(w)=0 else -1 - (w & mask)  (mod 2^W).  +0 -> 0, -0 -> -1.
    Bijection onto [-2^(W-1), 2^(W-1)) read as signed.
    """
    W, ut, sign, mask = _consts(w)
    neg = (w & sign) != 0
    return np.where(neg, ~(w & mask), w).astype(ut, copy=False)


def unkey(k: np.ndarray) -> np.ndarray:
    W, ut, sign, mask = _consts(k)
    neg = (k & sign) != 0
    return np.where(neg, (~k) | sign, k).astype(ut, copy=False)


# ---------------------------------------------------------------- zigzag
def zigzag(d: np.ndarray) -> np.ndarray:
    """Unsigned W-bit two's complement d -> zigzag code (unsigned W-bit)."""
    it = d.dtype.itemsize
    s = d.view(SINT[it])
    W = 8 * it
    return ((s << SINT[it](1)) ^ (s >> SINT[it](W - 1))).view(UINT[it])


def unzigzag(z: np.ndarray) -> np.ndarray:
    it = z.dtype.itemsize
    ut = UINT[it]
    return ((z >> ut(1)) ^ (ut(0) - (z & ut(1)))).astype(ut, copy=False)


# ---------------------------------------------------------------- maps
def xor_fwd(w, p):
    return w ^ p


def xor_inv(r, p):
    return r ^ p


def zulp_fwd(w, p):
    with np.errstate(over="ignore"):
        return zigzag((key(w) - key(p)).astype(w.dtype, copy=False))


def zulp_inv(r, p):
    with np.errstate(over="ignore"):
        return unkey((key(p) + unzigzag(r)).astype(r.dtype, copy=False))


def sulp_fwd(w, p):
    """Sign-split ULP: (packed sign-xor bits, zigzag((|w|-|p|) mod 2^(W-1)))."""
    W, ut, sign, mask = _consts(w)
    sbits = np.packbits(((w ^ p) >> ut(W - 1)).astype(np.uint8))
    with np.errstate(over="ignore"):
        dm = ((w & mask) - (p & mask)) & mask  # (W-1)-bit two's complement
    # sign-extend from W-1 bits, then standard zigzag (fits: |x| < 2^(W-2))
    top = ut(1) << ut(W - 2)
    s = np.where(dm & top, dm | sign, dm).astype(ut)
    return sbits, zigzag(s)


def sulp_inv(sbits, z, p):
    W, ut, sign, mask = _consts(p)
    n = p.shape[0]
    sx = np.unpackbits(sbits, count=n).astype(ut)
    x = unzigzag(z)
    with np.errstate(over="ignore"):
        mag = ((p & mask) + x) & mask
    s = (p >> ut(W - 1)) ^ sx
    return (mag | (s << ut(W - 1))).astype(ut, copy=False)


RMAPS = ("XOR", "ZULP", "SULP")
