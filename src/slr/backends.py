"""Stream back-ends. Every stream is an independent frame (exact additivity, DESIGN 2.4).

Section header = backend id (1 B) + dtype code (1 B) + count (uvarint) + payload length (uvarint).
Back-end ids: 0 raw, 1 zstd-9 plain bytes, 2 zstd-9 byte-shuffled, 3 pcodec standalone (auto config).
"""
from __future__ import annotations

import numpy as np
import zstandard as zstd

from .util import Reader, dt_code, dt_from, uvarint

try:
    from pcodec import ChunkConfig
    from pcodec import standalone as pco
    HAVE_PCO = True
except Exception:  # pragma: no cover
    HAVE_PCO = False

LEVEL = 9
_ZC = {}
_ZD = zstd.ZstdDecompressor()


def _zc(level=LEVEL):
    if level not in _ZC:
        _ZC[level] = zstd.ZstdCompressor(level=level)
    return _ZC[level]


def shuffle(a: np.ndarray) -> bytes:
    a = np.ascontiguousarray(a)
    it = a.dtype.itemsize
    if it == 1:
        return a.tobytes()
    return a.view(np.uint8).reshape(-1, it).T.copy().tobytes()


def unshuffle(b: bytes, dt, n: int) -> np.ndarray:
    dt = np.dtype(dt)
    it = dt.itemsize
    if it == 1:
        return np.frombuffer(b, dt, n).copy()
    return np.frombuffer(b, np.uint8).reshape(it, n).T.copy().reshape(-1).view(dt)


class Policy:
    """Which back-ends may be chosen. 'zstd' = SLR-zstd config; 'pco' = SLR-pco config (adds pcodec)."""

    def __init__(self, name="pco", level=LEVEL):
        self.name = name
        self.level = level
        self.allow = {0, 1, 2} | ({3} if (name == "pco" and HAVE_PCO) else set())


def _encode_with(bid: int, a: np.ndarray, level: int) -> bytes | None:
    if bid == 0:
        return np.ascontiguousarray(a).tobytes()
    if bid == 1:
        return _zc(level).compress(np.ascontiguousarray(a).tobytes())
    if bid == 2:
        if a.dtype.itemsize == 1:
            return None
        return _zc(level).compress(shuffle(a))
    if bid == 3:
        if a.dtype.itemsize < 2 or a.size == 0:
            return None
        try:
            return pco.simple_compress(np.ascontiguousarray(a), ChunkConfig())
        except Exception:
            return None
    raise ValueError(bid)


def encode_stream(a: np.ndarray, policy: Policy, only: int | None = None) -> bytes:
    """Return the complete section (header + payload), choosing the smallest allowed back-end."""
    a = np.ascontiguousarray(a)
    a = a.astype(a.dtype.newbyteorder("<"), copy=False)
    best = None
    cands = [only] if only is not None else sorted(policy.allow)
    for bid in cands:
        if a.size == 0 and bid != 0:
            continue
        p = _encode_with(bid, a, policy.level)
        if p is None:
            continue
        if best is None or len(p) < len(best[1]):
            best = (bid, p)
    bid, p = best
    return bytes([bid, dt_code(a.dtype)]) + uvarint(int(a.size)) + uvarint(len(p)) + p


def decode_stream(r: Reader) -> np.ndarray:
    bid = r.u8()
    dt = dt_from(r.u8())
    n = r.uvarint()
    p = r.take(r.uvarint())
    if bid == 0:
        return np.frombuffer(p, dt, n).copy()
    if bid == 1:
        return np.frombuffer(_ZD.decompress(p, max_output_size=n * dt.itemsize), dt, n).copy()
    if bid == 2:
        return unshuffle(_ZD.decompress(p, max_output_size=n * dt.itemsize), dt, n)
    if bid == 3:
        out = pco.simple_decompress(p)
        return np.ascontiguousarray(out).view(dt).copy()
    raise ValueError(f"backend {bid}")


def zbytes_shuffled(a: np.ndarray, level: int = LEVEL) -> int:
    """Fast size estimate used during discovery: zstd-level of the byte-shuffled stream."""
    return len(_zc(level).compress(shuffle(a)))
