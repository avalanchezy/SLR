"""Shared frame/segment-count coding for every baseline (PROTOCOL 3.3: varint + zstd-9, identical for every method).

frames_bytes(frames) -> int   charged size;  frames_blob(frames) -> bytes;  frames_decode(blob) -> np.ndarray (uint64)
The frozen SLR container codes its frame table inside the archive (src/slr/codec.py header); see PROTOCOL_CHANGES C8.
"""
from __future__ import annotations

import numpy as np
import zstandard as zstd

_Z9 = zstd.ZstdCompressor(level=9)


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


def frames_blob(frames) -> bytes:
    if frames is None:
        return b""
    f = np.asarray(frames).astype(np.uint64)
    raw = _uvarint(len(f)) + b"".join(_uvarint(int(c)) for c in f)
    return _Z9.compress(raw)


def frames_decode(blob: bytes) -> np.ndarray:
    if not blob:
        return None
    raw = zstd.ZstdDecompressor().decompress(blob)
    vals, x, s = [], 0, 0
    for byte in raw:
        x |= (byte & 0x7F) << s
        if byte & 0x80:
            s += 7
        else:
            vals.append(x)
            x, s = 0, 0
    n = vals[0]
    assert len(vals) == n + 1
    return np.asarray(vals[1:], dtype=np.uint64)


def frames_bytes(frames) -> int:
    """Charged bytes for the frame table; asserts the round trip."""
    if frames is None:
        return 0
    b = frames_blob(frames)
    back = frames_decode(b)
    assert np.array_equal(back, np.asarray(frames).astype(np.uint64)), "frame table round trip failed"
    return len(b)
