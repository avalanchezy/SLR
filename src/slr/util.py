"""Varints, dtype codes and a byte reader shared by the container code."""
from __future__ import annotations

import numpy as np

DTYPES = ["<u1", "<i1", "<u2", "<i2", "<u4", "<i4", "<u8", "<i8", "<f4", "<f8"]
DT_CODE = {np.dtype(d).str: i for i, d in enumerate(DTYPES)}
DT_CODE[np.dtype("|u1").str] = 0
DT_CODE[np.dtype("|i1").str] = 1


def dt_code(dt) -> int:
    return DT_CODE[np.dtype(dt).newbyteorder("<").str if np.dtype(dt).itemsize > 1 else np.dtype(dt).str]


def dt_from(code: int) -> np.dtype:
    return np.dtype(DTYPES[code])


def is_float(dt) -> bool:
    return np.dtype(dt).kind == "f"


def uvarint(x: int) -> bytes:
    assert x >= 0
    out = bytearray()
    while True:
        b = x & 0x7F
        x >>= 7
        if x:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def svarint(x: int) -> bytes:
    return uvarint((x << 1) ^ (x >> 127) if x < 0 else x << 1)


def lbytes(b: bytes) -> bytes:
    return uvarint(len(b)) + b


class Reader:
    def __init__(self, buf: bytes, off: int = 0):
        self.buf = buf
        self.off = off

    def u8(self) -> int:
        v = self.buf[self.off]
        self.off += 1
        return v

    def uvarint(self) -> int:
        shift = 0
        x = 0
        while True:
            b = self.buf[self.off]
            self.off += 1
            x |= (b & 0x7F) << shift
            if not b & 0x80:
                return x
            shift += 7

    def svarint(self) -> int:
        z = self.uvarint()
        return (z >> 1) ^ -(z & 1)

    def take(self, n: int) -> bytes:
        b = self.buf[self.off:self.off + n]
        self.off += n
        return b

    def lbytes(self) -> bytes:
        return self.take(self.uvarint())


def narrow_unsigned(z: np.ndarray) -> np.ndarray:
    """Narrow a non-negative integer array to the smallest unsigned dtype holding its max."""
    if z.size == 0:
        return z.astype(np.uint8)
    m = int(z.max())
    for dt in (np.uint8, np.uint16, np.uint32, np.uint64):
        if m <= np.iinfo(dt).max:
            return z.astype(dt)
    raise ValueError("too wide")


def for_narrow(v: np.ndarray):
    """Frame-of-reference + narrowing for signed/unsigned integer arrays (bijective given base).

    Returns (base:int, narrowed unsigned array)."""
    if v.size == 0:
        return 0, v.astype(np.uint8)
    v64 = v.astype(np.int64) if v.dtype != np.uint64 else v
    if v.dtype == np.uint64:
        base = int(v.min())
        return base, narrow_unsigned((v - np.uint64(base)).astype(np.uint64))
    base = int(v64.min())
    return base, narrow_unsigned((v64 - base).astype(np.uint64))


def unfor(base: int, z: np.ndarray, dt) -> np.ndarray:
    dt = np.dtype(dt)
    if dt == np.uint64:
        return (z.astype(np.uint64) + np.uint64(base)).astype(dt)
    return (z.astype(np.int64) + base).astype(dt)
