"""SLR1 container: encode a typed table with a plan, decode it, and the type-split fallback (DESIGN 2.4-2.6).

Layout
  "SLR1" | version(1) | mode(1: 0 plan, 1 type-split fallback)
  n uvarint | F uvarint | dtype code per field (F bytes) | names (lbytes each)
  frames flag(1) [+ frames section]
  mode 0: F entries in topological order: field uvarint | kind(1) | root: rid(1)+payload | relation: arc bytes
  mode 1: per width in (1,2,4,8) with fields: one zstd-9 byte-shuffled section of the concatenated words
Archive bytes == header + sum of entries (asserted by encode()).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import relations as R
from .backends import Policy, decode_stream, encode_stream
from .routes import ROUTES
from .segment import frame_ids
from .util import Reader, dt_code, dt_from, lbytes, narrow_unsigned, uvarint
from .wordmaps import words

MAGIC = b"SLR1"
VERSION = 1


@dataclass
class Table:
    cols: list
    names: list
    frames: np.ndarray | None = None

    @property
    def n(self):
        return int(self.cols[0].size) if self.cols else 0

    @property
    def F(self):
        return len(self.cols)

    def bytes_raw(self):
        return sum(c.nbytes for c in self.cols)


class Ctx:
    def __init__(self, n, frames, policy):
        self.n, self.frames, self.policy = n, frames, policy
        if frames is not None:
            f = frames.astype(np.int64)
            self.frame_starts = np.concatenate([[0], np.cumsum(f)[:-1]]).astype(np.int64)
            self.frame_id = frame_ids(frames, n)
        else:
            self.frame_starts = self.frame_id = None


def header(table: Table, mode: int, policy: Policy) -> bytes:
    h = MAGIC + bytes([VERSION, mode]) + uvarint(table.n) + uvarint(table.F)
    h += bytes(dt_code(c.dtype) for c in table.cols)
    h += b"".join(lbytes(nm.encode()) for nm in table.names)
    if table.frames is None:
        h += b"\x00"
    else:
        h += b"\x01" + encode_stream(narrow_unsigned(table.frames.astype(np.uint64)), policy)
    return h


def root_entry(f: int, rid: int, payload: bytes) -> bytes:
    return uvarint(f) + b"\x00" + bytes([rid]) + payload


def rel_entry(f: int, arc: bytes) -> bytes:
    return uvarint(f) + b"\x01" + arc


def assemble(table: Table, entries: list[bytes], policy: Policy) -> bytes:
    h = header(table, 0, policy)
    out = h + b"".join(entries)
    assert len(out) == len(h) + sum(len(e) for e in entries)
    return out


def typesplit(table: Table, policy: Policy) -> bytes:
    h = header(table, 1, policy)
    body = b""
    for w in (1, 2, 4, 8):
        grp = [words(c) for c in table.cols if c.dtype.itemsize == w]
        if grp:
            body += encode_stream(np.concatenate(grp), policy, only=2 if w > 1 else 1)
    return h + body


def decode(buf: bytes) -> Table:
    assert buf[:4] == MAGIC, "bad magic"
    r = Reader(buf, 4)
    ver, mode = r.u8(), r.u8()
    n, F = r.uvarint(), r.uvarint()
    dts = [dt_from(r.u8()) for _ in range(F)]
    names = [r.lbytes().decode() for _ in range(F)]
    frames = decode_stream(r).astype(np.int64) if r.u8() else None
    cols = [None] * F
    if mode == 1:
        for w in (1, 2, 4, 8):
            idx = [i for i in range(F) if dts[i].itemsize == w]
            if idx:
                allw = decode_stream(r)
                for j, i in enumerate(idx):
                    cols[i] = allw[j * n:(j + 1) * n].copy().view(dts[i])
        return Table(cols, names, frames)
    ctx = Ctx(n, frames, None)
    cache = R.Cache(cols, n, frames)
    for _ in range(F):
        f = r.uvarint()
        kind = r.u8()
        if kind == 0:
            rid = r.u8()
            cols[f] = ROUTES[rid][2](r, n, dts[f], ctx)
        else:
            cols[f] = R.decode_arc(r, f, cache, dts[f])
    assert r.off == len(buf), "trailing bytes"
    return Table(cols, names, frames)


def equal(a: Table, b: Table) -> bool:
    if a.F != b.F or a.n != b.n:
        return False
    if (a.frames is None) != (b.frames is None):
        return False
    if a.frames is not None and not np.array_equal(a.frames.astype(np.int64), b.frames.astype(np.int64)):
        return False
    return all(np.array_equal(words(x), words(y)) and x.dtype == y.dtype for x, y in zip(a.cols, b.cols))
