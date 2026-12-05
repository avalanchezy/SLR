"""Segmentations (latent levels, DESIGN 2.2.2). A segmentation maps each row to a latent index.

Spec tuples (serialized in the program table):
  ("none",)            no latents
  ("global",)          one latent vector
  ("frame",)           record frames from the container's frame table (e.g. radar packets)
  ("run", f1[, f2])    runs of identical words in key fields f1 (and f2), in file order
  ("group", f)         distinct words of a discrete key field (<= 256 values), sorted by word
  ("block", B)         fixed blocks of B rows
"""
from __future__ import annotations

import numpy as np

from .util import Reader, uvarint
from .wordmaps import words

KINDS = ["none", "global", "frame", "run", "group", "block", "groupn"]


def serialize(spec) -> bytes:
    k = KINDS.index(spec[0])
    out = bytes([k])
    if spec[0] in ("run", "groupn"):
        out += uvarint(len(spec) - 1) + b"".join(uvarint(f) for f in spec[1:])
    elif spec[0] in ("group", "block"):
        out += uvarint(spec[1])
    return out


def deserialize(r: Reader):
    kind = KINDS[r.u8()]
    if kind in ("run", "groupn"):
        m = r.uvarint()
        return (kind,) + tuple(r.uvarint() for _ in range(m))
    if kind in ("group", "block"):
        return (kind, r.uvarint())
    return (kind,)


def key_fields(spec):
    if spec[0] in ("run", "groupn"):
        return tuple(spec[1:])
    if spec[0] == "group":
        return (spec[1],)
    return ()


def frame_ids(frames: np.ndarray, n: int) -> np.ndarray:
    return np.repeat(np.arange(len(frames), dtype=np.int64), frames.astype(np.int64))


def seg_ids(spec, cols, n: int, frames=None):
    """Return (seg_id int64 array of length n, nseg)."""
    kind = spec[0]
    if kind == "none":
        return None, 0
    if kind == "global":
        return np.zeros(n, np.int64), 1
    if kind == "frame":
        ids = frame_ids(frames, n)
        return ids, int(len(frames))
    if kind == "block":
        B = spec[1]
        return np.arange(n, dtype=np.int64) // B, (n + B - 1) // B
    if kind == "run":
        ch = np.zeros(n, bool)
        if n:
            ch[0] = True
        for f in spec[1:]:
            w = words(cols[f])
            ch[1:] |= w[1:] != w[:-1]
        ids = np.cumsum(ch, dtype=np.int64) - 1
        return ids, int(ids[-1] + 1) if n else 0
    if kind == "group":
        w = words(cols[spec[1]])
        u, inv = np.unique(w, return_inverse=True)
        return inv.astype(np.int64), int(len(u))
    if kind == "groupn":
        W = [words(cols[f]) for f in spec[1:]]
        if sum(8 * w.dtype.itemsize for w in W) <= 64:  # packed key, same lexicographic order
            key = np.zeros(n, np.uint64)
            for w in W:
                key = (key << np.uint64(8 * w.dtype.itemsize)) | w.astype(np.uint64)
            u, inv = np.unique(key, return_inverse=True)
        else:
            u, inv = np.unique(np.stack([w.astype(np.uint64) for w in W], 1), axis=0, return_inverse=True)
        return inv.reshape(-1).astype(np.int64), int(len(u))
    raise ValueError(spec)
