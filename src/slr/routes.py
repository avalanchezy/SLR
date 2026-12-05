"""Layer L1: root routes (DESIGN 2.1). Each route is bijective on words for every input:
checked routes store non-admitted rows as exceptions (raw words).

enc(col, ctx) -> bytes (params followed by sections) or None if not applicable.
dec(reader, n, dtype, ctx) -> column.
"""
from __future__ import annotations

import math

import numpy as np

from .backends import decode_stream, encode_stream
from .segment import frame_ids
from .util import Reader, for_narrow, narrow_unsigned, svarint, unfor, uvarint
from .wordmaps import UINT, words, zigzag, unzigzag, zulp_fwd, zulp_inv


def _u(a):
    return words(a)


def _wrap_sub(a_u, b_u):
    with np.errstate(over="ignore"):
        return (a_u - b_u).astype(a_u.dtype, copy=False)


def _wrap_add(a_u, b_u):
    with np.errstate(over="ignore"):
        return (a_u + b_u).astype(a_u.dtype, copy=False)


def _zz_narrow(d_u):
    """unsigned wrap-difference -> zigzag -> narrowed (bijective given target width)."""
    if d_u.dtype.itemsize == 1:
        s = d_u.view(np.int8).astype(np.int16)
        z = ((s << 1) ^ (s >> 15)).astype(np.uint16)
        return narrow_unsigned(z)
    if d_u.dtype.itemsize == 2:
        s = d_u.view(np.int16).astype(np.int32)
        z = ((s << 1) ^ (s >> 31)).astype(np.uint32)
        return narrow_unsigned(z)
    return narrow_unsigned(zigzag(d_u))


def _unzz(z, it):
    ut = UINT.get(it, None)
    if it == 1:
        z = z.astype(np.int16)
        s = (z >> 1) ^ -(z & 1)
        return s.astype(np.int8).view(np.uint8)
    if it == 2:
        z = z.astype(np.int32)
        s = (z >> 1) ^ -(z & 1)
        return s.astype(np.int16).view(np.uint16)
    return unzigzag(z.astype(ut))


def _uint_of(it):
    return {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[it]


# ---------------------------------------------------------------- RAW / CONST
def raw_enc(col, ctx):
    return encode_stream(col, ctx.policy)


def raw_dec(r, n, dt, ctx):
    return decode_stream(r).view(dt)


def const_enc(col, ctx):
    w = _u(col)
    if col.size == 0 or not np.all(w == w[0]):
        return None
    return col[:1].tobytes()


def const_dec(r, n, dt, ctx):
    v = np.frombuffer(r.take(dt.itemsize), dt, 1)
    return np.repeat(v, n)


# ---------------------------------------------------------------- integer routes
def ifor_enc(col, ctx):
    if col.dtype.kind not in "iu":
        return None
    base, z = for_narrow(col)
    return svarint(base) + encode_stream(z, ctx.policy)


def ifor_dec(r, n, dt, ctx):
    base = r.svarint()
    return unfor(base, decode_stream(r), dt)


def idelta_enc(col, ctx):
    if col.dtype.kind not in "iu" or col.size == 0:
        return None
    u = _u(col)
    prev = np.empty_like(u)
    prev[0] = 0
    prev[1:] = u[:-1]
    return encode_stream(_zz_narrow(_wrap_sub(u, prev)), ctx.policy)


def idelta_dec(r, n, dt, ctx):
    d = _unzz(decode_stream(r), dt.itemsize)
    with np.errstate(over="ignore"):
        u = np.cumsum(d, dtype=_uint_of(dt.itemsize))
    return u.view(dt)


def segconst_enc(col, ctx):
    if ctx.frames is None or col.size == 0:
        return None
    u = _u(col)
    starts = ctx.frame_starts
    nonempty = ctx.frames > 0
    first = np.zeros(len(ctx.frames), u.dtype)
    first[nonempty] = u[starts[nonempty]]
    fid = ctx.frame_id
    res = _zz_narrow(_wrap_sub(u, first[fid]))
    if col.dtype.kind in "iu":
        base, fz = for_narrow(first.view(col.dtype))
        return svarint(base) + encode_stream(fz, ctx.policy) + encode_stream(res, ctx.policy)
    return svarint(0) + encode_stream(first, ctx.policy) + encode_stream(res, ctx.policy)


def segconst_dec(r, n, dt, ctx):
    base = r.svarint()
    fz = decode_stream(r)
    if dt.kind in "iu":
        first = _u(unfor(base, fz, dt))
    else:
        first = fz
    res = _unzz(decode_stream(r), dt.itemsize)
    return _wrap_add(first[ctx.frame_id], res).view(dt)


def segramp_enc(col, ctx):
    if ctx.frames is None or col.dtype.kind not in "iu" or col.size == 0:
        return None
    u = _u(col)
    ramp = (np.arange(len(u), dtype=np.int64) - ctx.frame_starts[ctx.frame_id]).astype(u.dtype)
    return encode_stream(_zz_narrow(_wrap_sub(u, ramp)), ctx.policy)


def segramp_dec(r, n, dt, ctx):
    ramp = (np.arange(n, dtype=np.int64) - ctx.frame_starts[ctx.frame_id]).astype(_uint_of(dt.itemsize))
    return _wrap_add(ramp, _unzz(decode_stream(r), dt.itemsize)).view(dt)


# ---------------------------------------------------------------- float temporal
def prev_enc(col, ctx):
    if col.dtype.kind != "f" or col.size == 0:
        return None
    u = _u(col)
    prev = np.empty_like(u)
    prev[0] = 0
    prev[1:] = u[:-1]
    return encode_stream(narrow_unsigned(zulp_fwd(u, prev)), ctx.policy)


def prev_dec(r, n, dt, ctx):
    from .wordmaps import unkey
    ut = _uint_of(dt.itemsize)
    d = unzigzag(decode_stream(r).astype(ut))
    # key(w_i) = key(w_{i-1}) + d_i (mod 2^W), w_{-1} = +0 (key 0): a wrapping cumulative sum in key space
    with np.errstate(over="ignore"):
        k = np.cumsum(d, dtype=ut)
    return unkey(k).view(dt)


# ---------------------------------------------------------------- decimal lattice (LAT-DEC + gcd)
POW10 = [10.0 ** e for e in range(23)]


def _replay(k_i64, e, dt):
    with np.errstate(all="ignore"):
        x = k_i64.astype(np.float64) / np.float64(POW10[e])
        return x.astype(dt)


def _admit(col, e):
    dt = col.dtype
    x = col.astype(np.float64)
    with np.errstate(all="ignore"):
        kf = np.rint(x * np.float64(POW10[e]))
    ok = np.isfinite(kf) & (np.abs(kf) < 2.0 ** 52)
    k = np.where(ok, kf, 0).astype(np.int64)
    rec = _replay(k, e, dt)
    ok &= _u(rec) == _u(col)
    return k, ok


def lat_choose_e(col, emax=None, sample=65536):
    """Smallest decimal exponent whose admission is within 1e-3 of the best (encoder-only)."""
    if col.dtype.kind != "f" or col.size == 0:
        return None
    emax = emax if emax is not None else (12 if col.dtype.itemsize == 4 else 18)
    idx = np.linspace(0, col.size - 1, min(sample, col.size)).astype(np.int64)
    s = col[idx]
    fin = np.isfinite(s)
    if not fin.any():
        return None
    adm = []
    for e in range(emax + 1):
        _, ok = _admit(s, e)
        adm.append(ok.mean())
    best = max(adm)
    if best < 0.5:
        return None
    for e, a in enumerate(adm):
        if a >= best - 1e-3:
            return e
    return None


def lat_enc(col, ctx, e=None, delta=0):
    if col.dtype.kind != "f" or col.size == 0:
        return None
    if e is None:
        e = lat_choose_e(col)
        if e is None:
            return None
    k, ok = _admit(col, e)
    if not ok.any():
        return None
    ka = k[ok]
    k0 = int(ka[0])
    g = int(np.gcd.reduce(np.abs(ka - k0))) if ka.size > 1 else 0
    g = g if g > 0 else 1
    c = k0 % g
    K = np.where(ok, (k - c) // g, 0)
    # exceptions: positions (delta, narrowed) and raw words
    pos = np.flatnonzero(~ok)
    if ok.all():
        Kc = K
    else:
        Kc = K.copy()
        # fill exception slots with the previous admitted code (keeps code streams smooth)
        fill = np.maximum.accumulate(np.where(ok, np.arange(K.size), -1))
        Kc = np.where(ok, K, np.where(fill >= 0, K[np.maximum(fill, 0)], 0))
    if delta:
        d = np.diff(Kc, prepend=np.int64(0))
        base, z = 0, narrow_unsigned(zigzag(d.view(np.uint64)))
    else:
        base, z = for_narrow(Kc)
    out = bytes([e, delta, 1 if pos.size else 0]) + uvarint(g) + svarint(c) + svarint(base)
    out += encode_stream(z, ctx.policy)
    if pos.size:
        dp = np.diff(pos, prepend=np.int64(0))
        out += encode_stream(narrow_unsigned(dp.astype(np.uint64)), ctx.policy)
        out += encode_stream(_u(col)[pos], ctx.policy)
    return out


def lat_dec(r, n, dt, ctx):
    e, delta, has_exc = r.u8(), r.u8(), r.u8()
    g = r.uvarint()
    c = r.svarint()
    base = r.svarint()
    z = decode_stream(r)
    if delta:
        K = np.cumsum(unzigzag(z.astype(np.uint64)).view(np.int64))
    else:
        K = z.astype(np.int64) + base
    k = K * g + c
    x = _replay(k, e, dt)
    if has_exc:
        pos = np.cumsum(decode_stream(r).astype(np.int64))
        w = decode_stream(r)
        xu = _u(x)
        xu[pos] = w
    return x


# ---------------------------------------------------------------- registry
ROUTES = [  # id: (name, enc, dec)
    ("RAW", raw_enc, raw_dec),
    ("CONST", const_enc, const_dec),
    ("IFOR", ifor_enc, ifor_dec),
    ("IDELTA", idelta_enc, idelta_dec),
    ("SEGCONST", segconst_enc, segconst_dec),
    ("SEGRAMP", segramp_enc, segramp_dec),
    ("PREV", prev_enc, prev_dec),
    ("LAT", lat_enc, lat_dec),
    ("LATD", lambda col, ctx: lat_enc(col, ctx, delta=1), lat_dec),
]
RID = {name: i for i, (name, _, _) in enumerate(ROUTES)}


def best_root(col, ctx, allowed=None):
    """Exact bytes for every applicable L1 route; returns (rid, payload) of the smallest."""
    best = None
    names = allowed or [n for n, _, _ in ROUTES]
    e_cache = None
    for name in names:
        rid = RID[name]
        _, enc, _ = ROUTES[rid]
        if name in ("LAT", "LATD"):
            if e_cache is None:
                e_cache = (lat_choose_e(col),) if col.dtype.kind == "f" else (None,)
            if e_cache[0] is None:
                continue
            p = lat_enc(col, ctx, e=e_cache[0], delta=1 if name == "LATD" else 0)
        else:
            p = enc(col, ctx)
        if p is None:
            continue
        if best is None or len(p) < len(best[1]):
            best = (rid, p)
    return best
