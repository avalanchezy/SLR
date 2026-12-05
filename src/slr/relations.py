"""Layer L2: segment-latent relations (DESIGN 2.2). Template instance -> fit -> replay -> residual.

Instance = dict(fam, op, tgt, par, seg, rmap, prec, fit) ; 'fit' is encoder-only (not serialized).
Program entry: fam(1) op(1) npar(uvarint) par(uvarints) seg(spec) rmap(1) prec(1)
Sections: [latents (m x nseg, transposed)] + residual stream(s).
"""
from __future__ import annotations

import numpy as np

from . import kernel as K
from .backends import decode_stream, encode_stream, zbytes_shuffled
from .segment import deserialize, key_fields, seg_ids, serialize
from .util import Reader, narrow_unsigned, uvarint
from .wordmaps import UINT, sulp_fwd, sulp_inv, words, xor_fwd, xor_inv, zulp_fwd, zulp_inv

FAMS = ["T0", "T1", "T2", "T3", "TL"]
OPS = {"T0": ["copy", "add", "sub", "mul", "div", "muldiv", "neg", "sum3", "unit3"],
       "T1": ["aff"], "T2": ["proj"], "T3": ["polar", "scalar", "harm"], "TL": ["lookup"]}
RMAPS = ["XOR", "ZULP", "SULP", "ZINT"]
PRECS = ["f32", "f64", "native"]


def n_latents(inst) -> int:
    fam, op, npar = inst["fam"], inst["op"], len(inst["par"])
    if fam == "T0":
        return 0
    if fam == "T1":
        return 1 + npar
    if fam == "T2":
        return 2
    if fam == "T3":
        return {"polar": 3, "scalar": 2, "harm": 3}[op]
    if fam == "TL":
        return 1
    raise ValueError(fam)


def serialize_inst(inst) -> bytes:
    out = bytes([FAMS.index(inst["fam"]), OPS[inst["fam"]].index(inst["op"])])
    out += uvarint(len(inst["par"])) + b"".join(uvarint(p) for p in inst["par"])
    out += serialize(inst["seg"]) + bytes([RMAPS.index(inst["rmap"]), PRECS.index(inst["prec"])])
    return out


def deserialize_inst(r: Reader, tgt: int):
    fam = FAMS[r.u8()]
    op = OPS[fam][r.u8()]
    par = tuple(r.uvarint() for _ in range(r.uvarint()))
    seg = deserialize(r)
    rmap = RMAPS[r.u8()]
    prec = PRECS[r.u8()]
    return dict(fam=fam, op=op, tgt=tgt, par=par, seg=seg, rmap=rmap, prec=prec)


def deps(inst):
    return tuple(sorted(set(inst["par"]) | set(key_fields(inst["seg"]))))


# ---------------------------------------------------------------- prediction (shared kernel)
def predict64(inst, P64, th_rows, trig=None, unit=None):
    fam, op = inst["fam"], inst["op"]
    if fam == "T0":
        return K.t0(op, P64)
    if fam == "T1":
        return K.t1(P64, th_rows)
    if fam == "T2":
        return K.t2(P64, th_rows, unit)
    if fam == "T3":
        return K.t3(op, P64, th_rows, trig)
    raise ValueError(fam)


def gather(theta, sid):
    """theta: (nseg, m) float32/64 -> list of m per-row float64 arrays (exact widening)."""
    if theta is None or sid is None:
        return []
    t64 = theta.astype(np.float64)
    return [t64[:, j][sid] for j in range(theta.shape[1])]


# ---------------------------------------------------------------- fit (encoder-only numerics)
def _features(inst, P64, t64, partner64=None, trig=None, unit=None):
    """Return (z, G list) such that, in exact arithmetic, target ~ z-model: z ~ sum_j th_j G_j."""
    fam, op = inst["fam"], inst["op"]
    with np.errstate(all="ignore"):
        if fam == "T1":
            G = [np.ones_like(t64)] + list(P64)
            return t64, G
        if fam == "T2":
            u1, u2 = K.unit2(P64[0], P64[1]) if unit is None else unit
            base = (P64[2] * u1 + P64[3] * u2) if len(P64) == 4 else np.zeros_like(t64)
            if partner64 is not None:  # projected-domain fit (better conditioned)
                return (t64 * u1 + partner64 * u2) - base, [u1, u2]
            return t64 - base * u1, [u1 * u1, u2 * u1]
        if fam == "T3":
            sn, cs = trig if trig is not None else K.sincos(P64[-1])
            if op == "polar":
                return t64, [np.ones_like(t64), P64[0] * cs, P64[0] * sn]
            if op == "scalar":
                return t64 - P64[0], [cs, sn]
            if op == "harm":
                return t64, [np.ones_like(t64), cs, sn]
    raise ValueError(fam)


def fit_theta(inst, P64, t64, sid, nseg, partner64=None, trig=None, unit=None):
    m = n_latents(inst)
    z, G = _features(inst, P64, t64, partner64, trig, unit)
    ok = np.isfinite(z)
    for g in G:
        ok &= np.isfinite(g)
    w = ok.astype(np.float64)
    z = np.where(ok, z, 0.0)
    G = [np.where(ok, g, 0.0) for g in G]
    cnt = np.bincount(sid, weights=w, minlength=nseg)
    A = np.empty((nseg, m, m))
    b = np.empty((nseg, m))
    for i in range(m):
        b[:, i] = np.bincount(sid, weights=G[i] * z, minlength=nseg)
        for j in range(i, m):
            A[:, i, j] = np.bincount(sid, weights=G[i] * G[j], minlength=nseg)
            A[:, j, i] = A[:, i, j]
    th = np.zeros((nseg, m))
    good = cnt >= m
    if good.any():
        Ag = A[good]
        # scale-invariant conditioning check (Jacobi-scaled)
        d = np.sqrt(np.maximum(np.einsum("kii->ki", Ag), 1e-300))
        As = Ag / (d[:, :, None] * d[:, None, :])
        with np.errstate(all="ignore"):
            cond = np.linalg.cond(As)
        ok2 = np.isfinite(cond) & (cond < 1e12)
        idx = np.flatnonzero(good)[ok2]
        if idx.size:
            sol = np.linalg.solve(A[idx], b[idx][:, :, None])[:, :, 0]
            sol[~np.isfinite(sol).all(axis=1)] = 0.0
            th[idx] = sol
    with np.errstate(over="ignore", invalid="ignore"):
        th = th.astype(np.float32 if inst["prec"] == "f32" else np.float64)
    th[~np.isfinite(th)] = 0  # an overflowing latent is useless; any value is exact, 0 is cheapest
    return th


# ---------------------------------------------------------------- residual maps
def residual_streams(rmap, w, p):
    if rmap == "ZINT":
        from .routes import _wrap_sub, _zz_narrow
        return [_zz_narrow(_wrap_sub(w, p))]
    if rmap == "XOR":
        return [xor_fwd(w, p)]
    if rmap == "ZULP":
        return [narrow_unsigned(zulp_fwd(w, p))]
    if rmap == "SULP":
        sb, z = sulp_fwd(w, p)
        return [sb, narrow_unsigned(z)]
    raise ValueError(rmap)


def invert(rmap, streams, p):
    ut = p.dtype
    if rmap == "ZINT":
        from .routes import _unzz, _wrap_add
        return _wrap_add(p, _unzz(streams[0], ut.itemsize))
    if rmap == "XOR":
        return xor_inv(streams[0].astype(ut), p)
    if rmap == "ZULP":
        return zulp_inv(streams[0].astype(ut), p)
    if rmap == "SULP":
        return sulp_inv(streams[0], streams[1].astype(ut), p)
    raise ValueError(rmap)


# ---------------------------------------------------------------- encode / decode one relation arc
class Cache:
    """Per-table cache of float64 parents, seg ids and trig (encoder and decoder)."""

    def __init__(self, cols, n, frames):
        self.cols, self.n, self.frames = cols, n, frames
        self._f64, self._seg, self._trig = {}, {}, {}

    def f64(self, i):
        if i not in self._f64:
            self._f64[i] = self.cols[i].astype(np.float64)
        return self._f64[i]

    def seg(self, spec):
        if spec not in self._seg:
            self._seg[spec] = seg_ids(spec, self.cols, self.n, self.frames)
        return self._seg[spec]

    def unit(self, a, b):
        k = ("u", a, b)
        if k not in self._trig:
            self._trig[k] = K.unit2(self.f64(a), self.f64(b))
        return self._trig[k]

    def trig(self, i):
        if i not in self._trig:
            self._trig[i] = K.sincos(self.f64(i))
        return self._trig[i]


def prediction(inst, cache, theta, dt=None):
    if inst["fam"] == "TL":
        sid, _ = cache.seg(inst["seg"])
        return theta[:, 0][sid]
    P64 = [cache.f64(i) for i in inst["par"]]
    sid, _ = cache.seg(inst["seg"])
    trig = cache.trig(inst["par"][-1]) if inst["fam"] == "T3" else None
    unit = cache.unit(inst["par"][0], inst["par"][1]) if inst["fam"] == "T2" else None
    p64 = predict64(inst, P64, gather(theta, sid), trig, unit)
    dt = cache.cols[inst["tgt"]].dtype if dt is None else dt
    return K.cast_canon(p64, dt)


def fit_lookup(t, sid, nseg):
    """Per-segment mode of the target words (encoder-only); ties -> smallest word."""
    w = words(t)
    o = np.lexsort((w, sid))
    s2, w2 = sid[o], w[o]
    brk = np.ones(len(o), bool)
    brk[1:] = (s2[1:] != s2[:-1]) | (w2[1:] != w2[:-1])
    st = np.flatnonzero(brk)
    cnt = np.diff(np.append(st, len(o)))
    rs, rw = s2[st], w2[st]
    o2 = np.lexsort((rw, -cnt, rs))  # per segment: max count first, then smallest word
    first = np.ones(len(o2), bool)
    first[1:] = rs[o2][1:] != rs[o2][:-1]
    th = np.zeros(nseg, w.dtype)
    th[rs[o2][first]] = rw[o2][first]
    return th.view(t.dtype).reshape(nseg, 1)


def fit(inst, cache):
    if n_latents(inst) == 0:
        return None
    if inst["fam"] == "TL":
        sid, nseg = cache.seg(inst["seg"])
        return fit_lookup(cache.cols[inst["tgt"]], sid, nseg)
    P64 = [cache.f64(i) for i in inst["par"]]
    sid, nseg = cache.seg(inst["seg"])
    partner = inst.get("fit")
    partner64 = cache.f64(partner) if partner is not None else None
    trig = cache.trig(inst["par"][-1]) if inst["fam"] == "T3" else None
    unit = cache.unit(inst["par"][0], inst["par"][1]) if inst["fam"] == "T2" else None
    return fit_theta(inst, P64, cache.f64(inst["tgt"]), sid, nseg, partner64, trig, unit)


def encode_arc(inst, cache, policy, theta=None):
    """Return (program-entry bytes incl. sections, theta). Exact section bytes."""
    if theta is None:
        theta = fit(inst, cache)
    p = prediction(inst, cache, theta)
    w = words(cache.cols[inst["tgt"]])
    out = serialize_inst(inst)
    if theta is not None:
        out += encode_stream(np.ascontiguousarray(theta.T).reshape(-1), policy)
    for s in residual_streams(inst["rmap"], w, words(p)):
        out += encode_stream(s, policy)
    return out, theta


def decode_arc(r: Reader, tgt: int, cache, dt):
    inst = deserialize_inst(r, tgt)
    m = n_latents(inst)
    theta = None
    if m:
        _, nseg = cache.seg(inst["seg"])
        flat = decode_stream(r)
        theta = flat.reshape(m, nseg).T.copy()
    p = words(prediction(inst, cache, theta, dt))
    ns = 2 if inst["rmap"] == "SULP" else 1
    streams = [decode_stream(r) for _ in range(ns)]
    w = invert(inst["rmap"], streams, p)
    return w.view(dt)


def quick_bytes(inst, cache, rmap="ZULP", level=9):
    """Discovery score on a (sample) cache: zstd-9 shuffled residual + latents (no policy search)."""
    theta = fit(inst, cache)
    p = prediction(inst, cache, theta)
    w = words(cache.cols[inst["tgt"]])
    b = sum(zbytes_shuffled(s, level) for s in residual_streams(rmap, w, words(p)))
    if theta is not None:
        b += zbytes_shuffled(np.ascontiguousarray(theta.T).reshape(-1), level)
    return b
