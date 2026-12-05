"""Portable replay kernel (DESIGN 2.2.3, Lemma 1).

Allowed operations: elementwise binary64 + - * / sqrt, max, int<->float conversion and rint
(roundToIntegral, ties-to-even), all through numpy elementwise ufuncs in a fixed, serialized
order. No libm, no BLAS, no reductions, no FMA. Every template program is a straight-line
sequence written out below; the encoder evaluates predictions only through this module.
"""
from __future__ import annotations

import numpy as np

F64 = np.float64

# Cody-Waite pi/2 split (fdlibm constants; PIO2_1 has 33 significant bits, so k*PIO2_1 is exact for |k| < 2^20)
INVPIO2 = F64(6.36619772367581382433e-01)
PIO2_1 = F64(1.57079632673412561417e+00)
PIO2_2 = F64(6.07710050630396597660e-11)
PIO2_3 = F64(2.02226624871116645580e-21)
# fdlibm __kernel_sin / __kernel_cos minimax coefficients (Horner order fixed below)
S1, S2, S3, S4, S5, S6 = (F64(-1.66666666666666324348e-01), F64(8.33333333332248946124e-03),
                          F64(-1.98412698298579493134e-04), F64(2.75573137070700676789e-06),
                          F64(-2.50507602534068634195e-08), F64(1.58969099521155010221e-10))
C1, C2, C3, C4, C5, C6 = (F64(4.16666666666666019037e-02), F64(-1.38888888888741095749e-03),
                          F64(2.48015872894767294178e-05), F64(-2.75573143513906633035e-07),
                          F64(2.08757232129817482790e-09), F64(-1.13596475577881948265e-11))
HALF = F64(0.5)
ONE = F64(1.0)
ZERO = F64(0.0)


def _reduce(x):
    k = np.rint(x * INVPIO2)
    r = x - k * PIO2_1
    r = r - k * PIO2_2
    r = r - k * PIO2_3
    with np.errstate(invalid="ignore"):
        q = np.where(np.isfinite(k), k, ZERO).astype(np.int64) & 3
    return r, q


def _ksin(r):
    z = r * r
    p = S6
    p = S5 + z * p
    p = S4 + z * p
    p = S3 + z * p
    p = S2 + z * p
    p = S1 + z * p
    return r + (r * z) * p


def _kcos(r):
    z = r * r
    p = C6
    p = C5 + z * p
    p = C4 + z * p
    p = C3 + z * p
    p = C2 + z * p
    p = C1 + z * p
    return ONE + z * ((-HALF) + z * p)


def sincos(x):
    """Deterministic (S(x), C(x)) using only + and * after rint reduction."""
    x = np.asarray(x, F64)
    with np.errstate(all="ignore"):
        r, q = _reduce(x)
        s, c = _ksin(r), _kcos(r)
    sn = np.select([q == 0, q == 1, q == 2], [s, c, -s], -c)
    cs = np.select([q == 0, q == 1, q == 2], [c, -s, -c], s)
    return sn, cs


def cast_canon(p64: np.ndarray, dt) -> np.ndarray:
    """Cast binary64 prediction to the target float type; nonfinite -> +0 (DESIGN 2.2.3)."""
    with np.errstate(all="ignore"):
        p = p64.astype(dt)
    bad = ~np.isfinite(p)
    if bad.any():
        p[bad] = 0
    return p


# ------------------------------------------------------------------ template programs
# Each function takes parents as float64 arrays (exact widening) and theta as a list of
# per-row float64 arrays (gathered from transmitted latents); it returns the float64 prediction.

def t0(op, P):
    with np.errstate(all="ignore"):
        if op == "copy":
            return P[0].copy()
        if op == "add":
            return P[0] + P[1]
        if op == "sub":
            return P[0] - P[1]
        if op == "mul":
            return P[0] * P[1]
        if op == "div":
            return P[0] / P[1]
        if op == "muldiv":
            return (P[0] * P[1]) / P[2]
        if op == "neg":
            return -P[0]
        if op == "sum3":
            return (P[0] + P[1]) + P[2]
        if op == "unit3":
            t = ONE - P[0] * P[0]
            t = t - P[1] * P[1]
            t = t - P[2] * P[2]
            return np.sqrt(np.maximum(t, ZERO))
    raise ValueError(op)


def t1(P, th):
    """Affine: (th0 + th1*p1) + th2*p2."""
    with np.errstate(all="ignore"):
        s = th[0] + th[1] * P[0]
        if len(P) > 1:
            s = s + th[2] * P[1]
    return s


def unit2(d1, d2):
    with np.errstate(all="ignore"):
        n = np.sqrt(d1 * d1 + d2 * d2)
        return d1 / n, d2 / n


def t2(P, th, unit=None):
    """Latent-translated projection: P = (d1, d2[, v1, v2]); s = (v.u) + (th.u); p = s*u1."""
    u1, u2 = unit2(P[0], P[1]) if unit is None else unit
    with np.errstate(all="ignore"):
        s = th[0] * u1 + th[1] * u2
        if len(P) == 4:
            s = (P[2] * u1 + P[3] * u2) + s
        return s * u1


def t3(kind, P, th, trig=None):
    """kind 'polar': P=(rho, phi): (th0 + th1*(rho*C)) + th2*(rho*S)
       kind 'scalar': P=(g, phi): g + (th0*C + th1*S)
       kind 'harm':  P=(phi,):   (th0 + th1*C) + th2*S"""
    if trig is None:
        sn, cs = sincos(P[-1])
    else:
        sn, cs = trig
    with np.errstate(all="ignore"):
        if kind == "polar":
            return (th[0] + th[1] * (P[0] * cs)) + th[2] * (P[0] * sn)
        if kind == "scalar":
            return P[0] + (th[0] * cs + th[1] * sn)
        if kind == "harm":
            return (th[0] + th[1] * cs) + th[2] * sn
    raise ValueError(kind)
