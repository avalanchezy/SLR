"""D11 synthetic planted-relation corpus (PROTOCOL §2 D11; PROTOCOL_CHANGES C6, C7 and the pre-run generator change
C8). Deterministic and generated in memory by this module (no files under data/synthetic/). The seed of a table is
20261203 + its index in ALL_IDS = planted (168), cycles (15), null (24), permuted (42): 249 tables.

Splits (file ids are unique across splits):
  planted  168 = d in {6, 8, 10} float fields x 7 family-levels {T0-none, T1/T2/T3 x global/frame}
           x ULP noise sigma in {0, 2, 16, 256} x outliers in {0, 2%}.
           N = 50,000 rows. Fields: d-1 base floats, the planted target at index d-1, then two discrete uint8 fields
           g (6 levels) and h (40 levels). Frame table of 20-200 rows per frame (about 455 frames).
           The target is computed with the frozen replay kernel (src/slr/kernel.py) from its parents and f32 latents
           at the planted latent level, so the relation is exactly expressible by its family. ULP noise is then added,
           and outliers replace 2% of the target rows by target values taken from other (inlier) rows, i.e. they are
           drawn from the target's own marginal, never at a foreign scale.
           CAVEAT (o2 cells): own-marginal outliers still bias the frozen, non-robust least-squares latent fit by about
           the outlier fraction (a row carrying another row's target has a residual anti-correlated with the
           regressors, so the slope shrinks by ~2%). Measured with oracle_check: median inlier |error| of the fitted
           relation is 0-173 ULP at outliers 0 but ~1e4-3e5 ULP at outliers 2% for the latent families, for every
           sigma. sigma is therefore identifiable only in the o0 cells; the o2 cells test the outlier robustness of
           plain LS. Never read a sigma effect from o2 cells.
  null     24 = one per (d, family, sigma in {0, 16}). The twin is the planted table with outliers 0 and the 'frame'
           level (T0: 'none'). Every column is permuted independently (marginals kept exactly), the frame table kept.
  permuted 42 = every planted table with outliers 0 and sigma in {0, 16}. Field order permuted and names replaced by
           random strings (seeded). PLANTED[fid]['perm'][j] = twin field held at new position j.
  cycles   15 = d in {6, 8, 10} x 5 variants of mutually exactly predictable integer-valued float fields (A8):
           add3  a = b + c                  (a<-(b,c) add, b<-(a,c) sub, c<-(a,b) sub)
           mul3  p = q * r                  (p<-(q,r) mul, q<-(p,r) div, r<-(p,q) div)
           hub   h = a + b = c * e          (two triangles sharing h)
           ring3 x = y + u, y = z * v, z = x - w   (a 3-cycle x<-y<-z<-x is available to a careless planner)
           trap  A = B + C, B = A*p, C = A*q, q = 1 - p, p in {0, 1}, A in [1, 2^20]   (greedy trap)
                 The largest single saving is A <- (B, C), and it closes a cycle with every arc of B and C, which
                 all read A. Greedy (largest saving first, cycle check) takes it and keeps B and C as roots; the
                 exact planner keeps A and one of p, q as roots and codes B, C (from A and p/q or each other) and the
                 other indicator, which saves more because the half-zero columns B and C cost more as roots than A
                 and p together (frozen root coder: +6.3 KB for greedy on every d, 4.8% of the group's root bytes;
                 smoke encode of cyc_d6_trap: slr-pco / greedy = 0.982).
           All values are integers below 2^24 in magnitude (and divisors are nonzero where a listed div arc needs it;
           the kernel maps a nonfinite prediction to +0, which makes A/p, A/q, A/B and A/C exact as well), so every
           listed arc is exact in IEEE binary32/binary64. In add3 and mul3 any arc blocks the other two, so greedy is
           optimal by construction; in hub and ring3 greedy equals exact on these tables' root bytes (checked in
           tests/test_synthetic.py); only 'trap' separates the planners.

PLANTED[fid] holds the ground truth: split, d, F, family, op, par (kernel order), parents (sorted set), level, seg,
target, sigma, outliers, n, names, twin, perm (permuted), variant/relations/group/max_rel/greedy_trap (cycles).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from slr import kernel as K  # noqa: E402
from slr.codec import Table  # noqa: E402
from slr.relations import gather  # noqa: E402

SEED0 = 20261203
N = 50000
DS = (6, 8, 10)
FAMLEVELS = (("T0", "none"), ("T1", "global"), ("T1", "frame"), ("T2", "global"), ("T2", "frame"),
             ("T3", "global"), ("T3", "frame"))
SIGMAS = (0, 2, 16, 256)
OUTLIERS = (0, 2)            # percent of target rows
NULL_SIGMAS = (0, 16)
PERM_SIGMAS = (0, 16)
CYCLE_VARIANTS = ("add3", "mul3", "hub", "ring3", "trap")
FRAME_MIN, FRAME_MAX = 20, 200
N_G, N_H = 6, 40

# planted structure per family, in kernel parent order (indices of the unpermuted table)
FAMILY = {
    "T0": dict(op="muldiv", par=(0, 1, 2), m=0, swap=[[0, 1], [2]]),   # t = (x0*x1)/x2 ; numerators commute
    "T1": dict(op="aff", par=(0, 1), m=3, swap=[[0, 1]]),              # t = (th0 + th1*x0) + th2*x1
    "T2": dict(op="proj", par=(0, 1, 2, 3), m=2, swap=[[0], [1], [2], [3]]),  # t = ((v.u) + (th.u))*u1, u=(x0,x1)/|.|
    "T3": dict(op="polar", par=(0, 1), m=3, swap=[[0], [1]]),          # t = (th0 + th1*rho*C) + th2*rho*S, rho=x0=|.|
}

CYCLES = {
    # variant: (group fields, max relation-coded fields in an acyclic plan, [(target, op, par)])
    "add3": ((0, 1, 2), 1, [(0, "add", (1, 2)), (1, "sub", (0, 2)), (2, "sub", (0, 1))]),
    "mul3": ((0, 1, 2), 1, [(0, "mul", (1, 2)), (1, "div", (0, 2)), (2, "div", (0, 1))]),
    "hub": ((0, 1, 2, 3, 4), 2, [(0, "add", (1, 2)), (1, "sub", (0, 2)), (2, "sub", (0, 1)),
                                 (0, "mul", (3, 4)), (3, "div", (0, 4)), (4, "div", (0, 3))]),
    "ring3": ((0, 1, 2, 3, 4, 5), 3, [(0, "add", (1, 3)), (1, "mul", (2, 4)), (2, "sub", (0, 5)),
                                      (3, "sub", (0, 1)), (1, "sub", (0, 3)), (2, "div", (1, 4)),
                                      (4, "div", (1, 2)), (0, "add", (2, 5)), (5, "sub", (0, 2))]),
    # A=0, B=1, C=2, p=3, q=4. T0 arcs only; discovery also finds the T1 affine q <- p and p <- q (global latents).
    "trap": ((0, 1, 2, 3, 4), 3, [(0, "add", (1, 2)), (1, "sub", (0, 2)), (2, "sub", (0, 1)),
                                  (1, "mul", (0, 3)), (2, "mul", (0, 4)), (1, "div", (0, 3)), (2, "div", (0, 4)),
                                  (3, "div", (1, 0)), (3, "div", (0, 1)), (4, "div", (2, 0)), (4, "div", (0, 2))]),
}
GREEDY_TRAPS = ("trap",)


# ------------------------------------------------------------------------------------------------ ids and seeds
def planted_id(d, fam, lvl, s, o):
    return f"d{d}_{fam}-{lvl}_s{s}_o{o}"


def _twin_level(fam):
    return "none" if fam == "T0" else "frame"


def _planted_ids():
    return [planted_id(d, fam, lvl, s, o) for d in DS for fam, lvl in FAMLEVELS for s in SIGMAS for o in OUTLIERS]


def _cycle_ids():
    return [f"cyc_d{d}_{v}" for d in DS for v in CYCLE_VARIANTS]


def _null_ids():
    return [f"null_d{d}_{fam}_s{s}" for d in DS for fam in ("T0", "T1", "T2", "T3") for s in NULL_SIGMAS]


def _perm_ids():
    return [f"perm_d{d}_{fam}-{lvl}_s{s}" for d in DS for fam, lvl in FAMLEVELS for s in PERM_SIGMAS]


SPLITS = {"planted": _planted_ids(), "null": _null_ids(), "permuted": _perm_ids(), "cycles": _cycle_ids()}
ALL_IDS = SPLITS["planted"] + SPLITS["cycles"] + SPLITS["null"] + SPLITS["permuted"]
_INDEX = {f: i for i, f in enumerate(ALL_IDS)}
assert len(_INDEX) == len(ALL_IDS) == 168 + 15 + 24 + 42


def seed(fid):
    return SEED0 + _INDEX[fid]


def split_of(fid):
    for s, L in SPLITS.items():
        if fid in L:
            return s
    raise KeyError(fid)


def files(split):
    if split not in SPLITS:
        raise ValueError(f"synthetic split {split!r}; one of {sorted(SPLITS)}")
    return list(SPLITS[split])


def _parse_planted(fid):
    d, fl, s, o = fid.split("_")
    fam, lvl = fl.split("-")
    return int(d[1:]), fam, lvl, int(s[1:]), int(o[1:])


def null_twin(fid):
    _, d, fam, s = fid.split("_")
    return planted_id(int(d[1:]), fam, _twin_level(fam), int(s[1:]), 0)


def perm_twin(fid):
    return fid[len("perm_"):] + "_o0"


# ------------------------------------------------------------------------------------------------ generator parts
def _frames(rng):
    """Frame lengths in [20, 200] summing exactly to N."""
    lens = rng.integers(FRAME_MIN, FRAME_MAX + 1, size=N // FRAME_MIN)
    cs = np.cumsum(lens)
    k = int(np.searchsorted(cs, N - FRAME_MIN, side="right"))
    lens = [int(x) for x in lens[:k]]
    rem = N - sum(lens)                     # 20 <= rem < 220
    lens += [rem - 100, 100] if rem > FRAME_MAX else [rem]
    fr = np.asarray(lens, np.uint16)
    assert fr.sum() == N and fr.min() >= FRAME_MIN and fr.max() <= FRAME_MAX
    return fr


def _base(rng, k):
    """k base float fields: even j = decimal lattice (10^-(1 + j%3) steps), odd j = true floats N(0, 10 + j)."""
    cols = []
    for j in range(k):
        if j % 2 == 0:
            cols.append((rng.integers(-5000, 5000, N) / 10 ** (1 + j % 3)).astype(np.float32))
        else:
            cols.append(rng.normal(0, 10 + j, N).astype(np.float32))
    return cols


def _discrete(rng):
    g = rng.integers(0, N_G, N).astype(np.uint8)
    h = rng.integers(0, N_H, N).astype(np.uint8)
    return g, h


def _noise_ulp(t32, sigma, rng):
    """Shift every word by rint(N(0, sigma)) steps of the ordered float key (ULP noise)."""
    if sigma == 0:
        return t32.copy()
    k = t32.view(np.int32).astype(np.int64)
    k = np.where(k < 0, -1 - (k & 0x7FFFFFFF), k)
    k = k + np.rint(rng.normal(0, sigma, t32.size)).astype(np.int64)
    k = np.clip(k, -2**31, 2**31 - 1)
    w = np.where(k < 0, (-1 - k) | 0x80000000, k).astype(np.uint32)
    return w.view(np.float32)


def _theta(rng, nseg, m):
    """f32 latents with magnitude in [0.5, 3] and random sign (no degenerate coefficients)."""
    mag = rng.uniform(0.5, 3.0, (nseg, m))
    sgn = np.where(rng.random((nseg, m)) < 0.5, -1.0, 1.0)
    return (mag * sgn).astype(np.float32)


def _seg_ids(level, frames):
    if level == "global":
        return np.zeros(N, np.int64), 1
    if level == "frame":
        return np.repeat(np.arange(len(frames), dtype=np.int64), frames.astype(np.int64)), int(len(frames))
    raise ValueError(level)


def predict_planted(fam, par_cols, theta, sid):
    """Planted target (binary32) from parent columns, f32 latents and segment ids, via the frozen kernel."""
    op = FAMILY[fam]["op"]
    P64 = [c.astype(np.float64) for c in par_cols]
    if fam == "T0":
        t64 = K.t0(op, P64)
    else:
        th = gather(theta, sid)
        t64 = K.t1(P64, th) if fam == "T1" else K.t2(P64, th) if fam == "T2" else K.t3(op, P64, th)
    return K.cast_canon(t64, np.float32)


def _make_planted(fid):
    d, fam, lvl, sigma, opct = _parse_planted(fid)
    rng = np.random.default_rng(seed(fid))
    frames = _frames(rng)
    g, h = _discrete(rng)
    cols = _base(rng, d - 1)
    if fam == "T3":
        cols[0] = np.abs(cols[0])                                   # rho = |x0| is itself a field (C7)
        cols[1] = rng.uniform(-1.5, 1.5, N).astype(np.float32)      # bounded angle field phi
    spec = FAMILY[fam]
    theta, sid = None, None
    if fam != "T0":
        sid, nseg = _seg_ids(lvl, frames)
        theta = _theta(rng, nseg, spec["m"])
    clean = predict_planted(fam, [cols[i] for i in spec["par"]], theta, sid)
    t = _noise_ulp(clean, sigma, rng)
    rows = np.zeros(0, np.int64)
    if opct:
        k = int(round(opct / 100 * N))
        rows = np.sort(rng.choice(N, k, replace=False))
        inl = np.setdiff1d(np.arange(N), rows)
        t[rows] = t[rng.choice(inl, k)]                             # values of the inlier target at other rows
    cols.append(t)
    allc = cols + [g, h]
    names = [f"x{j}" for j in range(len(allc))]
    truth = dict(theta=theta, sid=sid, clean=clean, outlier_rows=rows)
    return Table([np.ascontiguousarray(x) for x in allc], names, frames), truth


def _make_cycle(fid):
    _, dd, v = fid.split("_")
    d = int(dd[1:])
    rng = np.random.default_rng(seed(fid))
    frames = _frames(rng)
    g, h = _discrete(rng)
    cols = _base(rng, d)

    def ints(lo, hi):
        return rng.integers(lo, hi + 1, N).astype(np.float64)

    def nonzero(lo, hi):
        x = ints(lo, hi)
        x[x == 0] = 1.0
        return x

    if v == "add3":
        b, c = ints(-2**20, 2**20), ints(-2**12, 2**12)
        vals = [b + c, b, c]
    elif v == "mul3":
        q, r = nonzero(-2000, 2000), nonzero(-2000, 2000)
        vals = [q * r, q, r]
    elif v == "hub":
        c, e = nonzero(-100, 100), nonzero(-100, 100)
        hh = c * e
        a = ints(-2**20, 2**20)
        vals = [hh, a, hh - a, c, e]
    elif v == "ring3":
        z, vv = nonzero(-2**10, 2**10), nonzero(-64, 64)
        y = z * vv
        u = ints(-2**16, 2**16)
        x = y + u
        vals = [x, y, z, u, vv, x - z]
    elif v == "trap":
        a = ints(1, 2**20)                  # positive: every zero below is +0, so sub/div arcs are exact word for word
        p = (rng.random(N) < 0.5).astype(np.float64)
        q = 1.0 - p
        vals = [a, a * p, a * q, p, q]
    else:
        raise ValueError(v)
    for i, val in enumerate(vals):
        assert np.abs(val).max() < 2**24
        cols[i] = val.astype(np.float32)
    allc = cols + [g, h]
    names = [f"x{j}" for j in range(len(allc))]
    return Table([np.ascontiguousarray(x) for x in allc], names, frames), {}


def _perm_spec(fid):
    """(perm, names) of a permuted table: new position j holds twin field perm[j]; names are random 8-char strings."""
    d = _parse_planted(perm_twin(fid))[0]
    F = d + 2
    rng = np.random.default_rng(seed(fid))
    perm = [int(x) for x in rng.permutation(F)]
    alpha = np.array(list("abcdefghijklmnopqrstuvwxyz0123456789"))
    names = []
    while len(names) < F:
        s = "".join(alpha[rng.integers(0, alpha.size, 8)])
        if s not in names and not s.startswith("x"):
            names.append(s)
    return perm, names


def make(fid, truth=False):
    """Return the Table of a file id (any split); with truth=True also the generator's ground truth dict."""
    sp = split_of(fid)
    if sp == "planted":
        tab, tr = _make_planted(fid)
    elif sp == "cycles":
        tab, tr = _make_cycle(fid)
    elif sp == "null":
        base, _ = _make_planted(null_twin(fid))
        rng = np.random.default_rng(seed(fid))
        cols = [np.ascontiguousarray(c[rng.permutation(N)]) for c in base.cols]
        tab, tr = Table(cols, list(base.names), base.frames), {}
    else:  # permuted
        base, tr0 = _make_planted(perm_twin(fid))
        perm, names = _perm_spec(fid)
        tab = Table([base.cols[k] for k in perm], names, base.frames)
        tr = dict(tr0, perm=perm)
    return (tab, tr) if truth else tab


def load(split, fid):
    if fid not in SPLITS.get(split, ()):
        raise KeyError(f"{fid} is not in synthetic split {split!r}")
    return make(fid)


# ------------------------------------------------------------------------------------------------ ground truth
def _planted_meta(fid):
    d, fam, lvl, sigma, opct = _parse_planted(fid)
    spec = FAMILY[fam]
    return dict(split="planted", d=d, F=d + 2, n=N, family=fam, op=spec["op"], par=list(spec["par"]),
                parents=sorted(spec["par"]), swap=spec["swap"], level=lvl, seg=[lvl], target=d - 1,
                discrete=[d, d + 1], sigma=sigma, outliers=opct / 100, names=[f"x{j}" for j in range(d + 2)],
                twin=None, seed=seed(fid))


def _build_planted_meta():
    P = {}
    for fid in SPLITS["planted"]:
        P[fid] = _planted_meta(fid)
    for fid in SPLITS["null"]:
        tw = null_twin(fid)
        m = P[tw]
        P[fid] = dict(split="null", d=m["d"], F=m["F"], n=N, family=m["family"], twin_family=m["family"],
                      level=m["level"], sigma=m["sigma"], outliers=0.0, target=None, parents=[], par=[],
                      names=m["names"], twin=tw, seed=seed(fid), null=True)
    for fid in SPLITS["permuted"]:
        tw = perm_twin(fid)
        m = P[tw]
        perm, names = _perm_spec(fid)
        inv = {old: new for new, old in enumerate(perm)}
        P[fid] = dict(m, split="permuted", twin=tw, perm=perm, names=names, seed=seed(fid),
                      target=inv[m["target"]], par=[inv[p] for p in m["par"]],
                      parents=sorted(inv[p] for p in m["par"]), discrete=[inv[x] for x in m["discrete"]])
    for fid in SPLITS["cycles"]:
        _, dd, v = fid.split("_")
        d = int(dd[1:])
        grp, mx, rels = CYCLES[v]
        P[fid] = dict(split="cycles", d=d, F=d + 2, n=N, family="T0", variant=v, group=list(grp), max_rel=mx,
                      relations=[dict(target=t, op=op, par=list(par), parents=sorted(par)) for t, op, par in rels],
                      greedy_trap=(v in GREEDY_TRAPS), target=None, names=[f"x{j}" for j in range(d + 2)], twin=None,
                      seed=seed(fid))
    return P


PLANTED = _build_planted_meta()


def role_match(meta, inst_par):
    """True if a reported parent tuple equals the planted kernel-order tuple up to commuting positions."""
    par = list(meta["par"])
    inst_par = [int(p) for p in inst_par]
    if len(par) != len(inst_par):
        return False
    for grp in meta["swap"]:
        if sorted(par[i] for i in grp) != sorted(inst_par[i] for i in grp):
            return False
    return True


def ulp_dist(a, b):
    """|ordered-key difference| between two binary32 arrays (ULP steps; +0/-0 are one step apart)."""
    from slr.wordmaps import key, words
    ka = key(words(np.asarray(a, np.float32))).view(np.int32).astype(np.int64)
    kb = key(words(np.asarray(b, np.float32))).view(np.int32).astype(np.int64)
    return np.abs(ka - kb)


def oracle_check(fid):
    """Expressibility check against the frozen code (read-only use of src/slr):
    parents are float fields; the planted structure is enumerated by discover.structures; the planted latent level is a
    segmentation candidate; the kernel replay with the true f32 latents reproduces the clean target on every row; and
    the frozen least-squares fit at the planted level reproduces the target words on the inlier rows (rate), with the
    median / 90th-percentile inlier |error| of that fit in ULP (the o2 bias diagnostic, see the module docstring)."""
    from slr import discover as D
    from slr import relations as R
    from slr.wordmaps import words
    tab, tr = make(fid, truth=True)
    m = PLANTED[fid]
    if m["split"] not in ("planted", "permuted"):
        raise ValueError("oracle_check covers planted and permuted tables; cycles: see tests/test_synthetic.py")
    cfg = dict(D.DEFAULT)
    floats, discrete, runkeys, groupable, ints = D.field_types(tab, cfg)
    full = R.Cache(tab.cols, tab.n, tab.frames)
    segs, nat = D.seg_candidates(tab, full, cfg, discrete, runkeys)
    angle_like = [f for f in floats if np.isfinite(tab.cols[f]).mean() > 0.9
                  and np.abs(tab.cols[f][np.isfinite(tab.cols[f])]).max() <= cfg["angle_bound"]]
    t = m["target"]
    enum = [par for op, par in D.structures(m["family"], t, floats, cfg, angle_like)
            if op == m["op"] and role_match(m, par)]
    seg = tuple(m["seg"])
    inst = dict(fam=m["family"], op=m["op"], tgt=t, par=tuple(m["par"]), seg=seg, rmap="ZULP", prec="f32")
    pred = R.prediction(inst, full, tr["theta"]) if m["family"] != "T0" else R.prediction(inst, full, None)
    true_rows = float(np.mean(words(pred) == words(tr["clean"])))
    inl = np.ones(N, bool)
    inl[tr["outlier_rows"]] = False
    final_rows = float(np.mean(words(pred)[inl] == words(tab.cols[t])[inl]))
    ls_rows = ls_med = ls_p90 = None
    if m["family"] != "T0":
        th = R.fit(inst, full)
        pls = R.prediction(inst, full, th)
        ls_rows = float(np.mean(words(pls)[inl] == words(tab.cols[t])[inl]))
        e = ulp_dist(pls, tab.cols[t])[inl]
        ls_med, ls_p90 = float(np.median(e)), float(np.percentile(e, 90))
    return dict(file=fid, parents_float=all(p in floats for p in m["par"]), target_float=t in floats,
                enumerated=bool(enum), seg_candidate=(seg == ("none",) or seg in segs), natural=list(nat),
                angle_like=angle_like, phi_angle_like=(m["family"] != "T3" or m["par"][1] in angle_like),
                exact_rows_true_theta=true_rows, inlier_rows_equal_final=final_rows, ls_exact_inlier_rows=ls_rows,
                ls_inlier_median_ulp=ls_med, ls_inlier_p90_ulp=ls_p90)


if __name__ == "__main__":
    for sp, L in SPLITS.items():
        print(sp, len(L), L[:3])
