"""Anonymous, deterministic relation discovery (DESIGN 2.2.5). Field names are never read.

Stage A  structures (family, target, parents) scored on a small sample with two latent levels
Stage B  latent level search for the kept structures, on a larger sample
Stage C  exact full-data arc bytes for survivors (residual map and encoder fit mode chosen by bytes)
"""
from __future__ import annotations

import itertools
import time

import numpy as np

from . import relations as R
from .backends import Policy
from .routes import best_root
from .wordmaps import words

DEFAULT = dict(
    sampleA=16384, sampleB=65536, blocks=16, keepA=4, keepB=3, margin=0.98,
    min_run=4.0, max_groups=256, seg_max_frac=0.25, natural_min_len=16,
    max_lookup=4096, keepTL=8,
    t0_ops=("copy", "add", "sub", "mul", "div", "muldiv", "sum3", "unit3"),
    families=("T0", "T1", "T2", "T3", "TL"), rmaps=("XOR", "ZULP", "SULP"), t2_partner=True,
    angle_bound=6.2832 + 0.01, block=1024, levelA=3,
)


def sample_index(n, size, blocks):
    if n <= size:
        return np.arange(n, dtype=np.int64)
    bl = size // blocks
    starts = np.linspace(0, n - bl, blocks).astype(np.int64)
    return np.concatenate([np.arange(s, s + bl, dtype=np.int64) for s in starts])


class SampleCache(R.Cache):
    """Cache over sampled rows; segment ids come from the full table, sliced and relabelled."""

    def __init__(self, full: R.Cache, idx):
        cols = [c[idx] for c in full.cols]
        super().__init__(cols, len(idx), None)
        self.full, self.idx = full, idx

    def seg(self, spec):
        if spec not in self._seg:
            sid, nseg = self.full.seg(spec)
            if sid is None:
                self._seg[spec] = (None, 0)
            else:
                u, inv = np.unique(sid[self.idx], return_inverse=True)
                self._seg[spec] = (inv.astype(np.int64), int(len(u)))
        return self._seg[spec]


def canonical_rank(table):
    """Name- and position-free field order: by dtype, then by a hash of the column words (H4)."""
    import hashlib
    keys = []
    for i, c in enumerate(table.cols):
        w = words(c)
        h = hashlib.sha256(np.ascontiguousarray(w[:: max(1, w.size // 65536)]).tobytes()).hexdigest()
        keys.append((c.dtype.str, h, i))
    order = sorted(range(table.F), key=lambda i: keys[i])
    return {f: r for r, f in enumerate(order)}


def field_types(table, cfg):
    n = table.n
    floats, discrete, runkeys, groupable, ints = [], [], [], [], []
    for i, c in enumerate(table.cols):
        w = words(c)
        if n == 0 or np.all(w == w[0]):
            continue
        if c.dtype.kind == "f":
            if np.isfinite(c).any():
                floats.append(i)
            if np.unique(w[:: max(1, n // 200000)]).size <= cfg["max_groups"]:
                if 2 <= np.unique(w).size <= cfg["max_groups"]:
                    groupable.append(i)
        else:
            ints.append(i)
            nu = np.unique(w[:: max(1, n // 200000)]).size
            if nu <= cfg["max_groups"]:
                nu = np.unique(w).size
                if 2 <= nu <= cfg["max_groups"]:
                    discrete.append(i)
                    groupable.append(i)
            runs = 1 + int(np.count_nonzero(w[1:] != w[:-1]))
            if n / runs >= cfg["min_run"]:
                runkeys.append(i)
    rk = canonical_rank(table)
    cs = lambda L: sorted(L, key=lambda f: rk[f])
    return cs(floats), cs(discrete), cs(runkeys), cs(groupable), cs(ints)


def seg_candidates(table, full: R.Cache, cfg, discrete, runkeys):
    n = table.n
    S = [("global",)]
    if table.frames is not None:
        S.append(("frame",))
    S.append(("block", cfg["block"]))
    for f in runkeys:
        S.append(("run", f))
    for a, b in itertools.combinations(runkeys, 2):
        S.append(("run", a, b))
    for f in discrete:
        S.append(("group", f))
    out = []
    seen = set()
    for s in S:
        sid, nseg = full.seg(s)
        if nseg > max(1, cfg["seg_max_frac"] * n):
            continue
        sig = (nseg, hash(sid[:: max(1, n // 4096)].tobytes()))
        if s[0] != "global" and sig in seen:  # identical partition already listed (e.g. run(a,b)==run(a))
            continue
        seen.add(sig)
        out.append((s, nseg))
    natural = [s for s, k in out if s[0] != "global" and n / max(k, 1) >= cfg["natural_min_len"]]
    # finest natural segmentation (most segments)
    nat = max(natural, key=lambda s: dict(out)[s]) if natural else ("global",)
    return [s for s, _ in out], nat


def structures(fam, tgt, floats, cfg, angle_like):
    others = [f for f in floats if f != tgt]
    if fam == "T0":
        ops = cfg["t0_ops"]
        for a in others:
            if "copy" in ops:
                yield ("copy", (a,))
        for a, b in itertools.combinations(others, 2):
            if "add" in ops:
                yield ("add", (a, b))
            if "mul" in ops:
                yield ("mul", (a, b))
        for a, b in itertools.permutations(others, 2):
            if "sub" in ops:
                yield ("sub", (a, b))
            if "div" in ops:
                yield ("div", (a, b))
        for a, b in itertools.combinations(others, 2):
            for c in others:
                if c not in (a, b) and "muldiv" in ops:
                    yield ("muldiv", (a, b, c))
        for a, b, c in itertools.combinations(others, 3):
            if "sum3" in ops:
                yield ("sum3", (a, b, c))
            if "unit3" in ops:
                yield ("unit3", (a, b, c))
    elif fam == "T1":
        for a in others:
            yield ("aff", (a,))
        for a, b in itertools.combinations(others, 2):
            yield ("aff", (a, b))
    elif fam == "T2":
        for d1, d2 in itertools.permutations(others, 2):
            yield ("proj", (d1, d2))
            rest = [f for f in others if f not in (d1, d2)]
            for v1, v2 in itertools.permutations(rest, 2):
                yield ("proj", (d1, d2, v1, v2))
    elif fam == "T3":
        for phi in angle_like:
            if phi == tgt:
                continue
            yield ("harm", (phi,))
            for rho in others:
                if rho != phi:
                    yield ("polar", (rho, phi))
                    yield ("scalar", (rho, phi))


def discover(table, policy: Policy, cfg=None, log=None):
    cfg = {**DEFAULT, **(cfg or {})}
    t0 = time.time()
    n = table.n
    full = R.Cache(table.cols, n, table.frames)
    floats, discrete, runkeys, groupable, ints = field_types(table, cfg)
    rk = canonical_rank(table)

    def segkey(s):
        return (s[0],) + tuple(rk[x] if s[0] in ("run", "group", "groupn") else x for x in s[1:])
    segs, nat = seg_candidates(table, full, cfg, discrete, runkeys)
    zpol = Policy("zstd")
    idxA = sample_index(n, cfg["sampleA"], cfg["blocks"])
    idxB = sample_index(n, cfg["sampleB"], cfg["blocks"])
    cA, cB = SampleCache(full, idxA), SampleCache(full, idxB)
    angle_like = []
    for f in floats:
        c = cB.cols[f]
        fin = np.isfinite(c)
        if fin.mean() > 0.9 and np.abs(c[fin]).max() <= cfg["angle_bound"]:
            angle_like.append(f)
    stats = dict(floats=floats, discrete=discrete, runkeys=runkeys, groupable=groupable, ints=ints, segs=[list(s) for s in segs], natural=list(nat),
                 angle_like=angle_like, evalA=0, evalB=0, evalC=0)
    # root bytes on sample B (zstd policy) for the acceptance margin
    from .codec import Ctx
    ctxB = Ctx(len(idxB), None, zpol)
    rootB = {}
    for t in floats:
        rb = best_root(cB.cols[t], ctxB, allowed=["RAW", "CONST", "LAT", "LATD", "PREV"])
        rootB[t] = len(rb[1]) if rb else cB.cols[t].nbytes
    survivors = {}
    for t in floats:
        # ---- stage A
        kept = []
        for fam in cfg["families"]:
            scored = []
            for op, par in structures(fam, t, floats, cfg, angle_like):
                base = dict(fam=fam, op=op, tgt=t, par=par, rmap="ZULP", prec="f32")
                levels = [("none",)] if fam == "T0" else ([("global",), nat] if nat != ("global",) else [("global",)])
                best = None
                for s in levels:
                    inst = {**base, "seg": s}
                    try:
                        b = R.quick_bytes(inst, cA, level=cfg["levelA"])
                    except Exception:
                        continue
                    stats["evalA"] += 1
                    if best is None or b < best:
                        best = b
                if best is not None:
                    scored.append((best, op, par))
            scored.sort(key=lambda z: (z[0], z[1], tuple(rk[p] for p in z[2])))
            kept += [(fam, op, par) for _, op, par in scored[:cfg["keepA"]]]
        # ---- stage B
        candB = []
        for fam, op, par in kept:
            levels = [("none",)] if fam == "T0" else segs
            for s in levels:
                inst = dict(fam=fam, op=op, tgt=t, par=par, rmap="ZULP", prec="f32", seg=s)
                try:
                    b = R.quick_bytes(inst, cB)
                except Exception:
                    continue
                stats["evalB"] += 1
                candB.append((b, inst))
        candB.sort(key=lambda z: (z[0], z[1]["fam"], z[1]["op"], tuple(rk[p] for p in z[1]["par"]), segkey(z[1]["seg"])))
        good = [inst for b, inst in candB if b <= cfg["margin"] * rootB[t]]
        # keep top-k distinct structures
        out, seen = [], set()
        for inst in good:
            k = (inst["fam"], inst["op"], inst["par"])
            if k in seen:
                continue
            seen.add(k)
            out.append(inst)
            if len(out) >= cfg["keepB"]:
                break
        survivors[t] = out
    # ---- integer targets: TL lookup per group of one or two groupable fields
    if "TL" in cfg["families"]:
        gsegs = [("group", g) for g in groupable]
        for a, b in itertools.combinations(groupable, 2):
            sp = ("groupn", a, b)
            if full.seg(sp)[1] <= cfg["max_lookup"]:
                gsegs.append(sp)
        stats["lookup_segs"] = len(gsegs)
        for t in ints:
            if t not in [f for f in range(table.F)] or np.all(words(table.cols[t]) == words(table.cols[t])[0]):
                continue
            rb = best_root(cB.cols[t], ctxB, allowed=["RAW", "CONST", "IFOR", "IDELTA"])
            root_t = len(rb[1]) if rb else cB.cols[t].nbytes
            cand = []
            for sp in gsegs:
                if t in sp[1:]:
                    continue
                inst = dict(fam="TL", op="lookup", tgt=t, par=(), seg=sp, rmap="ZINT", prec="native")
                b = R.quick_bytes(inst, cB, rmap="ZINT")
                stats["evalB"] += 1
                cand.append((b, inst))
            cand.sort(key=lambda z: (z[0], segkey(z[1]["seg"])))
            survivors[t] = [inst for b, inst in cand if b <= cfg["margin"] * root_t][: cfg["keepTL"]]
    # ---- stage C: exact full-data arcs
    arcs = {}
    for t, insts in survivors.items():
        arcs[t] = []
        for inst in insts:
            best = None
            partners = [None]
            if inst["fam"] == "T2" and cfg["t2_partner"]:
                partners += [f for f in floats if f != t and f not in inst["par"]]
            for pt in partners:
                variant = {**inst, "fit": pt}
                theta = R.fit(variant, full)
                for rm in (cfg["rmaps"] if inst["fam"] != "TL" else ("ZINT", "XOR")):
                    v2 = {**variant, "rmap": rm}
                    arc, _ = R.encode_arc(v2, full, policy, theta=theta)
                    stats["evalC"] += 1
                    if best is None or len(arc) < len(best[1]):
                        best = (v2, arc)
            arcs[t].append(best)
    stats["seconds"] = round(time.time() - t0, 2)
    if log:
        log(stats)
    return arcs, stats
