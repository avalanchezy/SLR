"""H4(i) (PROTOCOL 6) and the A6 'name shuffling' arm: anonymous discovery with shuffled names and permuted fields.

For every file of a DESIGN split the fields are permuted and renamed to random strings (seeded per file). The
permuted table is encoded with the frozen SLR-pco configuration (M-file discovery + exact planner, frozen defaults),
the chosen relation set is mapped back through the permutation and compared with
  (i)  the relation set of the unpermuted slr-pco run (<unperm-root>/<ds>/<split>/slr-pco/reports/<fid>.json; if that
       report is missing the unpermuted table is encoded here with the same frozen code, flagged in the row), and
  (ii) the reference relation set of DESIGN.md 2.8, encoded below as data (D11: the generator's planted relation).
Every permuted archive is decoded in a NEW process pool (Pool #2, no process there encoded anything) and compared
bitwise with the permuted table (words, dtypes, frame table and names).

python -B bench/h4_design.py <dataset> <split> [--workers W] [--files a,b] [--limit N] [--seed S]
                             [--out-root DIR] [--unperm-root DIR] [--ref-only]
  DESIGN splits: nuscenes development | radarscenes fit | imu fit3
  D11: synthetic permuted (the adapter's 42 permuted/renamed tables, PROTOCOL_CHANGES C8; unpermuted = planted twin)
       or synthetic planted (permuted here with this script's own seeded permutation)
  --ref-only : no encoding; evaluate criterion (ii) on the existing unpermuted slr-pco reports only
Writes <out-root>/<ds>/<split>/h4_design.jsonl (one row per file) + h4_design_summary.json (--ref-only:
h4_reference_unpermuted.jsonl + _summary.json) and the permuted archives/reports under <out-root>/<ds>/<split>/h4_design/.
<out-root> defaults to results/.
A whole-split run starts from an empty h4_design/ and rewrites both files. A --files/--limit run (retry of a few files)
deletes nothing but the selected files' archives/reports and MERGES its rows into the existing jsonl by file id (it
refuses to merge into rows written with another --seed or matcher version); the summary is always recomputed over the
merged rows and lists the files of the split that have no row yet (complete = every file has an error-free row).

Matching rules (fixed here before any permuted run, but after the unpermuted DESIGN slr-pco relation sets had been
inspected; nothing in the encoder depends on them). The H4(i) verdict is 'strict' (the literal DESIGN 2.8 reading,
row key h4i_strict); 'undirected' (h4i_undirected) is reported as a secondary reading:
  - A reference relation is matched by a chosen relation with the same target, family, operator, the same parents up
    to the template's structural parent symmetry (T0 add/mul/sum3/unit3 and T1 aff: parent set; T0 muldiv (a*b)/c:
    {a,b} set + c; everything else ordered) and the same latent level up to partition equality (two segmentation
    specs are the same level iff they induce the same partition of the rows of this file).
  - 'strict' accepts only the forms written in DESIGN 2.8. 'undirected' also accepts the algebraically equivalent
    statement of the same constraint with the target and one parent (or the symmetric partner field) exchanged,
    e.g. vr <- vr_compensated - theta.(C,S) for vr_compensated <- vr + theta.(C,S). Both are reported.
  - Matching is ONE-TO-ONE within each reading: chosen relations are assigned to reference items so that no relation
    serves two items; the assignment maximises the number of matched items, then the number matched by a strict form
    (exhaustive search; ties go to the first assignment in form order, then relation order). Extras are the chosen
    relations left unassigned (matcher version MATCHER below).
  - The residual map is chosen by exact bytes in stage C, so it is reported (rmap_ok) but not required.
  - 'undirected_any_level' (diagnostic only, not an H4 criterion) drops the latent-level condition, to separate a
    wrong structure from a right structure at a different latent level.
  - Relations on integer targets (TL lookup family, added before FREEZE in PROTOCOL_CHANGES C3) are not part of
    DESIGN 2.8; they are listed as extras and do not affect recovery.
  - Reachability (reported, does not change the verdict): a form is reachable iff it lies in the frozen search space
    of the file: family enabled, T0 operator in t0_ops, target and every parent in discover.field_types' float pool
    (non-constant, some finite value), the T3 angle parameter angle-like (discover's sample-B rule), and the latent
    level equal (as a partition) to one of discover.seg_candidates' levels (T0: 'none'). An item is reachable in a
    reading iff one of its forms allowed there is. A file whose reference is unreachable cannot pass that reading
    whatever the search does (e.g. nuScenes scenes with vy identically +0: vy is not in the float pool, so the T2
    form of DESIGN 2.8 cannot be enumerated); the summary counts the verdict on reachable files separately.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "adapters"))
sys.path.insert(0, str(ROOT / "bench"))

SEED = 20261203
RMAPS = ("XOR", "ZULP", "SULP")
MATCHER = "h4-match/2 (one-to-one assignment, reachability)"


def F(level, tgt, fam, op, par, seg, rmap=None, fit=None):
    """One directed form of a reference relation, by field name. fit = T2 projected-domain fit partners (oracle)."""
    return dict(level=level, tgt=tgt, fam=fam, op=op, par=list(par), seg=list(seg), rmap=rmap, fit=fit or [None])


# DESIGN.md 2.8 "Expected instances", as data. Roots listed there (LAT, CONST, SEG-RAMP, INT/DICT, TEMP) are L1
# routes, not relations, and are not part of the relation set.
_Q = ["v3", "v4", "v5", "v6"]  # IMU quaternion (unit norm checked on FIT3: |q|^2 - 1 <= 2.2e-7)
REFERENCE = {
    "nuscenes": dict(source="DESIGN.md 2.8 nuScenes radar (18 fields, packets as S_frame)", items=[
        dict(id="vx_comp:T2-proj",
             text="vx_comp: T2(D = (x, y), V = (vx, vy), theta in R^2 per packet, ZULP)",
             forms=[F("strict", "vx_comp", "T2", "proj", ["x", "y", "vx", "vy"], ["frame"], "ZULP", ["vy_comp", None]),
                    F("inverse", "vy_comp", "T2", "proj", ["y", "x", "vy", "vx"], ["frame"], "ZULP")]),
        dict(id="vy_comp:radial|T2",
             text="vy_comp: T0 vx_comp*y/x (ZULP), or the second T2 component",
             forms=[F("strict", "vy_comp", "T0", "muldiv", ["vx_comp", "y", "x"], ["none"], "ZULP"),
                    F("strict", "vy_comp", "T2", "proj", ["y", "x", "vy", "vx"], ["frame"], None, ["vx_comp", None]),
                    F("inverse", "vx_comp", "T0", "muldiv", ["vy_comp", "x", "y"], ["none"], "ZULP"),
                    F("inverse", "vx_comp", "T2", "proj", ["x", "y", "vx", "vy"], ["frame"], None)]),
    ]),
    "radarscenes": dict(source="DESIGN.md 2.8 RadarScenes (11 numeric fields)", items=[
        dict(id="vr_compensated:T3-scalar",
             text="vr_compensated: T3-scalar(vr, phi = azimuth_sc, theta in R^2 per (timestamp, sensor_id) run)",
             forms=[F("strict", "vr_compensated", "T3", "scalar", ["vr", "azimuth_sc"], ["run", "timestamp", "sensor_id"]),
                    F("inverse", "vr", "T3", "scalar", ["vr_compensated", "azimuth_sc"], ["run", "timestamp", "sensor_id"])]),
        dict(id="x_cc:T3-polar", text="x_cc: T3-polar(rho = range_sc, phi = azimuth_sc, theta in R^3 per sensor_id group)",
             forms=[F("strict", "x_cc", "T3", "polar", ["range_sc", "azimuth_sc"], ["group", "sensor_id"])]),
        dict(id="y_cc:T3-polar", text="y_cc: T3-polar(rho = range_sc, phi = azimuth_sc, theta in R^3 per sensor_id group)",
             forms=[F("strict", "y_cc", "T3", "polar", ["range_sc", "azimuth_sc"], ["group", "sensor_id"])]),
        dict(id="x_seq:T1-aff", text="x_seq: T1 affine(x_cc, y_cc, theta in R^3 per timestamp run)",
             forms=[F("strict", "x_seq", "T1", "aff", ["x_cc", "y_cc"], ["run", "timestamp"]),
                    F("inverse", "x_cc", "T1", "aff", ["x_seq", "y_seq"], ["run", "timestamp"])]),
        dict(id="y_seq:T1-aff", text="y_seq: T1 affine(x_cc, y_cc, theta in R^3 per timestamp run)",
             forms=[F("strict", "y_seq", "T1", "aff", ["x_cc", "y_cc"], ["run", "timestamp"]),
                    F("inverse", "y_cc", "T1", "aff", ["x_seq", "y_seq"], ["run", "timestamp"])]),
    ]),
    "imu": dict(source="DESIGN.md 2.8 nuScenes IMU (component of the quaternion not specified there)", items=[
        dict(id="quaternion:T0-unit3", text="quaternion target via T0 unit-norm (SULP)",
             forms=[F("strict", q, "T0", "unit3", [p for p in _Q if p != q], ["none"], "SULP") for q in _Q]),
    ]),
}


def synthetic_reference(fid, names):
    """D11: the planted relation recorded by adapters/synthetic.py in PLANTED[fid] (target, family, op, kernel-order
    parents, latent level), in the indices of the table it describes (planted twin coordinates)."""
    from synthetic import PLANTED
    pl = PLANTED[fid]
    if pl.get("target") is None:  # null / cycles: no single planted relation
        return None
    fam, op, lvl = pl["family"], pl["op"], [str(x) for x in pl["seg"]]
    tg = names[int(pl["target"])]
    par = [names[int(p)] for p in pl["par"]]
    forms = [F("strict", tg, fam, op, par, lvl)]
    if (fam, op) == ("T0", "muldiv"):  # t = (a*b)/c  <=>  a = (t*c)/b, b = (t*c)/a, c = (a*b)/t
        a, b, c = par
        forms += [F("inverse", a, "T0", "muldiv", [tg, c, b], lvl), F("inverse", b, "T0", "muldiv", [tg, c, a], lvl),
                  F("inverse", c, "T0", "muldiv", [a, b, tg], lvl)]
    elif (fam, op) == ("T1", "aff"):  # t = th0 + th1 a + th2 b  <=>  a = th0' + th1' t + th2' b (same level)
        a, b = par
        forms += [F("inverse", a, "T1", "aff", [tg, b], lvl), F("inverse", b, "T1", "aff", [tg, a], lvl)]
    return dict(source=f"adapters/synthetic.py PLANTED[{fid}] ({fam}.{op} at level {lvl[0]})", items=[
        dict(id=f"target:{fam}-{lvl[0]}", text=f"planted {fam}.{op} on {tg}, level {lvl[0]}", forms=forms)])


def reference(dataset, fid, names):
    if dataset == "synthetic":
        return synthetic_reference(fid, names)
    return REFERENCE.get(dataset)


# ------------------------------------------------------------------ relation sets and matching
def par_key(fam, op, par):
    par = tuple(int(p) for p in par)
    if (fam, op) in (("T0", "add"), ("T0", "mul"), ("T0", "sum3"), ("T0", "unit3"), ("T1", "aff")):
        return ("set", tuple(sorted(par)))
    if (fam, op) == ("T0", "muldiv"):
        return ("muldiv", tuple(sorted(par[:2])), par[2])
    return ("ord", par)


def map_seg(seg, m):
    seg = list(seg)
    return (seg[0],) + tuple(m(s) if seg[0] in ("run", "group", "groupn") else int(s) for s in seg[1:])


def relations(rep, back=None):
    """Chosen relation arcs of a report as tuples (tgt, fam, op, par, seg, rmap) in ORIGINAL field indices."""
    m = back or (lambda j: int(j))
    out = []
    for f in rep["fields"]:
        if f.get("kind") != "rel":
            continue
        i = f["inst"]
        out.append((m(i["tgt"]), i["fam"], i["op"], tuple(m(p) for p in i["par"]), map_seg(i["seg"], m), i["rmap"]))
    return sorted(out, key=str)


class Parts:
    """Partition equality of segmentation specs on one (unpermuted) table."""

    def __init__(self, table):
        self.t, self.c = table, {}

    def ids(self, spec):
        from slr.segment import seg_ids
        if spec not in self.c:
            self.c[spec] = seg_ids(spec, self.t.cols, self.t.n, self.t.frames)
        return self.c[spec]

    def same(self, a, b):
        a, b = tuple(a), tuple(b)
        if a == b:
            return True
        if "none" in (a[0], b[0]):
            return False
        try:
            sa, na = self.ids(a)
            sb, nb = self.ids(b)
        except Exception:
            return False
        if na != nb:
            return False
        if na <= 1:
            return True
        return int(np.unique(sa.astype(np.int64) * nb + sb).size) == na


def form_idx(form, names):
    ix = {n: k for k, n in enumerate(names)}
    seg = (form["seg"][0],) + tuple(ix[s] if isinstance(s, str) else int(s) for s in form["seg"][1:])
    return dict(form, tgt=ix[form["tgt"]], par=tuple(ix[p] for p in form["par"]), seg=seg,
                fit=[None if p is None else ix[p] for p in form["fit"]])


def rel_matches(fi, rel, parts, any_level=False):
    tgt, fam, op, par, seg, rmap = rel
    return (tgt == fi["tgt"] and fam == fi["fam"] and op == fi["op"]
            and par_key(fam, op, par) == par_key(fam, op, fi["par"])
            and (any_level or parts.same(seg, fi["seg"])))


def rel_str(rel, names):
    tgt, fam, op, par, seg, rmap = rel
    s = [seg[0]] + [names[x] if seg[0] in ("run", "group", "groupn") else x for x in seg[1:]]
    return f"{names[tgt]} <- {fam}.{op}({', '.join(names[p] for p in par)}) seg={s} {rmap}"


class Reach:
    """Is a reference form inside the frozen search space of this (unpermuted) table? Uses the frozen
    discover.field_types / seg_candidates / sample_index with discover.DEFAULT (field order does not matter)."""

    def __init__(self, table, parts):
        from slr import discover as D
        from slr import relations as R
        cfg = dict(D.DEFAULT)
        floats, discrete, runkeys, _, _ = D.field_types(table, cfg)
        self.floats, self.parts, self.cfg, self.names = set(floats), parts, cfg, table.names
        self.segs, _ = D.seg_candidates(table, R.Cache(table.cols, table.n, table.frames), cfg, discrete, runkeys)
        idx = D.sample_index(table.n, cfg["sampleB"], cfg["blocks"])
        self.angle = set()
        for f in floats:  # discover's angle_like rule on its sample-B rows
            c = table.cols[f][idx]
            fin = np.isfinite(c)
            if fin.mean() > 0.9 and np.abs(c[fin]).max() <= cfg["angle_bound"]:
                self.angle.add(f)

    def why_not(self, fi):
        """[] if the form is reachable, else the reasons."""
        nm, why = self.names, []
        if fi["fam"] not in self.cfg["families"]:
            why.append(f"family {fi['fam']} not enabled")
        if fi["fam"] == "T0" and fi["op"] not in self.cfg["t0_ops"]:
            why.append(f"T0 op {fi['op']} not enabled")
        for f in (fi["tgt"],) + tuple(fi["par"]):
            if f not in self.floats:
                why.append(f"{nm[f]} not in the float pool (constant or no finite value)")
        if fi["fam"] == "T3" and fi["par"] and fi["par"][-1] not in self.angle:
            why.append(f"{nm[fi['par'][-1]]} is not angle-like")
        seg = tuple(fi["seg"])
        if seg[0] != "none" and not any(self.parts.same(seg, s) for s in self.segs):
            why.append(f"latent level {list(seg)} not among seg_candidates")
        return sorted(set(why))


def assign(cands):
    """cands[i] = [(pref, rel, form), ...] for reference item i (pref 0 = strict form, 1 = inverse form), in form order
    then relation order. Exhaustive one-to-one assignment (no relation serves two items) maximising (#items matched,
    #items matched by a strict form); the first optimum in enumeration order is kept. -> [(pref, rel, form) | None]."""
    best = [(-1, -1), None]
    n = len(cands)

    def rec(i, used, acc, m, s):
        if i == n:
            if (m, s) > best[0]:
                best[0], best[1] = (m, s), list(acc)
            return
        for c in cands[i]:
            if c[1] in used:
                continue
            used.add(c[1])
            acc.append(c)
            rec(i + 1, used, acc, m + 1, s + (c[0] == 0))
            acc.pop()
            used.discard(c[1])
        acc.append(None)
        rec(i + 1, used, acc, m, s)
        acc.pop()
    rec(0, set(), [], 0, 0)
    return best[1]


def evaluate_reference(ref, rels, parts, table, reach=None):
    """Per reference item: strict / undirected / any-level match under a one-to-one assignment per reading;
    reachability of the item in the strict and undirected readings; extras on float and integer targets."""
    if ref is None:
        return None
    names = table.names
    forms = [[form_idx(f, names) for f in it["forms"]] for it in ref["items"]]
    readings = {"strict": (("strict",), False), "undirected": (("strict", "inverse"), False),
                "any_level": (("strict", "inverse"), True)}
    hits = {}
    for lvl, (allowed, any_level) in readings.items():
        cands = []
        for fl in forms:
            seen, c = set(), []
            for fi in fl:
                if fi["level"] not in allowed:
                    continue
                for r in rels:
                    if r not in seen and rel_matches(fi, r, parts, any_level=any_level):
                        seen.add(r)
                        c.append((0 if fi["level"] == "strict" else 1, r, fi))
            cands.append(c)
        hits[lvl] = assign(cands)
    items = []
    for k, it in enumerate(ref["items"]):
        h, hs = hits["undirected"][k], hits["strict"][k]
        d = dict(id=it["id"], strict=hs is not None, undirected=h is not None,
                 undirected_any_level=hits["any_level"][k] is not None,
                 matched=rel_str(h[1], names) if h else None, matched_level=h[2]["level"] if h else None,
                 matched_strict=rel_str(hs[1], names) if hs else None,
                 rmap_ok=(h[2]["rmap"] is None or h[1][5] == h[2]["rmap"]) if h else None)
        if reach is not None:
            why = [(fi["level"], reach.why_not(fi)) for fi in forms[k]]
            rs = any(not w for lv, w in why if lv == "strict")
            d.update(reachable_strict=rs, reachable_undirected=any(not w for _, w in why),
                     unreachable_why=([] if rs else sorted({x for lv, w in why if lv == "strict" for x in w})))
        items.append(d)
    used_u = {h[1] for h in hits["undirected"] if h}
    used_s = {h[1] for h in hits["strict"] if h}
    isf = lambda r: table.cols[r[0]].dtype.kind == "f"
    extra_f = [rel_str(r, names) for r in rels if r not in used_u and isf(r)]
    extra_i = [rel_str(r, names) for r in rels if r not in used_u and not isf(r)]
    s_all = all(x["strict"] for x in items)
    out = dict(source=ref["source"], matcher=MATCHER, items=items, strict_all=s_all,
               undirected_all=all(x["undirected"] for x in items),
               undirected_any_level_all=all(x["undirected_any_level"] for x in items),
               strict_and_no_float_extras=s_all and not any(r not in used_s and isf(r) for r in rels),
               extras_float=extra_f, extras_int=extra_i)
    if reach is not None:
        out.update(reachable_strict_all=all(x["reachable_strict"] for x in items),
                   reachable_undirected_all=all(x["reachable_undirected"] for x in items))
    return out


def compare_sets(rp, ru, parts, names):
    """Permuted (mapped back) vs unpermuted relation sets at three levels."""
    same_spec = set(rp) == set(ru)
    same_struct = {r[:5] for r in rp} == {r[:5] for r in ru}

    def covered(a, b):
        return all(any(x[0] == y[0] and x[1] == y[1] and x[2] == y[2] and par_key(x[1], x[2], x[3]) ==
                       par_key(y[1], y[2], y[3]) and parts.same(x[4], y[4]) for y in b) for x in a)
    same_part = covered(rp, ru) and covered(ru, rp)
    return dict(same_relations=same_spec, same_structures=same_struct, same_up_to_partition=same_part,
                only_permuted=[rel_str(r, names) for r in rp if r not in set(ru)],
                only_unpermuted=[rel_str(r, names) for r in ru if r not in set(rp)])


def permutation(fid, F, seed, orig_names):
    """Seeded per file: field order (new position j holds original field perm[j]) and fresh random names."""
    rng = np.random.default_rng([seed, zlib.crc32(fid.encode())])
    perm = rng.permutation(F)
    while F > 1 and np.all(perm == np.arange(F)):
        perm = rng.permutation(F)
    alphabet = np.array(list("abcdefghijklmnopqrstuvwxyz0123456789"))
    names, taken = [], set(orig_names)
    while len(names) < F:
        nm = "f" + "".join(rng.choice(alphabet, 9))
        if nm not in taken:
            names.append(nm)
            taken.add(nm)
    return perm, names


def permuted_table(table, perm, names):
    from slr.codec import Table
    return Table([table.cols[k] for k in perm], list(names), table.frames)


def names_bytes(names):
    from slr.util import lbytes
    return sum(len(lbytes(n.encode())) for n in names)


# ------------------------------------------------------------------ workers
def _frozen():
    p = ROOT / "config" / "FREEZE.sha256"
    return p.read_text().strip() if p.exists() else None


def tables(ds, split, fid, seed):
    """Unpermuted table, permuted table, permutation, names, the unpermuted run's (dataset, split, file) and the file
    whose reference set applies. synthetic/permuted: the adapter's own permuted tables (PROTOCOL_CHANGES C8) are used
    as they are, with the twin from the planted split as the unpermuted table."""
    import registry
    if ds == "synthetic" and split == "permuted":
        from slr.codec import equal
        from synthetic import PLANTED
        meta = PLANTED[fid]
        twin = meta["twin"]
        t = registry.load("synthetic", "planted", twin)
        perm, names = np.asarray(meta["perm"], np.int64), list(meta["names"])
        tp = registry.load(ds, split, fid)
        assert equal(tp, permuted_table(t, perm, names)) and list(tp.names) == names, "permuted table != permuted twin"
        return t, tp, perm, names, ("synthetic", "planted", twin), twin
    t = registry.load(ds, split, fid)
    perm, names = permutation(fid, t.F, seed, t.names)
    return t, permuted_table(t, perm, names), perm, names, (ds, split, fid), fid


def encode_one(args):
    ds, split, fid, seed, out_dir, unperm_root = args
    try:
        from freeze import current_digest
        from slr.backends import Policy
        from slr.encoder import encode_table
        t, tp, perm, names, ukey, ref_fid = tables(ds, split, fid, seed)
        t0 = time.time()
        buf, rp = encode_table(tp, Policy("pco"))  # frozen SLR-pco configuration (= bench/run_slr.py slr-pco)
        secs = time.time() - t0
        od = Path(out_dir)
        (od / "archives").mkdir(parents=True, exist_ok=True)
        (od / "reports").mkdir(parents=True, exist_ok=True)
        (od / "archives" / f"{fid}.slr").write_bytes(buf)
        digest = current_digest()
        rp.update(file=fid, dataset=ds, split=split, config="h4_design", seed=seed, perm=[int(p) for p in perm],
                  names_permuted=names, unpermuted=list(ukey), freeze_digest=digest)
        (od / "reports" / f"{fid}.json").write_text(json.dumps(rp, indent=1), encoding="utf-8")
        rel_p = relations(rp, back=lambda j: int(perm[int(j)]))
        up = Path(unperm_root) / ukey[0] / ukey[1] / "slr-pco" / "reports" / f"{ukey[2]}.json"
        if up.exists():
            ru = json.loads(up.read_text(encoding="utf-8"))
            src, u_digest = "slr-pco report", ru.get("freeze_digest")
        else:
            _, ru = encode_table(t, Policy("pco"))
            src, u_digest = "encoded here (no slr-pco report)", digest
        rel_u = relations(ru)
        parts = Parts(t)
        ref = reference(ds, ref_fid, t.names)
        reach = Reach(t, parts) if ref is not None else None
        ev_p = evaluate_reference(ref, rel_p, parts, t, reach)
        ev_u = evaluate_reference(ref, rel_u, parts, t, reach)
        cmp = compare_sets(rel_p, rel_u, parts, t.names)
        d_names = names_bytes(names) - names_bytes(t.names)
        row = dict(file=fid, dataset=ds, split=split, matcher=MATCHER, unpermuted_file="/".join(ukey), seed=seed,
                   n=t.n, F=t.F,
                   perm=[int(p) for p in perm], bytes_permuted=len(buf), bytes_unpermuted=ru["bytes"],
                   mode_permuted=rp["mode"], mode_unpermuted=ru.get("mode"), names_section_delta=d_names,
                   bytes_delta_minus_names=len(buf) - ru["bytes"] - d_names,
                   unpermuted_source=src, unpermuted_digest_ok=(u_digest == _frozen()),
                   freeze_digest_ok=(digest == _frozen()), encode_seconds=round(secs, 2),
                   discovery_seconds=rp.get("discovery", {}).get("seconds"),
                   relations_permuted=[rel_str(r, t.names) for r in rel_p],
                   relations_unpermuted=[rel_str(r, t.names) for r in rel_u], **cmp,
                   reference_permuted=ev_p, reference_unpermuted=ev_u,
                   h4i_strict=ev_p["strict_all"] if ev_p else None,
                   h4i_undirected=ev_p["undirected_all"] if ev_p else None,
                   h4i_reachable=ev_p["reachable_strict_all"] if ev_p else None,
                   h4i_reachable_undirected=ev_p["reachable_undirected_all"] if ev_p else None)
        return fid, row, None
    except Exception as e:  # reported, never dropped
        import traceback
        return fid, None, f"{type(e).__name__}: {e} | {traceback.format_exc(limit=3)}"


def decode_one(args):
    ds, split, fid, seed, archive = args
    try:
        from slr.codec import decode, equal
        _, tp, _, names, _, _ = tables(ds, split, fid, seed)
        t0 = time.time()
        back = decode(Path(archive).read_bytes())
        dec = time.time() - t0
        ok = bool(equal(tp, back)) and list(back.names) == list(names)
        return fid, ok, round(dec, 3), ""
    except Exception as e:
        return fid, False, None, f"{type(e).__name__}: {e}"


def refonly_one(args):
    ds, split, fid, unperm_root = args
    try:
        import registry
        t = registry.load(ds, split, fid)
        ru = json.loads((Path(unperm_root) / ds / split / "slr-pco" / "reports" / f"{fid}.json").read_text(encoding="utf-8"))
        rel_u = relations(ru)
        parts = Parts(t)
        ref = reference(ds, fid, t.names)
        ev = evaluate_reference(ref, rel_u, parts, t, Reach(t, parts) if ref is not None else None)
        return fid, dict(file=fid, dataset=ds, split=split, matcher=MATCHER,
                         unpermuted_digest_ok=ru.get("freeze_digest") == _frozen(),
                         relations_unpermuted=[rel_str(r, t.names) for r in rel_u], reference_unpermuted=ev), None
    except Exception as e:
        return fid, None, f"{type(e).__name__}: {e}"


def summarize(rows, key):
    ok = [r for r in rows if "error" not in r]
    pairs = [(r["file"], r[key]) for r in ok if r.get(key)]
    ev = [e for _, e in pairs]
    out = dict(files=len(rows), errors=len(rows) - len(ok), evaluated=len(ev),
               strict=sum(e["strict_all"] for e in ev), undirected=sum(e["undirected_all"] for e in ev),
               undirected_any_level=sum(e["undirected_any_level_all"] for e in ev),
               strict_no_float_extras=sum(e["strict_and_no_float_extras"] for e in ev))
    if ev and all("reachable_strict_all" in e for e in ev):
        rs = [e for e in ev if e["reachable_strict_all"]]
        ru = [e for e in ev if e["reachable_undirected_all"]]
        out.update(reachable_strict_files=len(rs), strict_on_reachable=sum(e["strict_all"] for e in rs),
                   reachable_undirected_files=len(ru), undirected_on_reachable=sum(e["undirected_all"] for e in ru),
                   unreachable_strict=[f for f, e in pairs if not e["reachable_strict_all"]],
                   strict_failures_reachable=[f for f, e in pairs if e["reachable_strict_all"] and not e["strict_all"]])
    per = {}
    for e in ev:
        for it in e["items"]:
            c = per.setdefault(it["id"], dict(files=0, strict=0, undirected=0, any_level=0, reachable_strict=0,
                                              reachable_undirected=0))
            c["files"] += 1
            c["strict"] += it["strict"]
            c["undirected"] += it["undirected"]
            c["any_level"] += it["undirected_any_level"]
            c["reachable_strict"] += bool(it.get("reachable_strict"))
            c["reachable_undirected"] += bool(it.get("reachable_undirected"))
    if per:
        out["per_item"] = per
    return out


def merge_rows(path, new_rows, all_files, partial, seed):
    """Whole-split run: the new rows. Partial run: existing rows (same seed and matcher, else refuse) updated by file
    id with the new rows. Returns rows in registry order (files without any row are left out)."""
    rows = {}
    if partial and path.exists():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                rows[r["file"]] = r
        bad = sorted(f for f, r in rows.items() if "error" not in r and
                     (r.get("matcher") != MATCHER or (seed is not None and r.get("seed") != seed)))
        if bad:
            raise SystemExit(f"refusing to merge into {path}: rows {bad[:5]} were written with another seed or matcher "
                             f"version; run the whole split")
    rows.update({r["file"]: r for r in new_rows})
    return [rows[f] for f in all_files if f in rows]


def completeness(rows, all_files):
    have = {r["file"] for r in rows if "error" not in r}
    return dict(files_expected=len(all_files), missing=[f for f in all_files if f not in {r["file"] for r in rows}],
                errored=[r["file"] for r in rows if "error" in r], complete=all(f in have for f in all_files))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("split")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--files", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out-root", default=str(ROOT / "results"))
    ap.add_argument("--unperm-root", default=str(ROOT / "results"))
    ap.add_argument("--ref-only", action="store_true")
    a = ap.parse_args()
    import registry
    all_files = list(registry.list_files(a.dataset, a.split))
    files = all_files
    if a.files:
        want = set(a.files.split(","))
        unknown = sorted(want - set(all_files))
        if unknown:
            print("WARNING requested files not in registry.list_files:", unknown, flush=True)
        files = [f for f in files if f in want]
    if a.limit:
        files = files[: a.limit]
    partial = bool(a.files or a.limit)
    base = Path(a.out_root) / a.dataset / a.split
    base.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.ref_only:
        rows = {}
        with Pool(a.workers) as pool:
            for fid, row, err in pool.imap_unordered(refonly_one, [(a.dataset, a.split, f, a.unperm_root) for f in files]):
                rows[fid] = row if row else dict(file=fid, error=err)
        jpath = base / "h4_reference_unpermuted.jsonl"
        out = merge_rows(jpath, [rows[f] for f in files], all_files, partial, None)
        jpath.write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
        summ = dict(dataset=a.dataset, split=a.split, matcher=MATCHER, **completeness(out, all_files),
                    **summarize(out, "reference_unpermuted"))
        (base / "h4_reference_unpermuted_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
        print("REFONLY", a.dataset, a.split, json.dumps(summ))
        return
    od = base / "h4_design"
    jpath = base / "h4_design.jsonl"
    if partial:
        merge_rows(jpath, [], all_files, True, a.seed)  # refuse early (before deleting anything) if not mergeable
    for sub in ("archives", "reports"):  # never mix outputs of an earlier run into this one
        for p in (od / sub).glob("*"):
            if not partial or p.stem in set(files):
                p.unlink()
    rows = {}
    with Pool(a.workers) as p1:
        for fid, row, err in p1.imap_unordered(encode_one, [(a.dataset, a.split, f, a.seed, str(od), a.unperm_root)
                                                             for f in files]):
            rows[fid] = row if row else dict(file=fid, error="encode " + err)
            if row:
                print(f"{fid} same={row['same_relations']} strict={row['h4i_strict']} undirected={row['h4i_undirected']}"
                      f" dB-names={row['bytes_delta_minus_names']} {row['encode_seconds']}s", flush=True)
            else:
                print(f"{fid} ERROR {err}", flush=True)
    jobs = [(a.dataset, a.split, f, a.seed, str(od / "archives" / f"{f}.slr")) for f in files if "error" not in rows[f]]
    with Pool(a.workers) as p2:  # fresh processes: none of them encoded anything
        for fid, ok, dec, err in p2.imap_unordered(decode_one, jobs):
            rows[fid].update(exact_permuted=ok, decode_seconds=dec)
            if err:
                rows[fid]["decode_error"] = err
    out = merge_rows(jpath, [rows[f] for f in files], all_files, partial, a.seed)
    jpath.write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
    ok = [r for r in out if "error" not in r]
    comp = completeness(out, all_files)
    rp = summarize(out, "reference_permuted")
    design = (a.dataset, a.split) in (("nuscenes", "development"), ("radarscenes", "fit"), ("imu", "fit3"))
    summ = dict(dataset=a.dataset, split=a.split, matcher=MATCHER, seed=a.seed, **comp, files=len(out),
                exact=sum(bool(r.get("exact_permuted")) for r in ok),
                same_relations=sum(r["same_relations"] for r in ok),
                same_up_to_partition=sum(r["same_up_to_partition"] for r in ok),
                bytes_equal_up_to_names=sum(r["bytes_delta_minus_names"] == 0 for r in ok),
                reference_permuted=rp, reference_unpermuted=summarize(out, "reference_unpermuted"),
                h4i_target="100% of DESIGN files (strict reading)",
                h4i_met=(bool(comp["complete"] and rp["strict"] == len(all_files)) if design else None),
                last_run=dict(partial=partial, files=len(files), wall_seconds=round(time.time() - t0)))
    (base / "h4_design_summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print("H4", json.dumps(summ), flush=True)
    if any("error" in r or not r.get("exact_permuted") for r in out if r["file"] in set(files)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
