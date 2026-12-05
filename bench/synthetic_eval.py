"""D11 synthetic evaluation (H4 planted recovery and permutation invariance, H3/A10 nulls, A8 cycles, planted ablations).

section(results_root, ls=True, stage_a=False) -> (markdown_lines, json_dict). Reads only reports and verify.json files
under results_root/synthetic/<split>/<config>/, config/FREEZE.sha256 and the ground truth adapters/synthetic.py:PLANTED
(ls=True also replays the frozen least-squares fit read-only, ~5 s). Writes nothing.

python -B bench/synthetic_eval.py [results_root] [--json out.json] [--stage-a] [--no-ls]
  --stage-a  also replays discovery stage A (frozen code, read-only) for every planted table whose structure was not
             recovered and reports the rank of the planted structure in its family's screen (slow: up to ~1 min/table).

Gating. A file counts only if its report carries the FREEZE digest of config/FREEZE.sha256 and verify.json (decode in a
separate process) marks it exact. Files that fail either are listed and excluded; a verdict is printed as met only if
every expected file is present and counts.

Definitions
  recovered family     the planted target is coded by a relation of the planted family
  exact structure      family + op + parent set + latent level (seg) all equal the planted ones
  role-exact           exact structure and the parent tuple equals the planted kernel order up to commuting positions
  in survivors         the planted structure (family + op + parent set + level) is among discovery's survivors for
                       the target (report 'alternatives'), whether or not the planner selected it
  spurious             relations selected on non-planted targets; 'inverse' = spurious arcs that read the target
Report indices (fields[].field, inst.tgt, inst.par, seg key fields) are ORIGINAL field indices of the encoded table
(src/slr/encoder.py: fields are indexed by f; discover iterates original indices in canonical-rank order).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "adapters"))

import synthetic as S  # noqa: E402

KEY_SEGS = ("run", "group", "groupn")
SIGMA_NOTE = ("σ is identifiable only in the o0 cells. At o2 the own-marginal outliers bias the frozen, non-robust "
              "least-squares latent fit by about the outlier fraction, so the fitted relation misses the inlier rows "
              "by thousands to hundreds of thousands of ULP (median) whatever σ is (see the LS table below); the o2 "
              "cells test the outlier robustness of plain LS. Never read a σ effect from o2 cells.")
ACYCLIC_NOTE = ("Acyclicity holds by construction: planner.solve_dp builds plans in topological order, solve_greedy "
                "checks is_acyclic before taking an arc, and encoder.topo_order raises on a cycle, so an archive with a "
                "cyclic plan cannot be written. The acyclic count only shows that the code path was exercised.")


# ------------------------------------------------------------------------------------------------ io and gating
def frozen_digest():
    p = ROOT / "config" / "FREEZE.sha256"
    return p.read_text(encoding="utf-8").strip() if p.exists() else None


def _reports(root: Path, split: str, config: str):
    od = root / "synthetic" / split / config / "reports"
    if not od.exists():
        return {}
    out = {}
    for p in sorted(od.glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        out[r.get("file", p.stem)] = r
    return out


def _verify(root: Path, split: str, config: str):
    p = root / "synthetic" / split / config / "verify.json"
    if not p.exists():
        return None
    v = json.loads(p.read_text(encoding="utf-8"))
    return dict(files=v["files"], exact=v["exact"], per_file={r["file"]: bool(r["exact"]) for r in v["rows"]},
                sha={r["file"]: r.get("sha256") for r in v["rows"]})


def gate_reason(rep, ver, fid, digest):
    """None if the file counts; else why not ('not frozen', 'not verified', 'not exact')."""
    if digest is None or rep.get("freeze_digest") != digest:
        return "not frozen"
    if ver is None or fid not in ver["per_file"]:
        return "not verified"
    if not ver["per_file"][fid]:
        return "not exact"
    return None


class Run:
    """Reports + verify.json + gate of one split/config."""

    def __init__(self, root: Path, split: str, config: str, digest):
        self.split, self.config = split, config
        self.reps = _reports(root, split, config)
        self.ver = _verify(root, split, config)
        self.gate = {f: gate_reason(r, self.ver, f, digest) for f, r in self.reps.items()}
        self.digests = sorted({str(r.get("freeze_digest")) for r in self.reps.values()})

    def ok(self, fid):
        return fid in self.reps and self.gate[fid] is None

    def excluded(self):
        return {f: g for f, g in self.gate.items() if g}

    def __bool__(self):
        return bool(self.reps)


def _excl_line(run, extra=None):
    ex = dict(run.excluded())
    ex.update(extra or {})
    if not ex:
        return []
    byr = defaultdict(list)
    for f, g in sorted(ex.items()):
        byr[g].append(f)
    parts = [f"{g}: {len(L)} ({', '.join(L[:6])}{' …' if len(L) > 6 else ''})" for g, L in sorted(byr.items())]
    return [f"Excluded from the counts below — {'; '.join(parts)}.", ""]


def rels(rep):
    """Selected relation arcs: list of (field, inst) with int indices."""
    out = []
    for f in rep["fields"]:
        if f.get("kind") == "rel" and f.get("inst"):
            out.append((int(f["field"]), f["inst"]))
    return out


def deps_of(inst):
    seg = list(inst["seg"])
    keys = [int(x) for x in seg[1:]] if seg and seg[0] in KEY_SEGS else []
    return sorted(set(int(p) for p in inst["par"]) | set(keys))


def acyclic(rep):
    """The selected arcs form a DAG, and the archive order (report field order) is a topological order."""
    pos = {int(f["field"]): i for i, f in enumerate(rep["fields"])}
    dep = {f: deps_of(inst) for f, inst in rels(rep)}
    topo_ok = all(pos[d] < pos[f] for f, ds in dep.items() for d in ds)
    state = {}

    def visit(f):
        s = state.get(f, 0)
        if s == 1:
            return False
        if s == 2:
            return True
        state[f] = 1
        ok = all(visit(d) for d in dep.get(f, ()))
        state[f] = 2
        return ok
    return topo_ok and all(visit(f) for f in dep)


def names_section_bytes(names):
    from slr.util import lbytes
    return sum(len(lbytes(nm.encode())) for nm in names)


def _seg_list(inst):
    return [x if isinstance(x, str) else int(x) for x in inst["seg"]]


def relset(rep, back=None):
    """Relation structure of a report as a set; back maps an index of this table to the twin's index."""
    m = back or (lambda x: x)
    out = set()
    for f, inst in rels(rep):
        seg = _seg_list(inst)
        seg = tuple(seg[:1]) + tuple(m(s) if seg[0] in KEY_SEGS else s for s in seg[1:])
        out.add((m(f), inst["fam"], inst["op"], tuple(m(int(p)) for p in inst["par"]), seg))
    return out


def _verdict(ok):
    return "met" if ok else "NOT met"


# ------------------------------------------------------------------------------------------------ H4 planted
def planted_row(rep, meta):
    t = meta["target"]
    sel = [inst for f, inst in rels(rep) if f == t]
    inst = sel[0] if sel else None

    def same_structure(i, level=True):
        return (i["fam"] == meta["family"] and i["op"] == meta["op"]
                and sorted(int(p) for p in i["par"]) == meta["parents"]
                and (not level or _seg_list(i) == meta["seg"]))
    fam_ok = bool(inst) and inst["fam"] == meta["family"]
    struct_ok = bool(inst) and same_structure(inst)
    role_ok = struct_ok and S.role_match(meta, inst["par"])
    alts = rep.get("alternatives", {}).get(str(t), [])
    in_surv = any(same_structure(a["inst"]) for a in alts)
    spur = [(f, i) for f, i in rels(rep) if f != t]
    inverse = [x for x in spur if t in deps_of(x[1])]
    return dict(file=rep["file"], d=meta["d"], family=meta["family"], level=meta["level"], sigma=meta["sigma"],
                outliers=meta["outliers"], recovered_family=fam_ok, exact_structure=struct_ok, role_exact=role_ok,
                structure_any_level=bool(inst) and same_structure(inst, level=False), in_survivors=in_surv,
                found=(dict(fam=inst["fam"], op=inst["op"], par=[int(p) for p in inst["par"]], seg=_seg_list(inst),
                            rmap=inst.get("rmap")) if inst else None),
                spurious=[(f, i["fam"], i["op"], [int(p) for p in i["par"]], _seg_list(i)) for f, i in spur],
                n_inverse=len(inverse), bytes=rep["bytes"], roots_only=rep["roots_only_bytes"], mode=rep["mode"],
                seconds=rep.get("seconds"), discovery_seconds=rep.get("discovery", {}).get("seconds"))


def _frac(rows, key):
    return f"{sum(1 for r in rows if r[key])}/{len(rows)}" if rows else "—"


def _group(rows, keyf):
    g = defaultdict(list)
    for r in rows:
        g[keyf(r)].append(r)
    return g


def _fl(r):
    return f"{r['family']}-{r['level']}"


def _opct(r):
    return int(round(100 * r["outliers"]))


def ls_diagnostic():
    """Frozen LS fit at the planted level, per planted latent-family table: median / p90 inlier |error| in ULP."""
    out = {}
    for fid in S.SPLITS["planted"]:
        if S.PLANTED[fid]["family"] == "T0":
            continue
        r = S.oracle_check(fid)
        out[fid] = dict(median=r["ls_inlier_median_ulp"], p90=r["ls_inlier_p90_ulp"],
                        exact_rows=r["ls_exact_inlier_rows"])
    return out


def _fmt_ulp(x):
    return "—" if x is None else (f"{x:.0f}" if x < 1e4 else f"{x:.1e}")


def h4_planted(root: Path, digest, stage_a=False, ls=True):
    run = Run(root, "planted", "slr-pco", digest)
    if not run:
        return [], None
    l1 = Run(root, "planted", "slr-l1-pco", digest)
    lsd = ls_diagnostic() if ls else {}
    rows = []
    for fid in S.SPLITS["planted"]:
        if fid not in run.reps:
            continue
        r = planted_row(run.reps[fid], S.PLANTED[fid])
        r["saving_vs_l1"] = (1 - run.reps[fid]["bytes"] / l1.reps[fid]["bytes"]) if l1.ok(fid) else None
        r["exact_roundtrip"] = run.ver["per_file"].get(fid) if run.ver else None
        r["gate"] = run.gate[fid]
        r["ls_inlier_median_ulp"] = lsd.get(fid, {}).get("median")
        rows.append(r)
    if stage_a:
        for r in rows:
            if not r["exact_structure"]:
                r["stage_a"] = stage_a_rank(r["file"])
    missing = [f for f in S.SPLITS["planted"] if f not in run.reps]
    ok = [r for r in rows if r["gate"] is None]
    NP = len(S.SPLITS["planted"])
    md = ["## D11 synthetic — H4 planted recovery (slr-pco)", "",
          f"{len(rows)}/{NP} planted tables reported"
          + (f" (missing: {', '.join(missing[:8])}{' …' if len(missing) > 8 else ''})" if missing else "")
          + (f"; round trip exact {run.ver['exact']}/{run.ver['files']} (separate process)" if run.ver
             else "; verify.json missing") + f"; {len(ok)} frozen and exact (counted).", ""]
    md += _excl_line(run)
    o0 = [r for r in ok if _opct(r) == 0]
    n_struct = sum(r["exact_structure"] for r in ok)
    n_o0 = sum(r["exact_structure"] for r in o0)
    md += [f"Recovered family {_frac(ok, 'recovered_family')}; exact structure (family + op + parent set + latent "
           f"level) {_frac(ok, 'exact_structure')}; role-exact {_frac(ok, 'role_exact')}; planted structure among "
           f"discovery survivors {_frac(ok, 'in_survivors')}.", "",
           f"H4 threshold (100%, PROTOCOL §6), applied informationally to the planted split (the H4 verdict proper is "
           f"the permuted section): exact structure {n_struct}/{NP} -> {_verdict(n_struct == NP)}; outliers-0 cells "
           f"only {n_o0}/{NP // 2} -> {_verdict(n_o0 == NP // 2)}.", "",
           "Exact structure by family-level x noise σ (ULP) x outliers; each cell = recovered/counted (d = 6, 8, 10):", "",
           "| family-level | " + " | ".join(f"σ{s} o{o}%" for o in S.OUTLIERS for s in S.SIGMAS) + " |",
           "|---|" + "---|" * (len(S.OUTLIERS) * len(S.SIGMAS))]
    cell = _group(ok, lambda r: (_fl(r), r["sigma"], _opct(r)))
    for fam, lvl in S.FAMLEVELS:
        k = f"{fam}-{lvl}"
        md.append(f"| {k} | " + " | ".join(_frac(cell.get((k, s, o), []), "exact_structure")
                                          for o in S.OUTLIERS for s in S.SIGMAS) + " |")
    md += ["", SIGMA_NOTE, ""]
    js_ls = None
    if lsd:
        md += ["Frozen-LS inlier error of the planted relation at the planted level (median |ULP| over inlier rows; "
               "cell = median over d; read-only replay of relations.fit/prediction):", "",
               "| family-level | " + " | ".join(f"σ{s} o{o}%" for o in S.OUTLIERS for s in S.SIGMAS) + " |",
               "|---|" + "---|" * (len(S.OUTLIERS) * len(S.SIGMAS))]
        import numpy as np
        js_ls = {}
        for fam, lvl in S.FAMLEVELS:
            if fam == "T0":
                continue
            vals = []
            for o in S.OUTLIERS:
                for s in S.SIGMAS:
                    v = [lsd[S.planted_id(d, fam, lvl, s, o)]["median"] for d in S.DS]
                    med = float(np.median(v))
                    js_ls[f"{fam}-{lvl}|s{s}|o{o}"] = med
                    vals.append(_fmt_ulp(med))
            md.append(f"| {fam}-{lvl} | " + " | ".join(vals) + " |")
        r0 = [v["median"] for f, v in lsd.items() if S.PLANTED[f]["outliers"] == 0]
        r2 = [v["median"] for f, v in lsd.items() if S.PLANTED[f]["outliers"] > 0]
        md += ["", f"Range of the per-table median: outliers 0: {_fmt_ulp(min(r0))}-{_fmt_ulp(max(r0))} ULP; "
               f"outliers 2%: {_fmt_ulp(min(r2))}-{_fmt_ulp(max(r2))} ULP.", ""]
    md += ["| margin | level | recovered family | exact structure | role-exact | in survivors | mean saving vs SLR-L1 |",
           "|---|---|---|---|---|---|---|"]
    js_m = {}
    margins = [("family-level", _fl, [f"{f}-{lv}" for f, lv in S.FAMLEVELS]),
               ("σ | o0", lambda r: r["sigma"] if _opct(r) == 0 else None, list(S.SIGMAS)),
               ("σ | o2 (LS-biased, see note)", lambda r: r["sigma"] if _opct(r) == 2 else None, list(S.SIGMAS)),
               ("outliers", _opct, list(S.OUTLIERS)),
               ("d", lambda r: r["d"], list(S.DS))]
    for name, keyf, order in margins:
        g = _group(ok, keyf)
        js_m[name] = {}
        for lv in order:
            rr = g.get(lv, [])
            sv = [x["saving_vs_l1"] for x in rr if x["saving_vs_l1"] is not None]
            js_m[name][str(lv)] = dict(N=len(rr), family=sum(x["recovered_family"] for x in rr),
                                       structure=sum(x["exact_structure"] for x in rr),
                                       role=sum(x["role_exact"] for x in rr),
                                       survivors=sum(x["in_survivors"] for x in rr),
                                       mean_saving_vs_l1=(sum(sv) / len(sv)) if sv else None)
            sav = f"{100 * sum(sv) / len(sv):.2f}%" if sv else "—"
            md.append(f"| {name} | {lv} | {_frac(rr, 'recovered_family')} | {_frac(rr, 'exact_structure')} | "
                      f"{_frac(rr, 'role_exact')} | {_frac(rr, 'in_survivors')} | {sav} |")
    fails = [r for r in ok if not r["exact_structure"]]
    nsp = sum(1 for r in ok if r["spurious"])
    md += ["", f"Tables with spurious relations on non-planted targets: {nsp}/{len(ok)} "
           f"(of which reading the planted target: {sum(1 for r in ok if r['n_inverse'])}).", ""]
    if fails:
        md += ["Tables without the exact planted structure:", "",
               "| table | found on target (fam, op, parents, seg) | in survivors | spurious | LS inlier median ULP | stage-A rank |",
               "|---|---|---|---|---|---|"]
        for r in fails:
            f = r["found"]
            fs = f"{f['fam']} {f['op']} {f['par']} {f['seg']}" if f else "root"
            sa = r.get("stage_a")
            sa = f"{sa['rank']}/{sa['of']}" if sa and sa.get("rank") else ("not enumerated" if sa else "—")
            md.append(f"| {r['file']} | {fs} | {'yes' if r['in_survivors'] else 'no'} | {len(r['spurious'])} | "
                      f"{_fmt_ulp(r['ls_inlier_median_ulp'])} | {sa} |")
        md.append("")
    js = dict(N=len(rows), counted=len(ok), expected=NP, missing=missing, excluded=run.excluded(),
              freeze_digests=run.digests, exact_roundtrip=(run.ver["exact"] if run.ver else None),
              verified=(run.ver["files"] if run.ver else None),
              recovered_family=sum(r["recovered_family"] for r in ok), exact_structure=n_struct,
              exact_structure_o0=n_o0, role_exact=sum(r["role_exact"] for r in ok),
              in_survivors=sum(r["in_survivors"] for r in ok), h4_100pct_informational=(n_struct == NP),
              sigma_identifiable_only_o0=True, ls_median_ulp=js_ls, margins=js_m, rows=rows)
    return md, js


# ------------------------------------------------------------------------------------------------ H4 permutation
def h4_permuted(root: Path, digest):
    run = Run(root, "permuted", "slr-pco", digest)
    if not run:
        return [], None
    tw_run = Run(root, "planted", "slr-pco", digest)
    rows = []
    for fid in S.SPLITS["permuted"]:
        if fid not in run.reps:
            continue
        meta = S.PLANTED[fid]
        tw = meta["twin"]
        perm = meta["perm"]
        rep = run.reps[fid]
        row = dict(file=fid, twin=tw, exact_roundtrip=(run.ver["per_file"].get(fid) if run.ver else None),
                   gate=run.gate[fid], twin_gate=(tw_run.gate.get(tw, "twin missing") if tw_run else "twin missing"))
        rec = planted_row(rep, meta)
        row.update(recovered_family=rec["recovered_family"], exact_structure=rec["exact_structure"])
        if tw in tw_run.reps:
            twr = tw_run.reps[tw]
            sp = relset(rep, back=lambda j: perm[int(j)])
            st = relset(twr)
            npm, ntw = names_section_bytes(meta["names"]), names_section_bytes(S.PLANTED[tw]["names"])
            row.update(same_relations=(sp == st), only_in_perm=sorted(map(str, sp - st)),
                       only_in_twin=sorted(map(str, st - sp)), bytes=rep["bytes"], twin_bytes=twr["bytes"],
                       names_bytes=npm, twin_names_bytes=ntw,
                       delta_excl_names=(rep["bytes"] - npm) - (twr["bytes"] - ntw),
                       mode=rep["mode"], twin_mode=twr["mode"])
        else:
            row.update(same_relations=None, delta_excl_names=None)
        rows.append(row)
    NQ = len(S.SPLITS["permuted"])
    ok = [r for r in rows if r["gate"] is None and r["twin_gate"] is None]
    same = sum(1 for r in ok if r["same_relations"])
    zero = sum(1 for r in ok if r["delta_excl_names"] == 0)
    struct = sum(1 for r in ok if r["exact_structure"])
    met = same == NQ and struct == NQ
    extra = {r["twin"] + " (twin of " + r["file"] + ")": r["twin_gate"] for r in rows
             if r["gate"] is None and r["twin_gate"] is not None}
    md = ["## D11 synthetic — H4/A6 permutation invariance (names shuffled, fields permuted)", "",
          f"{len(rows)}/{NQ} permuted tables reported"
          + (f"; round trip exact {run.ver['exact']}/{run.ver['files']}" if run.ver else "; verify.json missing")
          + f"; {len(ok)} counted (table and unpermuted twin both frozen and exactly decoded).", ""]
    md += _excl_line(run, extra)
    md += [f"Relation structure equal to the twin's (mapped through the permutation): {same}/{NQ}. "
           f"Planted reference structure (family + op + parent set + level) recovered: {struct}/{NQ}. "
           f"Archive bytes equal to the twin's apart from the names section: {zero}/{NQ}.", "",
           f"**H4 (D11; names shuffled + fields permuted; PROTOCOL §6 threshold 100% of DESIGN files): relation set "
           f"= twin's {same}/{NQ} and planted reference recovered {struct}/{NQ} -> {_verdict(met)}** (met only if both "
           f"are {NQ}/{NQ} with every table and twin frozen and exactly decoded).", ""]
    bad = [r for r in ok if not r["same_relations"] or r["delta_excl_names"] != 0 or not r["exact_structure"]]
    if bad:
        md += ["| table | same relations | planted structure | Δbytes excl. names | modes | only in permuted | only in twin |",
               "|---|---|---|---|---|---|---|"]
        for r in bad:
            md.append(f"| {r['file']} | {'yes' if r['same_relations'] else 'NO'} | "
                      f"{'yes' if r['exact_structure'] else 'NO'} | {r['delta_excl_names']} | "
                      f"{r['mode']}/{r['twin_mode']} | {'; '.join(r['only_in_perm']) or '—'} | "
                      f"{'; '.join(r['only_in_twin']) or '—'} |")
        md.append("")
    js = dict(N=len(rows), counted=len(ok), expected=NQ, excluded=dict(run.excluded(), **extra),
              freeze_digests=run.digests, same_relations=same, exact_structure=struct, bytes_equal_excl_names=zero,
              h4_met=met, exact_roundtrip=(run.ver["exact"] if run.ver else None),
              verified=(run.ver["files"] if run.ver else None), rows=rows)
    return md, js


# ------------------------------------------------------------------------------------------------ H3 / A10 nulls
def h3_null(root: Path, digest):
    run = Run(root, "null", "slr-pco", digest)
    if not run:
        return [], None
    l1 = Run(root, "null", "slr-l1-pco", digest)
    rows = []
    for fid in S.SPLITS["null"]:
        if fid not in run.reps:
            continue
        acc = rels(run.reps[fid])
        rows.append(dict(file=fid, twin=S.PLANTED[fid]["twin"], accepted=len(acc), gate=run.gate[fid],
                         relations=[(f, i["fam"], i["op"], [int(p) for p in i["par"]], _seg_list(i)) for f, i in acc],
                         bytes=run.reps[fid]["bytes"], l1_bytes=(l1.reps[fid]["bytes"] if l1.ok(fid) else None),
                         minus_l1=(run.reps[fid]["bytes"] - l1.reps[fid]["bytes"]) if l1.ok(fid) else None,
                         exact_roundtrip=(run.ver["per_file"].get(fid) if run.ver else None)))
    NN = len(S.SPLITS["null"])
    ok = [r for r in rows if r["gate"] is None]
    acc = sum(r["accepted"] for r in ok)
    anyt = sum(1 for r in ok if r["accepted"])
    dl = [r["minus_l1"] for r in ok if r["minus_l1"] is not None]
    met = acc == 0 and len(ok) == NN
    md = ["## D11 synthetic — H3/A10 null safety (marginal-matched nulls, frame table kept)", "",
          f"{len(rows)}/{NN} null tables reported"
          + (f"; round trip exact slr-pco {run.ver['exact']}/{run.ver['files']}" if run.ver
             else "; slr-pco verify.json missing")
          + (f", slr-l1-pco {l1.ver['exact']}/{l1.ver['files']}" if l1.ver else "") + f"; {len(ok)} counted.", ""]
    md += _excl_line(run)
    md += [f"**Accepted relations (the informative statistic; M4 criterion = 0): {acc} in total, on {anyt}/{len(ok)} "
           f"counted tables -> {_verdict(met)}**" + ("" if len(ok) == NN else f" (only {len(ok)}/{NN} counted)") + ".",
           "",
           f"SLR − SLR-L1 per file: max {max(dl) if dl else '—'} B, min {min(dl) if dl else '—'} B over {len(dl)} files. "
           "The H3 bound (≤ 64 B) holds by construction: the planner always has the all-roots plan (the never-worse "
           "certificate), so SLR ≤ SLR-L1 on every input and this byte bound cannot fail; it is not evidence of null "
           "safety.", ""]
    if anyt:
        md += ["| null table | twin | accepted (target, fam, op, parents, seg) | SLR − SLR-L1 (B) |", "|---|---|---|---|"]
        for r in ok:
            if r["accepted"]:
                md.append(f"| {r['file']} | {r['twin']} | {r['relations']} | {r['minus_l1']} |")
        md.append("")
    js = dict(N=len(rows), counted=len(ok), expected=NN, excluded=run.excluded(), freeze_digests=run.digests,
              accepted=acc, tables_with_accepted=anyt, m4_zero_accepted=met,
              max_minus_l1=max(dl) if dl else None, min_minus_l1=min(dl) if dl else None,
              bound_by_construction=True, exact_roundtrip=(run.ver["exact"] if run.ver else None),
              verified=(run.ver["files"] if run.ver else None), rows=rows)
    return md, js


# ------------------------------------------------------------------------------------------------ A8 cycles
def a8_cycles(root: Path, digest):
    rx = Run(root, "cycles", "slr-pco", digest)
    if not rx:
        return [], None
    rg = Run(root, "cycles", "abl-A8-greedy", digest)
    rl = Run(root, "cycles", "slr-l1-pco", digest)
    rows = []
    for fid in S.SPLITS["cycles"]:
        if fid not in rx.reps:
            continue
        meta = S.PLANTED[fid]
        grp = set(meta["group"])
        planted = {(r["target"], r["op"], tuple(r["parents"])) for r in meta["relations"]}

        def summ(rep):
            sel = rels(rep)
            ing = [(f, i) for f, i in sel if f in grp]
            return dict(bytes=rep["bytes"], acyclic=acyclic(rep), group_rel=len(ing),
                        group_fields=sorted(f for f, _ in ing),
                        planted_arcs=sum(1 for f, i in ing
                                         if (f, i["op"], tuple(sorted(int(p) for p in i["par"]))) in planted),
                        arcs=[(f, i["fam"], i["op"], [int(p) for p in i["par"]], _seg_list(i)) for f, i in sel])
        row = dict(file=fid, variant=meta["variant"], d=meta["d"], max_rel=meta["max_rel"],
                   greedy_trap=meta["greedy_trap"], gate=rx.gate[fid], exact=summ(rx.reps[fid]),
                   exact_roundtrip=(rx.ver["per_file"].get(fid) if rx.ver else None),
                   l1_bytes=(rl.reps[fid]["bytes"] if rl.ok(fid) else None))
        if fid in rg.reps:
            row["greedy"] = summ(rg.reps[fid])
            row["greedy_gate"] = rg.gate[fid]
            row["greedy_roundtrip"] = rg.ver["per_file"].get(fid) if rg.ver else None
            row["exact_over_greedy"] = rx.reps[fid]["bytes"] / rg.reps[fid]["bytes"]
        rows.append(row)
    NC = len(S.SPLITS["cycles"])
    ok = [r for r in rows if r["gate"] is None]
    okg = [r for r in ok if "greedy" in r and r["greedy_gate"] is None]
    traps = [r for r in okg if r["greedy_trap"]]
    n_traps = sum(1 for f in S.SPLITS["cycles"] if S.PLANTED[f]["greedy_trap"])
    full_x = sum(1 for r in ok if r["exact"]["group_rel"] == r["max_rel"])
    full_g = sum(1 for r in okg if r["greedy"]["group_rel"] == r["max_rel"])
    trap_win = sum(1 for r in traps if r["exact"]["bytes"] < r["greedy"]["bytes"])
    cls_eq = sum(1 for r in okg if not r["greedy_trap"] and r["exact"]["bytes"] == r["greedy"]["bytes"])
    extra = {f"{r['file']} (greedy)": r["greedy_gate"] for r in ok if "greedy" in r and r["greedy_gate"]}
    md = ["## D11 synthetic — A8 planted cycles (planner)", "",
          f"{len(rows)}/{NC} cycle tables reported"
          + (f"; round trip exact slr-pco {rx.ver['exact']}/{rx.ver['files']}" if rx.ver
             else "; slr-pco verify.json missing")
          + (f", greedy {rg.ver['exact']}/{rg.ver['files']}" if rg.ver else
             (", greedy run absent" if not rg else ", greedy verify.json missing"))
          + f"; {len(ok)} counted (slr-pco), {len(okg)} with a counted greedy twin.", ""]
    md += _excl_line(rx, extra)
    md += [f"Exact (subset-DP) plans acyclic: {sum(r['exact']['acyclic'] for r in ok)}/{len(ok)}"
           + (f"; greedy plans acyclic: {sum(r['greedy']['acyclic'] for r in okg)}/{len(okg)}" if rg else "")
           + ". " + ACYCLIC_NOTE, "",
           f"Informative: the planner keeps relation-coding through planted cycles — group fields relation-coded = the "
           f"acyclic maximum (max_rel) on {full_x}/{len(ok)} tables (exact)"
           + (f", {full_g}/{len(okg)} (greedy)" if rg else "") + ". "
           "Greedy cannot lose in add3/mul3 (any arc blocks the other two) and matches exact on the root bytes of "
           "hub/ring3 (tests/test_synthetic.py), so these four variants do not test planner optimality "
           f"(exact = greedy bytes on {cls_eq}/{sum(1 for r in okg if not r['greedy_trap'])}). "
           + (f"**Planner optimality (greedy trap variant): exact planner strictly smaller than greedy on "
              f"{trap_win}/{n_traps} trap tables" + ("" if len(traps) == n_traps else f" ({len(traps)} counted)")
              + ".**" if rg else "Planner optimality needs the greedy run (bench/run_ablation.py synthetic cycles "
              "A8-greedy)."), "",
           "| table | trap | relation-coded group fields (max) | planted arcs used | SLR-pco B | greedy B | exact/greedy | SLR-L1 B |",
           "|---|---|---|---|---|---|---|---|"]
    for r in ok:
        g = r.get("greedy") if r.get("greedy_gate") is None else None
        md.append(f"| {r['file']} | {'yes' if r['greedy_trap'] else ''} | {r['exact']['group_rel']} ({r['max_rel']}) "
                  f"{r['exact']['group_fields']}{' / greedy ' + str(g['group_rel']) + ' ' + str(g['group_fields']) if g else ''}"
                  f" | {r['exact']['planted_arcs']} | {r['exact']['bytes']} | {g['bytes'] if g else '—'} | "
                  f"{('%.5f' % r['exact_over_greedy']) if g else '—'} | {r['l1_bytes'] if r['l1_bytes'] else '—'} |")
    worse = [r for r in okg if r["exact"]["bytes"] > r["greedy"]["bytes"]]
    better = [r for r in okg if r["exact"]["bytes"] < r["greedy"]["bytes"]]
    md += ["", (f"Exact planner smaller than greedy on {len(better)}, larger on {len(worse)} of {len(okg)} tables."
                if rg else "Greedy comparison: run bench/run_ablation.py synthetic cycles A8-greedy."), ""]
    js = dict(N=len(rows), counted=len(ok), expected=NC, excluded=dict(rx.excluded(), **extra),
              freeze_digests=rx.digests, acyclic=sum(r["exact"]["acyclic"] for r in ok), acyclic_by_construction=True,
              max_rel_reached=full_x, max_rel_reached_greedy=(full_g if rg else None),
              exact_roundtrip=(rx.ver["exact"] if rx.ver else None), verified=(rx.ver["files"] if rx.ver else None),
              greedy_present=bool(rg), greedy_counted=len(okg), exact_smaller=len(better), exact_larger=len(worse),
              trap_tables=n_traps, trap_exact_smaller=trap_win, classic_equal=cls_eq, rows=rows)
    return md, js


# ------------------------------------------------------------------------------------------------ planted ablations
def planted_ablations(root: Path, digest):
    """Every abl-* run under synthetic/planted (e.g. A3-global, A3-frame, A1-T0TL): structure recovery by family-level
    and bytes relative to the frozen slr-pco run on the same file (files counted in both)."""
    base = root / "synthetic" / "planted"
    arms = sorted(p.name for p in base.glob("abl-*") if (p / "reports").exists()) if base.exists() else []
    if not arms:
        return [], None
    ref = Run(root, "planted", "slr-pco", digest)
    md = ["## D11 synthetic — planted ablations (relative to slr-pco)", "",
          "Per family-level: tables counted in both runs; recovered family; structure with any latent level "
          "(family + op + parent set); exact structure at the planted level; mean bytes ratio arm / slr-pco.", ""]
    js = {}
    for arm in arms:
        run = Run(root, "planted", arm, digest)
        md += [f"### {arm}", ""] + _excl_line(run)
        md += ["| family-level | counted | recovered family | structure (any level) | exact structure | mean bytes / slr-pco |",
               "|---|---|---|---|---|---|"]
        js[arm] = {}
        for fam, lvl in S.FAMLEVELS:
            rr = []
            for fid in S.SPLITS["planted"]:
                m = S.PLANTED[fid]
                if (m["family"], m["level"]) != (fam, lvl) or not run.ok(fid) or not ref.ok(fid):
                    continue
                r = planted_row(run.reps[fid], m)
                r["ratio"] = run.reps[fid]["bytes"] / ref.reps[fid]["bytes"]
                rr.append(r)
            ratio = sum(r["ratio"] for r in rr) / len(rr) if rr else None
            js[arm][f"{fam}-{lvl}"] = dict(N=len(rr), family=sum(r["recovered_family"] for r in rr),
                                           structure_any_level=sum(r["structure_any_level"] for r in rr),
                                           structure=sum(r["exact_structure"] for r in rr), mean_ratio=ratio)
            md.append(f"| {fam}-{lvl} | {len(rr)} | {_frac(rr, 'recovered_family')} | "
                      f"{_frac(rr, 'structure_any_level')} | {_frac(rr, 'exact_structure')} | "
                      f"{('%.4f' % ratio) if ratio else '—'} |")
        md.append("")
    return md, js


# ------------------------------------------------------------------------------------------------ exactness
def exactness(root: Path, digest):
    md, js = [], {}
    base = root / "synthetic"
    if not base.exists():
        return md, js
    lines = []
    for split in S.SPLITS:
        for od in sorted((base / split).glob("*")) if (base / split).exists() else []:
            if not (od / "reports").exists():
                continue
            run = Run(root, split, od.name, digest)
            nrep = len(run.reps)
            nfz = sum(1 for g in run.gate.values() if g != "not frozen")
            ex = run.excluded()
            js[f"{split}/{od.name}"] = dict(reports=nrep, expected=len(S.SPLITS[split]),
                                            verified=(run.ver["files"] if run.ver else None),
                                            exact=(run.ver["exact"] if run.ver else None), frozen=nfz,
                                            freeze_digests=run.digests, excluded=ex,
                                            evaluable=(not ex and nrep == len(S.SPLITS[split])))
            status = "OK" if not ex and nrep == len(S.SPLITS[split]) else (
                "INCOMPLETE" if not ex else "NOT EVALUABLE (" + ", ".join(sorted(set(ex.values()))) + ")")
            lines.append(f"{split}/{od.name}: reports {nrep}/{len(S.SPLITS[split])}, exact "
                         + (f"{run.ver['exact']}/{run.ver['files']}" if run.ver else "NOT VERIFIED")
                         + f", frozen {nfz}/{nrep}"
                         + ("" if nfz == nrep else f" (report digests {', '.join(d[:12] for d in run.digests)})")
                         + f" -> {status}")
    if lines:
        md = ["## D11 synthetic — runs, FREEZE and exactness (separate-process decode)", "",
              f"FREEZE digest (config/FREEZE.sha256): {digest or 'MISSING'}.", ""] + [f"- {x}" for x in lines] + [""]
    return md, js


def section(results_root, ls=True, stage_a=False):
    """Return (markdown_lines, json) for every D11 synthetic result present under results_root."""
    root = Path(results_root)
    digest = frozen_digest()
    md, js = [], {}
    for name, fn in (("exactness", exactness),
                     ("planted", lambda r, dg: h4_planted(r, dg, stage_a=stage_a, ls=ls)),
                     ("permuted", h4_permuted), ("null", h3_null), ("cycles", a8_cycles),
                     ("planted_ablations", planted_ablations)):
        m, j = fn(root, digest)
        md += m
        if j:
            js[name] = j
    if not js:
        md = ["## D11 synthetic", "", "No synthetic results under " + str(root / "synthetic") + ".", ""]
    else:
        md.insert(0, "")
        md.insert(0, "D11 synthetic corpus: PROTOCOL §2 D11 with changes C6, C7, C8 (generated in memory by "
                     "adapters/synthetic.py; DESIGN data, theory validation; nulls are CONTROL).")
    return md, js


# ------------------------------------------------------------------------------------------------ stage-A diagnostic
def stage_a_rank(fid):
    """Replay discovery stage A (frozen discover.py, read-only) for the planted target and family of a planted or
    permuted table; return the rank of the planted structure among its family's scored structures."""
    import numpy as np
    from slr import discover as D
    from slr import relations as R
    meta = S.PLANTED[fid]
    tab = S.make(fid)
    cfg = dict(D.DEFAULT)
    n = tab.n
    full = R.Cache(tab.cols, n, tab.frames)
    floats, discrete, runkeys, groupable, ints = D.field_types(tab, cfg)
    rk = D.canonical_rank(tab)
    segs, nat = D.seg_candidates(tab, full, cfg, discrete, runkeys)
    cA = D.SampleCache(full, D.sample_index(n, cfg["sampleA"], cfg["blocks"]))
    cB = D.SampleCache(full, D.sample_index(n, cfg["sampleB"], cfg["blocks"]))
    angle_like = []
    for f in floats:
        c = cB.cols[f]
        fin = np.isfinite(c)
        if fin.mean() > 0.9 and np.abs(c[fin]).max() <= cfg["angle_bound"]:
            angle_like.append(f)
    t, fam = meta["target"], meta["family"]
    scored = []
    for op, par in D.structures(fam, t, floats, cfg, angle_like):
        levels = [("none",)] if fam == "T0" else ([("global",), nat] if nat != ("global",) else [("global",)])
        best = None
        for s in levels:
            try:
                b = R.quick_bytes(dict(fam=fam, op=op, tgt=t, par=par, rmap="ZULP", prec="f32", seg=s), cA,
                                  level=cfg["levelA"])
            except Exception:
                continue
            best = b if best is None or b < best else best
        if best is not None:
            scored.append((best, op, par))
    scored.sort(key=lambda z: (z[0], z[1], tuple(rk[p] for p in z[2])))
    rank = next((k + 1 for k, (_, op, par) in enumerate(scored)
                 if op == meta["op"] and sorted(par) == meta["parents"]), None)
    return dict(rank=rank, of=len(scored), keepA=cfg["keepA"], natural=list(nat),
                best=[(b, op, list(par)) for b, op, par in scored[:cfg["keepA"]]])


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("results_root", nargs="?", default=str(ROOT / "results"))
    ap.add_argument("--json", default="")
    ap.add_argument("--stage-a", action="store_true")
    ap.add_argument("--no-ls", action="store_true", help="skip the frozen-LS inlier-error diagnostic (~5 s)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    md, js = section(a.results_root, ls=not a.no_ls, stage_a=a.stage_a)
    print("\n".join(md))
    if a.json:
        Path(a.json).write_text(json.dumps(js, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
