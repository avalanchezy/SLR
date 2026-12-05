"""Top-level SLR encoder: L1 roots + L2 discovery + exact planner + never-worse certificate."""
from __future__ import annotations

import time

from . import relations as R
from .backends import Policy
from .codec import Ctx, Table, assemble, header, rel_entry, root_entry, typesplit
from .discover import discover
from .planner import solve_dp, solve_exact, solve_greedy, topo_order
from .routes import ROUTES, best_root
from .util import uvarint


def describe(inst):
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in inst.items()}


def encode_table(table: Table, policy: Policy | None = None, cfg=None, relations=True, program=None,
                 planner="exact", root_allowed=None):
    """Return (archive bytes, report).

    program: optional {field: [inst, ...]} (M-schema mode: frozen structures, latents/residuals per file).
    """
    policy = policy or Policy("pco")
    t0 = time.time()
    n, F = table.n, table.F
    ctx = Ctx(n, table.frames, policy)
    roots = {}
    for f in range(F):
        rid, payload = best_root(table.cols[f], ctx, allowed=root_allowed)
        roots[f] = (rid, payload)
    t_roots = time.time() - t0
    root_w = {f: len(root_entry(f, *roots[f])) for f in range(F)}
    arcs, dstats = {}, {}
    if relations:
        if program is None:
            arcs, dstats = discover(table, policy, cfg)
        else:
            full = R.Cache(table.cols, n, table.frames)
            for f, insts in program.items():
                arcs[f] = []
                for inst in insts:
                    arc, _ = R.encode_arc(inst, full, policy)
                    arcs[f].append((inst, arc))
    arc_w = {f: [(len(rel_entry(f, arc)), R.deps(inst)) for inst, arc in lst] for f, lst in arcs.items() if lst}
    solver = {"exact": solve_dp, "bnb": solve_exact, "greedy": solve_greedy}[planner]
    total_body, sel = solver(root_w, arc_w)
    deps = {f: (arc_w[f][sel[f]][1] if sel[f] >= 0 else ()) for f in range(F)}
    order = topo_order(F, deps)
    entries, fields = [], []
    for f in order:
        if sel[f] >= 0:
            inst, arc = arcs[f][sel[f]]
            e = rel_entry(f, arc)
            fields.append(dict(field=f, name=table.names[f], kind="rel", inst=describe(inst), bytes=len(e)))
        else:
            e = root_entry(f, *roots[f])
            fields.append(dict(field=f, name=table.names[f], kind="root", route=ROUTES[roots[f][0]][0],
                               bytes=len(e)))
        entries.append(e)
    plan_archive = assemble(table, entries, policy)
    hdr = len(header(table, 0, policy))
    assert len(plan_archive) == hdr + total_body, (len(plan_archive), hdr, total_body)
    fb = typesplit(table, policy)
    mode = 0 if len(plan_archive) <= len(fb) else 1
    out = plan_archive if mode == 0 else fb
    report = dict(n=n, F=F, bytes=len(out), mode=mode, plan_bytes=len(plan_archive), fallback_bytes=len(fb),
                  header_bytes=hdr, fields=fields, roots_only_bytes=hdr + sum(root_w.values()),
                  discovery=dstats, seconds=round(time.time() - t0, 2), root_seconds=round(t_roots, 2),
                  alternatives={str(f): [dict(inst=describe(i), bytes=len(rel_entry(f, a))) for i, a in lst]
                                for f, lst in arcs.items()},
                  root_bytes={str(f): root_w[f] for f in range(F)})
    return out, report
