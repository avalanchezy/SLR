"""Exact plan selection (DESIGN 2.3): each field takes one in-arc (root or relation); the selected
relation arcs must be acyclic. Exact search (branch and bound over relation choices) for the small
arc sets produced by discovery; greedy is kept as the reported comparison (ablation A8).
"""
from __future__ import annotations

import itertools


def is_acyclic(choice: dict) -> bool:
    """choice: field -> deps tuple (relation) or () (root)."""
    state = {}

    def visit(f):
        s = state.get(f, 0)
        if s == 1:
            return False
        if s == 2:
            return True
        state[f] = 1
        for d in choice.get(f, ()):
            if not visit(d):
                return False
        state[f] = 2
        return True

    return all(visit(f) for f in choice)


def topo_order(F: int, deps: dict) -> list:
    done, order = set(), []
    remaining = list(range(F))
    while remaining:
        progressed = False
        for f in list(remaining):
            if all(d in done for d in deps.get(f, ())):
                order.append(f)
                done.add(f)
                remaining.remove(f)
                progressed = True
                break
        if not progressed:
            raise ValueError("cycle")
    return order


def solve_dp(root_w: dict, arcs: dict, max_r=22):
    """Exact acyclic in-arc selection by dynamic programming over subsets of the fields that have relation arcs.

    Any acyclic selection has a topological order; f(S) = min_{v in S} f(S\{v}) + c(v, S\{v}), where c(v, P) is the
    cheapest in-arc of v whose dependencies inside R lie in P (the root arc is always allowed). Fields outside R
    are roots and impose no constraint. O(2^|R| * |R| * k)."""
    fields = sorted(root_w)
    R = [f for f in fields if arcs.get(f)]
    if len(R) > max_r:
        return solve_greedy(root_w, arcs)
    pos = {f: i for i, f in enumerate(R)}
    opts = {}
    for f in R:
        lst = [(root_w[f], -1, 0)]
        for i, (w, d) in enumerate(arcs[f]):
            mask = 0
            for x in d:
                if x in pos:
                    mask |= 1 << pos[x]
            if mask >> pos[f] & 1:
                continue  # self-dependency is never feasible
            lst.append((w, i, mask))
        lst.sort(key=lambda o: (o[0], o[1]))
        opts[f] = lst
    full = (1 << len(R)) - 1
    INF = float("inf")
    best = [INF] * (full + 1)
    arg = [None] * (full + 1)
    best[0] = 0
    for S in range(1, full + 1):
        bS, aS = INF, None
        s = S
        while s:
            low = s & -s
            j = low.bit_length() - 1
            s ^= low
            P = S ^ low
            if best[P] == INF:
                continue
            for w, i, mask in opts[R[j]]:
                if mask & ~P == 0:
                    c = best[P] + w
                    if c < bS:
                        bS, aS = c, (j, i)
                    break
        best[S], arg[S] = bS, aS
    sel = {f: -1 for f in fields}
    S = full
    while S:
        j, i = arg[S]
        sel[R[j]] = i
        S ^= 1 << j
    total = best[full] + sum(root_w[f] for f in fields if f not in pos)
    return total, sel


def solve_exact(root_w: dict, arcs: dict, limit=2_000_000):
    """root_w: f -> weight; arcs: f -> list of (weight, deps). Returns (total, {f: option index or -1})."""
    fields = sorted(root_w)
    rel_fields = [f for f in fields if arcs.get(f)]
    base = sum(root_w[f] for f in fields if f not in rel_fields)
    opts = {f: [(-1, root_w[f], ())] + [(i, w, d) for i, (w, d) in enumerate(arcs[f])] for f in rel_fields}
    for f in rel_fields:
        opts[f].sort(key=lambda o: (o[1], o[0]))
    space = 1
    for f in rel_fields:
        space *= len(opts[f])
    if space > limit:
        return solve_greedy(root_w, arcs)
    best = [None, None]
    mins = {f: opts[f][0][1] for f in rel_fields}

    def rec(k, cost, choice):
        if best[0] is not None and cost + sum(mins[f] for f in rel_fields[k:]) >= best[0]:
            return
        if k == len(rel_fields):
            if is_acyclic({f: d for f, (_, _, d) in choice.items()}):
                best[0], best[1] = cost, {f: o[0] for f, o in choice.items()}
            return
        f = rel_fields[k]
        for o in opts[f]:
            choice[f] = o
            rec(k + 1, cost + o[1], choice)
            del choice[f]

    rec(0, 0, {})
    sel = {f: -1 for f in fields}
    sel.update(best[1])
    return base + best[0], sel


def solve_greedy(root_w: dict, arcs: dict):
    """Greedy by saving with cycle check (reported fallback)."""
    sel = {f: -1 for f in root_w}
    cand = []
    for f, lst in arcs.items():
        for i, (w, d) in enumerate(lst):
            if w < root_w[f]:
                cand.append((w - root_w[f], f, i, d))
    cand.sort()
    deps = {}
    for gain, f, i, d in cand:
        if sel[f] != -1:
            continue
        trial = dict(deps)
        trial[f] = d
        if is_acyclic(trial):
            deps = trial
            sel[f] = i
    total = sum(root_w[f] if sel[f] == -1 else arcs[f][sel[f]][0] for f in root_w)
    return total, sel
