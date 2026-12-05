"""D11 synthetic corpus tests: determinism, PLANTED consistency (expressible by the frozen kernel/discovery), the
documented frozen-LS behaviour (exact-ish at outliers 0, ~2% biased at outliers 2%), null marginals equal planted
marginals, permuted twins, exact mutual predictability of the cycle tables, the greedy trap (frozen planners on the
frozen root coder's bytes), and the evaluation helpers of bench/synthetic_eval.py (gating, verdicts) on hand-made
reports. Reads src/slr only; writes nothing.

python -B tests/test_synthetic.py            (or: python -B -m pytest -p no:cacheprovider tests/test_synthetic.py)
"""
import itertools
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "adapters"))
sys.path.insert(0, str(ROOT / "bench"))
import synthetic as S  # noqa: E402
from slr import discover as D  # noqa: E402
from slr import kernel as K  # noqa: E402
from slr import relations as R  # noqa: E402
from slr.planner import is_acyclic, solve_dp, solve_greedy  # noqa: E402
from slr.wordmaps import key, words  # noqa: E402


def _same(a, b):
    return (a.F == b.F and a.names == b.names and np.array_equal(a.frames, b.frames)
            and all(x.dtype == y.dtype and np.array_equal(words(x), words(y)) for x, y in zip(a.cols, b.cols)))


def test_ids_seeds_and_metadata():
    assert [len(S.files(s)) for s in ("planted", "null", "permuted", "cycles")] == [168, 24, 42, 15]
    assert len(set(S.ALL_IDS)) == 249 and set(S.PLANTED) == set(S.ALL_IDS)
    assert sorted(S.seed(f) for f in S.ALL_IDS) == list(range(20261203, 20261203 + 249))
    assert S.ALL_IDS == S.files("planted") + S.files("cycles") + S.files("null") + S.files("permuted")
    combos = {(m["d"], m["family"], m["level"], m["sigma"], m["outliers"])
              for f, m in S.PLANTED.items() if m["split"] == "planted"}
    assert len(combos) == 168                                      # full crossing
    for f in S.files("planted"):
        m = S.PLANTED[f]
        fam = S.FAMILY[m["family"]]
        assert m["target"] == m["d"] - 1 and m["F"] == m["d"] + 2 and m["discrete"] == [m["d"], m["d"] + 1]
        assert m["op"] == fam["op"] and m["par"] == list(fam["par"]) and m["parents"] == sorted(fam["par"])
        assert m["op"] in R.OPS[m["family"]] and m["seg"] == [m["level"]]
        assert (m["level"] == "none") == (m["family"] == "T0")
    for f in S.files("null"):
        m = S.PLANTED[f]
        tw = S.PLANTED[m["twin"]]
        assert tw["outliers"] == 0 and tw["sigma"] == m["sigma"] and tw["level"] == ("none" if tw["family"] == "T0" else "frame")
    for f in S.files("permuted"):
        m = S.PLANTED[f]
        tw = S.PLANTED[m["twin"]]
        assert tw["outliers"] == 0 and tw["sigma"] in (0, 16)
        assert sorted(m["perm"]) == list(range(m["F"])) and len(set(m["names"])) == m["F"]
        assert m["perm"][m["target"]] == tw["target"] and [m["perm"][p] for p in m["par"]] == tw["par"]
    try:
        S.load("null", S.files("planted")[0])
        raise AssertionError("load must reject a fid from another split")
    except KeyError:
        pass


def test_determinism():
    for f in S.ALL_IDS:
        a, b = S.make(f), S.make(f)
        assert _same(a, b), f
        assert a.n == S.N and a.frames.sum() == S.N and a.frames.min() >= 20 and a.frames.max() <= 200, f
        disc = S.PLANTED[f].get("discrete") or [a.F - 2, a.F - 1]
        assert [c.dtype.str for i, c in enumerate(a.cols) if i not in disc] == ["<f4"] * (a.F - 2), f
        assert [a.cols[i].dtype for i in disc] == [np.uint8, np.uint8], f
        assert [np.unique(a.cols[i]).size for i in disc] == [S.N_G, S.N_H], f
    # different seeds give different data
    x, y = S.make("d6_T1-frame_s0_o0"), S.make("d6_T1-frame_s0_o2")
    assert not np.array_equal(words(x.cols[0]), words(y.cols[0]))


def test_planted_consistency():
    """Every planted relation is expressible by its family with latents at a candidate segmentation (frozen code)."""
    clean_ls, med = {}, {}
    for f in S.files("planted") + S.files("permuted"):
        m = S.PLANTED[f]
        r = S.oracle_check(f)
        assert r["parents_float"] and r["target_float"], (f, r)
        assert r["enumerated"], (f, "planted structure not enumerated by discover.structures")
        assert r["seg_candidate"] and r["natural"] == ["frame"], (f, r)
        assert r["phi_angle_like"], (f, r)
        assert r["exact_rows_true_theta"] == 1.0, (f, r)
        if m["sigma"] == 0:
            assert r["inlier_rows_equal_final"] == 1.0, (f, r)
        if m["sigma"] == 0 and m["outliers"] == 0 and r["ls_exact_inlier_rows"] is not None:
            clean_ls[f] = r["ls_exact_inlier_rows"]
        if m["split"] == "planted" and r["ls_inlier_median_ulp"] is not None:
            med[f] = r["ls_inlier_median_ulp"]
    # Recoverability by the frozen (plain LS, f32-rounded) fit at sigma 0, outliers 0: global fits are exact on >= 97%
    # of rows (the f32 intercept can miss by 1 ULP), per-frame fits on ~110 rows on >= 85% (measured 0.872-0.962);
    # the remaining rows carry few-ULP residuals. This documents the frozen fit, it is not a generator property.
    for f, v in clean_ls.items():
        assert v >= (0.97 if "-global" in f else 0.85), (f, v)
    # Documented o2 caveat (C8): at outliers 0 the frozen LS inlier error tracks sigma (median |N(0, s)| ~ 0.67 s;
    # measured 0 / 1-2 / 11-12 / 173-197 ULP for s = 0 / 2 / 16 / 256), while own-marginal 2% outliers bias plain LS
    # by ~2% for every sigma (measured 4.8e3-3.4e5 ULP), so sigma is identifiable only in o0 cells.
    for f, v in med.items():
        m = S.PLANTED[f]
        if m["outliers"] == 0:
            assert v <= max(2.0, 0.85 * m["sigma"]), (f, v)
        else:
            assert v >= 1000, (f, v)
    # noise and outliers are realized as specified
    for f in S.files("planted"):
        m = S.PLANTED[f]
        tab, tr = S.make(f, truth=True)
        t = tab.cols[m["target"]]
        rows = tr["outlier_rows"]
        assert rows.size == int(round(m["outliers"] * S.N)), f
        inl = np.ones(S.N, bool)
        inl[rows] = False
        dk = (key(words(t)).view(np.int32).astype(np.int64) - key(words(tr["clean"])).view(np.int32).astype(np.int64))[inl]
        if m["sigma"] == 0:
            assert not dk.any(), f
        else:
            assert 0.85 * m["sigma"] < dk.std() < 1.15 * m["sigma"], (f, dk.std())
        if rows.size:  # outliers come from the target's own marginal (inlier values at other rows)
            assert np.isin(words(t[rows]), words(t[inl])).all(), f


def test_null_marginals_equal_planted():
    for f in S.files("null"):
        m = S.PLANTED[f]
        nt, tw = S.make(f), S.make(m["twin"])
        assert nt.names == tw.names and nt.frames is not None and np.array_equal(nt.frames, tw.frames), f
        for a, b in zip(nt.cols, tw.cols):
            assert a.dtype == b.dtype and np.array_equal(np.sort(words(a)), np.sort(words(b))), f
            if np.unique(words(b)).size > 100:
                assert np.mean(words(a) == words(b)) < 0.05, f          # actually permuted
        if m["family"] == "T0":                                         # relation destroyed
            P = [nt.cols[i].astype(np.float64) for i in S.FAMILY["T0"]["par"]]
            p = K.cast_canon(K.t0("muldiv", P), np.float32)
            assert np.mean(words(p) == words(nt.cols[S.PLANTED[m["twin"]]["target"]])) < 0.01, f


def test_permuted_twins():
    for f in S.files("permuted"):
        m = S.PLANTED[f]
        pt, tw = S.make(f), S.make(m["twin"])
        assert pt.names == m["names"] and not set(pt.names) & set(tw.names) and np.array_equal(pt.frames, tw.frames)
        for j, k in enumerate(m["perm"]):
            assert pt.cols[j].dtype == tw.cols[k].dtype and np.array_equal(words(pt.cols[j]), words(tw.cols[k])), f


def test_cycles_exact_and_enumerated():
    cfg = dict(D.DEFAULT)
    for f in S.files("cycles"):
        m = S.PLANTED[f]
        tab = S.make(f)
        floats = D.field_types(tab, cfg)[0]
        for i in m["group"]:
            c = tab.cols[i].astype(np.float64)
            assert i in floats and np.array_equal(c, np.rint(c)) and np.abs(c).max() < 2**24, (f, i)
        for rel in m["relations"]:
            t, op, par = rel["target"], rel["op"], tuple(rel["par"])
            p = K.cast_canon(K.t0(op, [tab.cols[i].astype(np.float64) for i in par]), np.float32)
            assert np.array_equal(words(p), words(tab.cols[t])), (f, rel)       # exact on every row
            enum = {(o, q) for o, q in D.structures("T0", t, floats, cfg, [])}
            alts = {par} | ({par[::-1]} if op in ("add", "mul") else set())
            assert any((op, q) in enum for q in alts), (f, rel)
        # max_rel = the largest number of group fields an acyclic plan can code with the planted arcs
        best = 0
        by_t = {}
        for rel in m["relations"]:
            by_t.setdefault(rel["target"], []).append(tuple(rel["par"]))
        tg = sorted(by_t)
        for choice in itertools.product(*[[None] + by_t[t] for t in tg]):
            deps = {t: c for t, c in zip(tg, choice) if c is not None}
            if is_acyclic(deps):
                best = max(best, len(deps))
        assert best == m["max_rel"], (f, best)
        # a cycle exists among the planted arcs (a careless planner could form it)
        assert any(not is_acyclic({a: pa, b: pb}) for a, b in itertools.combinations(tg, 2)
                   for pa in by_t[a] for pb in by_t[b]), f


ARC_W = 35   # bytes of an exact T0 relation entry on these tables (measured: rel_entry of an all-zero ZULP residual)


def _planner_inputs(fid):
    """Frozen root bytes of the group fields (best_root + root_entry, as encoder.encode_table) and the planted T0 arcs
    at a nominal exact-arc weight."""
    from slr.backends import Policy
    from slr.codec import Ctx, root_entry
    from slr.routes import best_root
    m = S.PLANTED[fid]
    tab = S.make(fid)
    ctx = Ctx(tab.n, tab.frames, Policy("pco"))
    root_w = {f: len(root_entry(f, *best_root(tab.cols[f], ctx))) for f in m["group"]}
    arcs = {}
    for rel in m["relations"]:
        arcs.setdefault(rel["target"], []).append((ARC_W, tuple(rel["par"])))
    return root_w, arcs


def test_planner_greedy_trap():
    """trap: the frozen greedy planner is strictly worse than the frozen exact planner (real root bytes); the classic
    variants: greedy = exact (add3/mul3 by construction, hub/ring3 on these weights)."""
    for f in S.files("cycles"):
        m = S.PLANTED[f]
        root_w, arcs = _planner_inputs(f)
        tx, sx = solve_dp(root_w, arcs)
        tg, sg = solve_greedy(root_w, arcs)
        nx, ng = sum(1 for v in sx.values() if v >= 0), sum(1 for v in sg.values() if v >= 0)
        assert nx == m["max_rel"], (f, sx)
        if m["greedy_trap"]:
            A = 0
            assert sg[A] >= 0 and arcs[A][sg[A]][1] == (1, 2), (f, sg)          # greedy takes A <- (B, C) first
            assert sg[1] == -1 and sg[2] == -1, (f, sg)                         # ... and must keep B, C as roots
            assert sx[A] == -1 and sx[1] >= 0 and sx[2] >= 0, (f, sx)           # exact keeps A as a root
            assert tg - tx > 0.01 * sum(root_w.values()), (f, tx, tg, root_w)   # a clear margin, not a tie
        else:
            assert tx == tg and ng == nx, (f, tx, tg, sx, sg)


def _fake_report(fid, rels, F):
    fields = [dict(field=i, kind="root", bytes=10) for i in range(F) if i not in {r[0] for r in rels}]
    for t, fam, op, par, seg in rels:
        fields.append(dict(field=t, kind="rel", bytes=5,
                           inst=dict(fam=fam, op=op, tgt=t, par=list(par), seg=list(seg), rmap="ZULP")))
    return dict(file=fid, fields=fields, bytes=1000, roots_only_bytes=2000, mode=0, alternatives={})


def test_eval_helpers():
    import synthetic_eval as E
    f = "d8_T2-frame_s16_o0"
    m = S.PLANTED[f]
    good = _fake_report(f, [(7, "T2", "proj", (0, 1, 2, 3), ("frame",))], m["F"])
    r = E.planted_row(good, m)
    assert r["recovered_family"] and r["exact_structure"] and r["role_exact"]
    lvl = _fake_report(f, [(7, "T2", "proj", (0, 1, 2, 3), ("global",))], m["F"])
    r = E.planted_row(lvl, m)
    assert r["recovered_family"] and not r["exact_structure"]
    role = _fake_report(f, [(7, "T2", "proj", (1, 0, 3, 2), ("frame",))], m["F"])
    r = E.planted_row(role, m)
    assert r["exact_structure"] and not r["role_exact"]
    f0 = "d6_T0-none_s0_o0"
    r = E.planted_row(_fake_report(f0, [(5, "T0", "muldiv", (1, 0, 2), ("none",))], 8), S.PLANTED[f0])
    assert r["role_exact"]
    # permutation mapping: the twin's relation set equals the permuted set mapped back
    pf = "perm_d8_T2-frame_s16"
    pm = S.PLANTED[pf]
    inv = {old: new for new, old in enumerate(pm["perm"])}
    prep = _fake_report(pf, [(inv[7], "T2", "proj", tuple(inv[p] for p in (0, 1, 2, 3)), ("group", inv[8]))], pm["F"])
    trep = _fake_report(f, [(7, "T2", "proj", (0, 1, 2, 3), ("group", 8))], m["F"])
    assert E.relset(prep, back=lambda j: pm["perm"][int(j)]) == E.relset(trep)
    # cycle detection and topological order
    cyc = _fake_report("cyc_d6_add3", [(0, "T0", "add", (1, 2), ("none",)), (1, "T0", "sub", (0, 2), ("none",))], 8)
    assert not E.acyclic(cyc)
    ok = _fake_report("cyc_d6_add3", [(0, "T0", "add", (1, 2), ("none",))], 8)
    assert E.acyclic(ok)
    md, js = E.section(ROOT / "work" / "smoke" / "synthetic" / "__none__")
    assert md and js == {}


def _write_run(base, split, config, reps, exact=None):
    import json
    od = base / "synthetic" / split / config
    (od / "reports").mkdir(parents=True, exist_ok=True)
    for r in reps:
        (od / "reports" / f"{r['file']}.json").write_text(json.dumps(r), encoding="utf-8")
    ex = exact or {}
    rows = [dict(file=r["file"], exact=ex.get(r["file"], True)) for r in reps]
    (od / "verify.json").write_text(json.dumps(dict(files=len(rows), exact=sum(x["exact"] for x in rows), rows=rows)),
                                    encoding="utf-8")


def test_eval_gating_and_verdicts():
    """FREEZE/exactness gating and the met / NOT met verdicts, on hand-made reports in a temporary directory."""
    import tempfile
    import synthetic_eval as E
    dg = E.frozen_digest()
    assert dg and len(dg) == 64
    assert E.gate_reason({"freeze_digest": dg}, dict(per_file={"a": True}), "a", dg) is None
    assert E.gate_reason({}, dict(per_file={"a": True}), "a", dg) == "not frozen"
    assert E.gate_reason({"freeze_digest": dg}, None, "a", dg) == "not verified"
    assert E.gate_reason({"freeze_digest": dg}, dict(per_file={"a": False}), "a", dg) == "not exact"

    def rep(fid, rels, F):
        r = _fake_report(fid, rels, F)
        r["freeze_digest"] = dg
        return r

    def planted_rel(fid):
        m = S.PLANTED[fid]
        return [(m["target"], m["family"], m["op"], tuple(m["par"]), tuple(m["seg"]))]
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        nulls = [rep(f, [], S.PLANTED[f]["F"]) for f in S.files("null")]
        _write_run(base, "null", "slr-pco", nulls)
        perms = [rep(f, planted_rel(f), S.PLANTED[f]["F"]) for f in S.files("permuted")]
        twins = [rep(S.PLANTED[f]["twin"], planted_rel(S.PLANTED[f]["twin"]), S.PLANTED[f]["F"])
                 for f in S.files("permuted")]
        _write_run(base, "permuted", "slr-pco", perms)
        _write_run(base, "planted", "slr-pco", twins)
        md, js = E.section(base, ls=False)
        assert js["null"]["m4_zero_accepted"] and js["null"]["counted"] == 24
        assert js["permuted"]["h4_met"] and js["permuted"]["same_relations"] == 42, js["permuted"]
        assert js["planted"]["counted"] == 42 and not js["planted"]["h4_100pct_informational"]  # 42 of 168 present
        assert any("-> met**" in x for x in md if x.startswith("**H4"))
        # one null not frozen, one permuted not exact, one twin with another relation -> verdicts fail, files listed
        nulls[0]["freeze_digest"] = "0" * 64
        _write_run(base, "null", "slr-pco", nulls)
        _write_run(base, "permuted", "slr-pco", perms, exact={perms[0]["file"]: False})
        t1 = S.PLANTED[S.files("permuted")[1]]["twin"]
        twins[1] = rep(t1, [], S.PLANTED[t1]["F"])
        _write_run(base, "planted", "slr-pco", twins)
        md, js = E.section(base, ls=False)
        assert not js["null"]["m4_zero_accepted"] and js["null"]["counted"] == 23
        assert js["null"]["excluded"] == {nulls[0]["file"]: "not frozen"}
        assert not js["permuted"]["h4_met"] and js["permuted"]["counted"] == 41
        assert js["permuted"]["same_relations"] == 40 and js["permuted"]["excluded"][perms[0]["file"]] == "not exact"
        assert js["exactness"]["null/slr-pco"]["evaluable"] is False
        # A8: acyclic-by-construction note and the trap statistic
        cyc = [rep(f, [], S.PLANTED[f]["F"]) for f in S.files("cycles")]
        _write_run(base, "cycles", "slr-pco", cyc)
        md, js = E.section(base, ls=False)
        assert js["cycles"]["acyclic_by_construction"] and js["cycles"]["trap_tables"] == 3
        assert any("by construction" in x for x in md if x.startswith("Exact (subset-DP) plans acyclic"))


if __name__ == "__main__":
    bad = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.time()
            try:
                fn()
                print(f"PASS {name} ({time.time() - t0:.1f}s)", flush=True)
            except Exception as e:  # report, never hide
                bad += 1
                print(f"FAIL {name}: {e!r}", flush=True)
    sys.exit(1 if bad else 0)
