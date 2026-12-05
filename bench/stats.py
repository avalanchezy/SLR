"""Paired statistics (PROTOCOL 8) and baseline loading under the result-file conventions.

Library used by bench/make_tables.py (M7). Also a small CLI:
    python -B bench/stats.py <dataset> <split> <slr-config> [--refs a,b] [--results DIR] [--out FILE]
which prints (and with --out writes) the paired comparison of one SLR run against every exact baseline key.

Conventions (README / package contracts)
  results/<ds>/<split>/baselines/<name>.jsonl, one row per file:
      {"file", "n", <key>: bytes, <key>_exact: bool, optional <key>_widened: bool, "_<anything>": informational}
  failed file: {"file", "error"}; a null <key> (optionally with "_<key>_error"), "error_<codec>" or the B9 form
  "<key>_error": "..." + "<key>_exact": false (no size key) = failed key; the reason string is kept.
  Method keys: numeric value, not "_"-prefixed, not "*_exact", not "*_floats" (float columns only = informational),
  not one of n/raw/packets/points/scene/file/frames_bytes.
  A key is used for a file only when <key>_exact is True. False = non-exact (excluded, listed). Missing flag =
  unverified (excluded, listed): PROTOCOL 3.2 requires every baseline output to be decoded and compared bitwise.
  A row flag "_<prefix>_selfcheck_only": true (e.g. nuScenes alp_alprd: in-process self-check, never decoded in a
  fresh process) makes keys starting with <prefix> unverified. A row whose n differs from the SLR report's n is
  failed ('n mismatch'; PROTOCOL 3.3 same record set).
Statistics (PROTOCOL 8): per-file paired log-ratio log(slr/ref); percentile bootstrap (10,000 resamples of files,
seed 20261203) for the mean log-ratio and for the pooled ratio; two-sided Wilcoxon signed-rank; Holm-Bonferroni.
Savings: pooled (1 - sum slr / sum ref) and file-macro (mean over files of 1 - slr/ref); median paired saving;
wins/N (strict, slr < ref).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261203
N_BOOT = 10000
NON_METHOD = {"n", "raw", "packets", "points", "scene", "file", "frames_bytes", "virtual_encode_s", "F"}


# ----------------------------------------------------------------------------------------------- io helpers
def read_jsonl(p: Path):
    """Rows of a jsonl file; unreadable lines are counted, never fatal."""
    rows, bad = [], 0
    try:
        text = Path(p).read_text(encoding="utf-8")
    except Exception:
        return [], -1
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            if isinstance(r, dict):
                rows.append(r)
            else:
                bad += 1
        except Exception:
            bad += 1
    return rows, bad


def read_json(p: Path):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except Exception:
        return None


def is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def finite(o):
    """Deep copy with non-finite floats (NaN, +-Inf) mapped to None, numpy scalars to Python, sets/tuples to lists,
    so the result serialises with json.dumps(allow_nan=False) (strict JSON)."""
    if isinstance(o, dict):
        return {str(k): finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [finite(v) for v in o]
    if isinstance(o, set):
        return [finite(v) for v in sorted(o, key=str)]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, np.ndarray):
        return finite(o.tolist())
    if o is None or isinstance(o, (bool, int, str)):
        return o
    return str(o)


def dumps_finite(o, indent=1):
    return json.dumps(finite(o), indent=indent, allow_nan=False)


def is_method_key(k: str) -> bool:
    return not (k.startswith("_") or k.endswith("_exact") or k.endswith("_widened") or k.endswith("_floats")
                or k in NON_METHOD or "error" in k)


# ------------------------------------------------------------------------------------------------ SLR runs
def load_slr(ds, split, cfg, results=None):
    """Reports + verify.json of one run (no gating here; make_tables gates on COMPLETENESS)."""
    od = Path(results or ROOT / "results") / ds / split / cfg
    out = {}
    for p in sorted((od / "reports").glob("*.json")):
        r = read_json(p)
        if isinstance(r, dict) and "file" in r and is_num(r.get("bytes")):
            out[r["file"]] = dict(n=r.get("n"), bytes=r["bytes"])
    ver = read_json(od / "verify.json") if (od / "verify.json").exists() else None
    return out, ver


# ------------------------------------------------------------------------------------------------ baselines
SELFCHECK = re.compile(r"^_(.+)_selfcheck_only$")


def _err_text(r: dict, k: str):
    """Failure reason of key k in row r under the package conventions (B9: b9_<name>_error; generic: _<key>_error;
    B5: error_<codec> for the <codec>_plus_discrete key)."""
    for kk in (k + "_error", "_" + k + "_error", "error_" + k, "error_" + k.replace("_plus_discrete", "")):
        v = r.get(kk)
        if v not in (None, "", False):
            return str(v)
    return None


def _row_error(r: dict):
    v = r.get("error")
    return None if v in (None, "", False) else str(v)


def load_baselines(bdir: Path, expected=None, n_ref=None):
    """Load every baselines/*.jsonl under the conventions above.

    expected : expected file ids (files absent from a key's rows are listed as 'missing'); without it the union of
               the files in that jsonl is used, so a key absent from some rows is still listed.
    n_ref    : {fid: records} of the SLR reports; a baseline row whose n differs is FAILED for every key of that row
               ('n mismatch', PROTOCOL 3.3: same record set). Without n_ref, a file whose n differs between baseline
               jsonl files is failed in all of them ('n conflict').

    Returns dict(
      methods  {key: {fid: bytes}}           exact files only (used in comparisons)
      n        {fid: records}
      status   {key: dict(source, exact[], nonexact[], unverified[], failed[], widened[], missing[], reasons{fid: str})}
      info     {key: {fid: (bytes, exact)}}  *_floats keys (float columns only; informational, never methods)
      sources  {jsonl: dict(rows, bad_lines, files, error_rows[], duplicates, keys[])}
      conflicts [(key, first_source, other_source)]
      n_mismatch [(source, fid, row n, reference n, reference)]
    )
    Classification of (key, file), first match wins:
      row n != reference n                                  -> failed  ('n mismatch ...')
      size not numeric: row "error" / <key>_error / _<key>_error / error_<codec> -> failed (reason kept)
                        <key> present but null               -> failed ('null size')
                        only <key>_exact present (B9 failure) -> failed ('no size; <key>_exact=...')
      size numeric:     <key>_exact True and a row flag _<prefix>_selfcheck_only true with key starting <prefix>
                                                              -> unverified (in-process self-check only)
                        <key>_exact True -> exact; False -> nonexact; flag absent -> unverified
    """
    bdir = Path(bdir)
    methods, status, info, n, sources, conflicts, nmis = {}, {}, {}, {}, {}, [], []
    out = dict(methods=methods, n=n, status=status, info=info, sources=sources, conflicts=conflicts, n_mismatch=nmis)
    if not bdir.is_dir():
        return out
    parsed = []
    for p in sorted(bdir.glob("*.jsonl")):
        rows, bad = read_jsonl(p)
        last, dup = {}, 0
        for r in rows:
            fid = r.get("file") or r.get("scene")
            if fid is None:
                bad += 1
                continue
            fid = str(fid)
            if fid in last:
                dup += 1
            last[fid] = r  # appended re-runs: the last row of a file wins (duplicates are reported)
        parsed.append((p, rows, bad, last, dup))
    # ---- record-count cross-check (against the SLR reports, else across baseline files)
    nref = {str(f): int(v) for f, v in (n_ref or {}).items() if is_num(v)}
    seen_n = collections.defaultdict(set)
    for p, _, _, last, _ in parsed:
        for fid, r in last.items():
            if is_num(r.get("n")):
                seen_n[fid].add(int(r["n"]))
    bad_n = {}  # (source, fid) -> reason
    for p, _, _, last, _ in parsed:
        for fid, r in last.items():
            if not is_num(r.get("n")):
                continue
            rn = int(r["n"])
            if fid in nref:
                if rn != nref[fid]:
                    bad_n[(p.name, fid)] = f"n mismatch: row n={rn}, SLR n={nref[fid]}"
                    nmis.append((p.name, fid, rn, nref[fid], "SLR report"))
            elif len(seen_n[fid]) > 1:
                bad_n[(p.name, fid)] = f"n conflict across baseline files: {sorted(seen_n[fid])}"
                nmis.append((p.name, fid, rn, sorted(seen_n[fid]), "other baseline files"))
    for p, rows, bad, last, dup in parsed:
        err_files = {f: _row_error(r) for f, r in last.items() if _row_error(r) and not any(
            is_method_key(k) and is_num(v) for k, v in r.items())}
        keys = set()
        for fid, r in last.items():
            for k, v in r.items():
                if is_method_key(k) and (is_num(v) or v is None):
                    keys.add(k)
                elif (k.endswith("_exact") and not k.startswith("_") and k[:-6] and is_method_key(k[:-6])
                      and _err_text(r, k[:-6])):
                    keys.add(k[:-6])  # size-less failure convention (B9: b9_<name>_error + b9_<name>_exact false)
                elif k.endswith("_floats") and not k.startswith("_") and is_num(v):
                    info.setdefault(k, {})[fid] = (v, r.get(k + "_exact"))
                elif k.startswith("error_b") and v:
                    keys.add(k[len("error_"):] + "_plus_discrete")
            if is_num(r.get("n")) and (p.name, fid) not in bad_n:
                n.setdefault(fid, int(r["n"]))
        selfcheck = {f: [m.group(1) for kk, vv in r.items() if vv is True for m in [SELFCHECK.match(kk)] if m]
                     for f, r in last.items()}
        local = {}
        for k in sorted(keys):
            st = dict(source=p.name, exact=[], nonexact=[], unverified=[], failed=[], widened=[], missing=[],
                      reasons={})
            vals = {}
            for fid, r in last.items():
                v = r.get(k)
                e = r.get(k + "_exact")
                why = _err_text(r, k)
                if (p.name, fid) in bad_n and (is_num(v) or why or k + "_exact" in r):
                    st["failed"].append(fid)
                    st["reasons"][fid] = bad_n[(p.name, fid)]
                    continue
                if not is_num(v):
                    reason = (("row error: " + err_files[fid]) if fid in err_files else why
                              or ("null size" if k in r else None)
                              or (f"no size; {k}_exact={e}" if k + "_exact" in r else None))
                    if reason:
                        st["failed"].append(fid)
                        st["reasons"][fid] = reason[:300]
                    continue
                if r.get(k + "_widened"):
                    st["widened"].append(fid)
                sc = [pre for pre in selfcheck.get(fid, []) if k == pre or k.startswith(pre + "_")]
                if e is True and sc:
                    st["unverified"].append(fid)
                    st["reasons"][fid] = f"in-process self-check only (_{sc[0]}_selfcheck_only; no fresh decode)"
                elif e is True:
                    st["exact"].append(fid)
                    vals[fid] = v
                elif e is False:
                    st["nonexact"].append(fid)
                    st["reasons"][fid] = (why or "decoded != source")[:300]
                else:
                    st["unverified"].append(fid)
                    st["reasons"][fid] = f"no {k}_exact flag"
            exp = set(map(str, expected)) if expected is not None else set(last)
            seen = set(st["exact"]) | set(st["nonexact"]) | set(st["unverified"]) | set(st["failed"])
            st["missing"] = sorted(exp - seen)
            for f in st["missing"]:
                st["reasons"][f] = "no row for this file" if f not in last else f"key {k} absent from the row"
            local[k] = (st, vals)
        for k, (st, vals) in local.items():
            if k in status:  # same key in two files: keep the one with more exact files, report the conflict
                conflicts.append((k, status[k]["source"], st["source"]))
                if len(st["exact"]) <= len(status[k]["exact"]):
                    continue
            status[k] = st
            methods[k] = vals
        sources[p.name] = dict(rows=len(rows), bad_lines=bad, files=len(last), error_rows=sorted(err_files),
                               duplicates=dup, keys=sorted(local),
                               n_mismatch=sorted(f for (s, f) in bad_n if s == p.name))
    for st in status.values():
        for kk in ("exact", "nonexact", "unverified", "failed", "widened"):
            st[kk] = sorted(st[kk])
    return out


def oracle(methods: dict, members, files=None):
    """Per-file minimum over the EXACT values of the member keys present for that file.
    Returns ({fid: bytes}, {fid: argmin key}, {fid: [members not exact / not present]})."""
    members = list(members)
    fids = set(files) if files is not None else set().union(set(), *[set(methods.get(m, {})) for m in members])
    best, arg, partial = {}, {}, {}
    for f in fids:
        c = [(methods[m][f], m) for m in members if f in methods.get(m, {})]
        miss = [m for m in members if f not in methods.get(m, {})]
        if c:
            b, m = min(c)
            best[f], arg[f] = b, m
            if miss:
                partial[f] = miss
    return best, arg, partial


# ------------------------------------------------------------------------------------------------ statistics
def wilcoxon_p(x):
    """Two-sided Wilcoxon signed-rank p (scipy default zero handling); 1.0 when undefined."""
    x = np.asarray(x, float)
    if len(x) < 2 or not np.any(x != 0):
        return 1.0
    try:
        from scipy.stats import wilcoxon
        return float(wilcoxon(x).pvalue)
    except Exception:
        return float("nan")


def binom_sf_p(wins, N, p0):
    """Exact one-sided binomial p = P(X >= wins | N, p0) (H0: win probability <= p0)."""
    if N <= 0:
        return float("nan")
    from scipy.stats import binom
    return float(binom.sf(wins - 1, N, p0))


def paired(slr_b, ref_b, threshold=None, n_boot=N_BOOT, seed=SEED, n_rec=None):
    """Paired statistics for aligned per-file byte arrays (slr vs reference)."""
    s = np.asarray(slr_b, float)
    r = np.asarray(ref_b, float)
    N = len(s)
    if N == 0:
        return dict(N=0)
    lr = np.log(s / r)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, N, size=(n_boot, N))
    boot_mean = lr[idx].mean(axis=1)
    boot_pool = s[idx].sum(axis=1) / r[idx].sum(axis=1)
    lo, hi = np.percentile(boot_mean, [2.5, 97.5])
    plo, phi = np.percentile(boot_pool, [2.5, 97.5])
    pooled = float(s.sum() / r.sum())
    out = dict(N=N, slr_bytes=int(s.sum()), ref_bytes=int(r.sum()), pooled_ratio=pooled,
               pooled_ratio_ci95=[float(plo), float(phi)], pooled_saving=1 - pooled,
               macro_saving=float(np.mean(1 - s / r)), median_saving=float(1 - np.exp(np.median(lr))),
               mean_log_ratio=float(lr.mean()), mean_log_ratio_ci95=[float(lo), float(hi)],
               ratio_geo=float(np.exp(lr.mean())), ratio_geo_ci95=[float(np.exp(lo)), float(np.exp(hi))],
               wins=int((lr < 0).sum()), ties=int((lr == 0).sum()), losses=int((lr > 0).sum()),
               wilcoxon_p=wilcoxon_p(lr), boot=dict(n=n_boot, seed=seed, kind="percentile, files resampled"))
    if n_rec is not None:
        nn = float(np.sum(n_rec))
        out.update(records=int(nn), slr_B_per_rec=float(s.sum() / nn) if nn else None,
                   ref_B_per_rec=float(r.sum() / nn) if nn else None)
    if threshold is not None:
        d = lr - math.log(threshold)
        out.update(threshold=threshold, wilcoxon_p_vs_threshold=wilcoxon_p(d),
                   files_at_or_below_threshold=int((d <= 0).sum()))
    return out


def paired_dict(slr: dict, ref: dict, threshold=None, n=None, files=None):
    """paired() over the files present (exact) in both dicts; also returns the files used."""
    both = sorted(set(slr) & set(ref) if files is None else set(files) & set(slr) & set(ref))
    fs = [f for f in both if is_num(slr[f]) and is_num(ref[f]) and slr[f] > 0 and ref[f] > 0]
    st = paired([slr[f] for f in fs], [ref[f] for f in fs], threshold,
                n_rec=[n[f] for f in fs] if n and fs and all(n.get(f) for f in fs) else None)
    st["files"] = fs
    if len(fs) < len(both):  # a zero / non-numeric size has no log-ratio: never paired, always listed
        st["nonpositive"] = sorted(set(both) - set(fs))
    return st


def clustered(slr: dict, ref: dict, cluster_of, threshold=None):
    """Cluster-level paired statistics: bytes summed per cluster (e.g. TruckScenes scene) before pairing."""
    fs = sorted(set(slr) & set(ref))
    S, R = collections.Counter(), collections.Counter()
    for f in fs:
        c = cluster_of(f)
        S[c] += slr[f]
        R[c] += ref[f]
    cs = sorted(S)
    st = paired([S[c] for c in cs], [R[c] for c in cs], threshold)
    st["clusters"] = len(cs)
    st["files"] = fs
    return st


def holm(ps):
    """Holm-Bonferroni step-down adjusted p-values (None/NaN treated as 1)."""
    ps = [1.0 if (p is None or not math.isfinite(p)) else float(p) for p in ps]
    m = len(ps)
    order = np.argsort(ps, kind="stable")
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def table(ds, split, cfg, refs=None, results=None):
    """SLR run vs every exact baseline key (or refs) of one split; ungated helper for the CLI."""
    res = Path(results or ROOT / "results")
    slr, ver = load_slr(ds, split, cfg, res)
    ok = {r["file"] for r in (ver or {}).get("rows", []) if r.get("exact") is True}
    sb = {f: v["bytes"] for f, v in slr.items() if f in ok}
    nrec = {f: v["n"] for f, v in slr.items()}
    B = load_baselines(res / ds / split / "baselines", expected=sorted(slr), n_ref=nrec)
    keys = refs or sorted(B["methods"])
    rows = {}
    for k in keys:
        if not B["methods"].get(k):
            stt = B["status"].get(k)
            rows[k] = dict(N=0, note="not run" if stt is None else "no exact rows: " + ", ".join(
                f"{kk} {len(stt[kk])}" for kk in ("nonexact", "unverified", "failed", "missing") if stt[kk]))
            continue
        st = paired_dict(sb, B["methods"][k], n=nrec)
        st.pop("files", None)
        st["status"] = {kk: len(v) for kk, v in B["status"][k].items() if isinstance(v, list)}
        rows[k] = st
    return dict(dataset=ds, split=split, config=cfg, slr_files=len(slr), slr_exact=len(ok),
                verify_files=(ver or {}).get("files"), verify_exact=(ver or {}).get("exact"), seed=SEED,
                n_boot=N_BOOT, refs=rows)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("dataset")
    a.add_argument("split")
    a.add_argument("config")
    a.add_argument("--refs", default="")
    a.add_argument("--results", default=str(ROOT / "results"))
    a.add_argument("--out", default="", help="write the json here (nothing is written by default)")
    a = a.parse_args()
    t = table(a.dataset, a.split, a.config, [r for r in a.refs.split(",") if r] or None, a.results)
    for k, v in t["refs"].items():
        if v.get("N"):
            print(f"{k:34s} N={v['N']:4d} pooled={v['pooled_ratio']:.4f} macro_saving={v['macro_saving']:+.4f} "
                  f"median_saving={v['median_saving']:+.4f} wins={v['wins']}/{v['N']} p={v['wilcoxon_p']:.2e}")
        else:
            print(f"{k:34s} N=0 ({v.get('note', '')})")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(dumps_finite(t), encoding="utf-8")


if __name__ == "__main__":
    main()
