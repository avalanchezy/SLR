"""Separate-process exactness check: decode every archive of a run and compare bitwise with the source.

python -B bench/verify.py <dataset> <split> <config> [--workers 8] [--out-root DIR] [--allow-partial]
Writes results/<dataset>/<split>/<config>/verify.json with the exactness count.

Exactness of one file (check()): slr.codec.equal (n, F, dtype and every column word bitwise; the frame table's
presence and values, compared as int64 because the archive stores the segment table as integers, not its source dtype)
AND the field names (codec.equal does not compare names; review 2026-12-03). check() returns names_ok as well.

Besides the bitwise check (fresh Pool processes, source reloaded through the adapter) it checks completeness:
- archive set == report set, always;
- archive set == expected list: the run manifest's expected_files (run_slr.py, mode "full"), or, for a run without
  a manifest (legacy / run_ablation.py), registry.list_files(dataset, split). A partial-mode manifest only requires
  its requested files to be present (extra archives are listed); --allow-partial relaxes the legacy check the same way;
- the manifest status is "ok" (encode finished without failures) and its mode is not "mixed" (run_slr --allow-mixed);
- one run = one set of settings: every manifest run has the same config_def, --cfg overrides, program sha256,
  --require-freeze, freeze digest and library versions, and the reports agree on config, program_sha256 and
  cfg_overrides (catches manifests written before run_slr.py refused mixed partial re-runs);
- sha256 of every archive == the report's archive_sha256 and the manifest's entry (when recorded), and the report's
  byte count == the archive size.
An expected file without an archive gets a row with exact=false, so `exact` < `files` shows the gap in every table.
The decoder's freeze digest (bench/freeze.py, computed at start and end) and the reports' digests are recorded.
Exit status: 0 only if every file is exact and every check above passes; 1 otherwise.
"""
from __future__ import annotations

import argparse
import collections
import datetime as _dt
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "adapters"))
sys.path.insert(0, str(ROOT / "bench"))


def atomic_json(path: Path, obj, retries: int = 20):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    for k in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if k == retries - 1:
                raise
            time.sleep(0.25)


SETTING_KEYS = ("config_def", "cfg_overrides", "program_sha256", "require_freeze", "freeze_digest_start")
VERSION_KEYS = ("python", "numpy", "zstandard", "pcodec", "scipy", "h5py")


def settings_problems(man, rep, config):
    """Differences in run settings across manifest runs and across reports (same rule as bench/completeness.py)."""
    out = []
    runs = (man or {}).get("runs", [])

    def canon(v):
        return json.dumps(v, sort_keys=True)
    if runs:
        sets = [{k: r.get(k) for k in SETTING_KEYS} | {"versions": {k: (r.get("versions") or {}).get(k)
                                                                    for k in VERSION_KEYS}} for r in runs]
        differ = sorted(k for k in sets[0] if len({canon(s.get(k)) for s in sets}) > 1)
        if differ:
            out.append(f"manifest runs differ in {differ} (mixed settings)")
    cfgs = sorted({str(r.get("config")) for r in rep.values() if r.get("config") not in (None, config)})
    if cfgs:
        out.append(f"reports of another config: {cfgs}")
    for k in ("program_sha256", "cfg_overrides"):
        vals = {canon(r.get(k)) for r in rep.values() if k in r}
        if len(vals) > 1:
            out.append(f"reports differ in {k}: {len(vals)} values")
    return out


def check(args):
    dataset, split, config, path = args
    import registry
    from slr.codec import decode, equal
    fid = Path(path).stem
    buf = Path(path).read_bytes()
    t0 = time.time()
    names_ok = None
    try:
        back = decode(buf)
        dec_s = time.time() - t0
        src = registry.load(dataset, split, fid)
        names_ok = [str(x) for x in src.names] == [str(x) for x in back.names]
        ok = equal(src, back) and names_ok
        err = "" if ok or names_ok else f"field names differ: {list(back.names)[:8]} != {list(src.names)[:8]}"
    except Exception as e:  # report, never hide
        ok, dec_s, err = False, time.time() - t0, repr(e)
    return dict(file=fid, exact=bool(ok), bytes=len(buf), decode_seconds=round(dec_s, 3),
                sha256=hashlib.sha256(buf).hexdigest(), error=err, names_ok=names_ok)


def _check_pid(args):  # check() keeps its return keys (bench/run_ablation_b.py imports it); pid recorded here
    r = check(args)
    r["pid"] = os.getpid()
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("split")
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out-root", default="", help="results root (default <project>/results; smoke tests only)")
    ap.add_argument("--allow-partial", action="store_true",
                    help="without a full-run manifest, accept an archive set that is a subset of the expected list")
    a = ap.parse_args()
    from freeze import current_digest
    frozen = (ROOT / "config" / "FREEZE.sha256").read_text().strip()
    dig_start = current_digest()
    started = _dt.datetime.now().astimezone().isoformat(timespec="seconds")
    od = Path(a.out_root or (ROOT / "results")) / a.dataset / a.split / a.config
    archives = sorted((od / "archives").glob("*.slr"))
    arc_set = {p.stem for p in archives}
    rep = {}
    rep_err = {}
    for p in sorted((od / "reports").glob("*.json")):
        try:
            rep[p.stem] = json.loads(p.read_text(encoding="utf-8"))
        except Exception as e:
            rep_err[p.stem] = repr(e)
    rep_set = set(rep) | set(rep_err)
    mpath = od / "run_manifest.json"
    man = json.loads(mpath.read_text(encoding="utf-8")) if mpath.exists() else None
    if man is not None:
        mode = man.get("mode", "full")
        expected = list(man.get("expected_files", []))
    else:
        import registry
        mode = "legacy"
        expected = list(registry.list_files(a.dataset, a.split))
    exp_set = set(expected)

    jobs = [(a.dataset, a.split, a.config, str(p)) for p in archives]
    with Pool(a.workers) as pool:  # fresh processes: nothing is shared with the encoder
        rows = sorted(pool.map(_check_pid, jobs), key=lambda r: r["file"])
    pids = {r.pop("pid") for r in rows}

    problems = []
    missing = sorted(exp_set - arc_set)       # expected but no archive
    extra = sorted(arc_set - exp_set)         # archive not in the expected list
    arc_no_rep = sorted(arc_set - rep_set)
    rep_no_arc = sorted(rep_set - arc_set)
    # full manifest / legacy: archive set must equal the expected list; partial manifest: requested files present;
    # legacy with --allow-partial: any subset is accepted (missing/extra are listed only)
    need_all = mode in ("full", "partial") or not a.allow_partial
    no_extra = mode == "full" or (mode == "legacy" and not a.allow_partial)
    if arc_no_rep:
        problems.append(f"archives without report: {arc_no_rep[:10]}")
    if rep_no_arc:
        problems.append(f"reports without archive: {rep_no_arc[:10]}")
    if rep_err:
        problems.append(f"unreadable reports: {sorted(rep_err)[:10]}")
    if missing and need_all:
        problems.append(f"expected files without archive ({len(missing)}): {missing[:10]}")
    if extra and no_extra:
        problems.append(f"archives not in the expected list ({len(extra)}): {extra[:10]}")
    if man is not None and man.get("status") != "ok":
        problems.append(f"run manifest status is {man.get('status')!r}, not 'ok'")
    if mode == "mixed":
        problems.append(f"run manifest mode is 'mixed' (runs with different settings: {man.get('mixed_settings')})")
    settings_bad = settings_problems(man, rep, a.config)
    problems += settings_bad
    if not archives:
        problems.append("no archives")

    sha_mismatch, bytes_mismatch, sha_checked = [], [], 0
    mfiles = (man or {}).get("files", {})
    for r in rows:
        rp = rep.get(r["file"])
        r["report_bytes_match"] = None if rp is None else (rp.get("bytes") == r["bytes"])
        rsha = rp.get("archive_sha256") if rp else None
        msha = mfiles.get(r["file"], {}).get("archive_sha256")
        r["report_sha256_match"] = None if rsha is None else (rsha == r["sha256"])
        r["manifest_sha256_match"] = None if msha is None else (msha == r["sha256"])
        if rsha is not None or msha is not None:
            sha_checked += 1
        if r["report_sha256_match"] is False or r["manifest_sha256_match"] is False:
            sha_mismatch.append(r["file"])
        if r["report_bytes_match"] is False:
            bytes_mismatch.append(r["file"])
    if sha_mismatch:
        problems.append(f"archive sha256 differs from report/manifest: {sha_mismatch[:10]}")
    if bytes_mismatch:
        problems.append(f"report bytes differ from archive size: {bytes_mismatch[:10]}")
    for f in (missing if need_all else []):  # an expected file without an archive counts as non-exact
        rows.append(dict(file=f, exact=False, bytes=None, decode_seconds=None, sha256=None,
                         error="archive missing", names_ok=None, report_bytes_match=None, report_sha256_match=None,
                         manifest_sha256_match=None))
    rows.sort(key=lambda r: r["file"])
    n_ok = sum(bool(r["exact"]) for r in rows)
    bad = [r for r in rows if not r["exact"]]
    if bad:
        problems.append(f"non-exact files ({len(bad)}): {[r['file'] for r in bad][:10]}")
    dig_end = current_digest()
    rep_digests = collections.Counter(r.get("freeze_digest", "?") for r in rep.values())
    complete = (not missing) and (not extra) and (not arc_no_rep) and (not rep_no_arc) and bool(archives) \
        and (man is None or man.get("status") == "ok") and mode in ("full", "legacy") and not settings_bad
    out = dict(dataset=a.dataset, split=a.split, config=a.config, files=len(rows), exact=n_ok,
               mode=mode, expected=len(expected), archives=len(archives), reports=len(rep_set),
               missing_archives=missing, extra_archives=extra, archives_without_report=arc_no_rep,
               reports_without_archive=rep_no_arc, sha256_checked=sha_checked, sha256_mismatch=sha_mismatch,
               bytes_mismatch=bytes_mismatch, manifest_status=(man or {}).get("status"),
               manifest_complete=(man or {}).get("complete"), complete=bool(complete), settings_problems=settings_bad,
               ok=not problems, problems=problems, frozen_sha256=frozen, decoder_digest_start=dig_start,
               decoder_digest_end=dig_end, decoder_frozen=(dig_start == dig_end == frozen),
               report_digests=dict(rep_digests), reports_frozen=(set(rep_digests) == {frozen}),
               checks="n, F, dtypes, column words bitwise (slr.codec.equal); frame table presence + values as int64 "
                      "(the archive stores the segment table as integers, not its source dtype); field names",
               workers=a.workers, worker_pids=len(pids), started=started,
               finished=_dt.datetime.now().astimezone().isoformat(timespec="seconds"), rows=rows)
    od.mkdir(parents=True, exist_ok=True)
    atomic_json(od / "verify.json", out)
    print(f"EXACT {n_ok}/{len(rows)}", "FAILURES:" if bad else "", [(r['file'], r['error']) for r in bad][:10])
    print(f"SETCHECK mode={mode} expected={len(expected)} archives={len(archives)} reports={len(rep_set)} "
          f"missing={len(missing)} extra={len(extra)} sha_checked={sha_checked} sha_mismatch={len(sha_mismatch)} "
          f"complete={complete} decoder_frozen={out['decoder_frozen']}", flush=True)
    if problems:  # the tag contains "EXACT" so run_all.sh's grep copies it into the pipeline log
        print("VERIFY FAILED [EXACT/SETCHECK]:", "; ".join(problems), flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
