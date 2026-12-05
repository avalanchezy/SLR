"""Encode every file of a dataset split with an SLR configuration; write archives + per-file reports.

python -B bench/run_slr.py <dataset> <split> <config> [--workers 8] [--limit N] [--files a,b] [--program P]
                           [--require-freeze] [--cfg JSON] [--out-root DIR]
configs: slr-zstd | slr-pco | slr-l1-zstd | slr-l1-pco | slr-greedy-pco | slr-mschema-pco | slr-mschema-zstd |
         slr-radial-pco (program-driven, like mschema: pass --program)
Exactness is verified afterwards in a separate process (bench/verify.py).

Completeness (audit 2026-12-03):
- A full run (no --files / --limit) first removes the config's stale archives/, reports/ and every file derived
  from them (verify.json, c_kernel*.json, tierb.json, stats.json), so no earlier run can survive into the tables.
- results/<ds>/<split>/<config>/run_manifest.json records the expected file list (registry.list_files), the freeze
  digest at start and end, the arguments, library versions, start/end time, per-file status and archive sha256, and
  the exit status. It is rewritten atomically after every file, so a crash leaves status "running"/"failed".
  A partial run (--files / --limit) never cleans; it is appended to the existing manifest's "runs" list
  (or creates a manifest with mode "partial").
- A partial run into an existing manifest must use the same settings as the manifest's first run (config_def,
  --cfg overrides, program sha256, --require-freeze, freeze digest, library versions); otherwise it is refused
  (exit 2, nothing touched). --allow-mixed overrides the refusal and marks the manifest mode "mixed" (never
  complete), so a set encoded with mixed settings can never pass as one full run (review 2026-12-03).
- Each report stores the archive's sha256 (archive_sha256), the --cfg overrides and the program file's sha256.
- A failing file no longer aborts the pool: it is recorded (manifest "failed", no archive/report left behind for
  it) and the process exits 1 after the remaining files. --require-freeze also refuses a non-empty --cfg and a
  pco policy without pcodec.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import platform
import socket
import sys
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "adapters"))
sys.path.insert(0, str(ROOT / "bench"))

CONFIGS = {
    "slr-zstd": dict(policy="zstd", relations=True),
    "slr-pco": dict(policy="pco", relations=True),
    "slr-l1-zstd": dict(policy="zstd", relations=False),
    "slr-l1-pco": dict(policy="pco", relations=False),
    "slr-greedy-pco": dict(policy="pco", relations=True, planner="greedy"),
    "slr-mschema-pco": dict(policy="pco", relations=True, mschema=True),
    "slr-mschema-zstd": dict(policy="zstd", relations=True, mschema=True),
    # B9 / H1(a): fixed-x collinear (radial) control in SLR's own layout = SLR-L1 roots + one fixed program arc
    "slr-radial-pco": dict(policy="pco", relations=True, mschema=True),
    # Secondary radial collinear control (XOR residual only), config/programs/nuscenes_collinear.json
    "slr-collinear-pco": dict(policy="pco", relations=True, mschema=True),
}
MANIFEST = "run_manifest.json"
# files derived from a run's archives/reports; removed together with them before a full re-run
DERIVED = ("verify.json", "c_kernel.json", "c_kernel_*.json", "tierb.json", "stats.json")
RESULTS = ROOT / "results"
# run settings that must agree between every run recorded in one manifest (review 2026-12-03)
SETTING_KEYS = ("config_def", "cfg_overrides", "program_sha256", "require_freeze", "freeze_digest_start")
VERSION_KEYS = ("python", "numpy", "zstandard", "pcodec", "scipy", "h5py")


def run_settings(run: dict) -> dict:
    """The settings of one manifest run that determine the archives (compared across runs of one manifest)."""
    s = {k: run.get(k) for k in SETTING_KEYS}
    s["versions"] = {k: (run.get("versions") or {}).get(k) for k in VERSION_KEYS}
    return s


def settings_diff(a: dict, b: dict) -> list:
    return sorted(k for k in set(a) | set(b) if json.dumps(a.get(k), sort_keys=True) != json.dumps(b.get(k), sort_keys=True))


def out_dir(dataset, split, config, root=None):
    return Path(root or RESULTS) / dataset / split / config


def now_iso():
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_write(path: Path, data: bytes, retries: int = 20):
    """Write next to the target, then os.replace (atomic on NTFS/ext4). Retries while a reader holds the file."""
    path = Path(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    for k in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if k == retries - 1:
                raise
            time.sleep(0.25)


def atomic_json(path: Path, obj):
    atomic_write(path, json.dumps(obj, indent=1).encode("utf-8"))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def lib_versions():
    from importlib import metadata
    out = dict(python=sys.version.split()[0], platform=platform.platform(), host=socket.gethostname())
    for pkg in ("numpy", "zstandard", "pcodec", "h5py", "scipy"):
        try:
            out[pkg] = metadata.version(pkg)
        except Exception:
            out[pkg] = None
    return out


def work(args):
    dataset, split, config, fid, cfg_over, program_path, root = args
    od = out_dir(dataset, split, config, root)
    arc_p = od / "archives" / f"{fid}.slr"
    rep_p = od / "reports" / f"{fid}.json"
    try:
        import registry
        from slr.backends import Policy
        from slr.encoder import encode_table
        c = CONFIGS[config]
        # a re-encode attempt must never leave an older archive/report of this file behind
        arc_p.unlink(missing_ok=True)
        rep_p.unlink(missing_ok=True)
        t0 = time.time()
        table = registry.load(dataset, split, fid)
        t_load = time.time() - t0
        program = None
        if c.get("mschema"):
            from make_program import load_program
            program = load_program(program_path)
        buf, rep = encode_table(table, Policy(c["policy"]), cfg=cfg_over, relations=c["relations"],
                                planner=c.get("planner", "exact"), program=program)
        sha = hashlib.sha256(buf).hexdigest()
        atomic_write(arc_p, buf)
        from freeze import current_digest
        rep.update(file=fid, dataset=dataset, split=split, config=config, raw_bytes=table.bytes_raw(),
                   load_seconds=round(t_load, 2), freeze_digest=current_digest(),
                   archive_sha256=sha, cfg_overrides=cfg_over,
                   program=(str(program_path) if c.get("mschema") else None),
                   program_sha256=(sha256_file(Path(program_path)) if c.get("mschema") else None))
        atomic_json(rep_p, rep)
        return dict(file=fid, ok=True, n=rep["n"], bytes=rep["bytes"], roots=rep["roots_only_bytes"],
                    seconds=rep["seconds"], sha256=sha)
    except Exception as e:  # recorded, never hidden; the other files continue
        for p in (arc_p, rep_p):
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass
        tb = traceback.format_exc(limit=6)
        return dict(file=fid, ok=False, error=f"{type(e).__name__}: {e}", traceback=tb[-2000:])


def clean_for_full_run(od: Path):
    """Remove every archive/report of this config and the files derived from them. Returns counts."""
    n_a = n_r = n_d = 0
    for p in (od / "archives").glob("*") if (od / "archives").exists() else []:
        if p.is_file():
            p.unlink()
            n_a += 1
    for p in (od / "reports").glob("*") if (od / "reports").exists() else []:
        if p.is_file():
            p.unlink()
            n_r += 1
    for pat in DERIVED:
        for p in od.glob(pat):
            if p.is_file():
                p.unlink()
                n_d += 1
    return n_a, n_r, n_d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("split")
    ap.add_argument("config")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--files", default="")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--program", default="")
    ap.add_argument("--require-freeze", action="store_true")
    ap.add_argument("--out-root", default="", help="results root (default <project>/results; smoke tests only)")
    ap.add_argument("--allow-mixed", action="store_true",
                    help="accept a partial run whose settings differ from the existing manifest (mode becomes 'mixed')")
    a = ap.parse_args()
    if a.config not in CONFIGS:
        raise SystemExit(f"unknown config {a.config}; known: {sorted(CONFIGS)}")
    c = CONFIGS[a.config]
    cfg_over = json.loads(a.cfg)
    from freeze import current_digest
    frozen = (ROOT / "config" / "FREEZE.sha256").read_text().strip()
    digest_start = current_digest()
    if a.require_freeze:
        if digest_start != frozen:
            raise SystemExit("code/config differ from FREEZE; refusing a held-out run")
        if cfg_over:
            raise SystemExit(f"--cfg {a.cfg} overrides the frozen discovery configuration; refusing a held-out run")
        print("FREEZE", frozen, flush=True)
    if c["policy"] == "pco":
        from slr.backends import HAVE_PCO
        if not HAVE_PCO:
            raise SystemExit("pcodec is not importable but the config needs the pco back-end; refusing")
    program_sha = None
    if c.get("mschema"):
        if not a.program or not Path(a.program).is_file():
            raise SystemExit(f"{a.config} needs --program <program.json>; got {a.program!r}")
        program_sha = sha256_file(Path(a.program))
    import registry
    registry_files = registry.list_files(a.dataset, a.split)
    files = list(registry_files)
    requested_unknown = []
    if a.files:
        want = [w for w in a.files.split(",") if w]
        requested_unknown = sorted(set(want) - set(files))
        if requested_unknown:
            print("WARNING requested files not in registry.list_files:", requested_unknown, flush=True)
        files = [f for f in files if f in set(want)]
    if a.limit:
        files = files[: a.limit]
    full = not a.files and not a.limit
    root = a.out_root or None
    od = out_dir(a.dataset, a.split, a.config, root)
    od.mkdir(parents=True, exist_ok=True)
    mpath = od / MANIFEST

    if full:
        n_a, n_r, n_d = clean_for_full_run(od)
        mpath.unlink(missing_ok=True)
        if n_a or n_r or n_d:
            print(f"CLEANED stale archives={n_a} reports={n_r} derived={n_d}", flush=True)
    (od / "archives").mkdir(parents=True, exist_ok=True)
    (od / "reports").mkdir(parents=True, exist_ok=True)

    run = dict(run=0, mode="full" if full else "partial", argv=sys.argv[1:], start=now_iso(), end=None,
               status="running", exit_status=None, workers=a.workers, limit=a.limit, files_arg=a.files,
               requested=(None if full else files), requested_unknown=requested_unknown,
               require_freeze=a.require_freeze, frozen_sha256=frozen, freeze_digest_start=digest_start,
               freeze_digest_end=None, cfg_overrides=cfg_over, config_def=c,
               program=(str(a.program) if c.get("mschema") else None), program_sha256=program_sha,
               versions=lib_versions(), n_ok=0, n_failed=0)
    man = None
    if not full and mpath.exists():
        try:
            man = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception as e:  # an unreadable manifest is never silently replaced by a fresh partial one
            raise SystemExit(f"existing {mpath} is unreadable ({e!r}); refusing a partial run (run the full split)")
    if man is not None and man.get("runs"):
        diff = settings_diff(run_settings(man["runs"][0]), run_settings(run))
        if diff and man.get("mode") != "mixed":
            if not a.allow_mixed:
                print(f"MIXED-SETTINGS refusing: this partial run differs from run 0 of {mpath} in {diff}; "
                      f"re-run the full split, or pass --allow-mixed (manifest mode becomes 'mixed', never complete)",
                      flush=True)
                raise SystemExit(2)
            print(f"WARNING --allow-mixed: settings differ in {diff}; manifest mode set to 'mixed'", flush=True)
            man["mode"] = "mixed"
            man.setdefault("mixed_settings", []).append(dict(run=len(man["runs"]), differs_in=diff))
    if man is None:
        man = dict(schema="slr-run-manifest/1", dataset=a.dataset, split=a.split, config=a.config,
                   mode="full" if full else "partial", expected_files=(list(registry_files) if full else []),
                   registry_files_n=len(registry_files), files={}, runs=[], status="running", complete=False)
    run["run"] = len(man["runs"])
    man["runs"].append(run)
    if not full and man["mode"] == "partial":
        man["expected_files"] = sorted(set(man["expected_files"]) | set(files))
    for f in files:
        man["files"][f] = dict(status="pending", run=run["run"])

    def finish_manifest(exit_status, status):
        run.update(end=now_iso(), exit_status=exit_status, status=status, freeze_digest_end=current_digest())
        exp = man["expected_files"]
        all_ok = bool(exp) and all(man["files"].get(f, {}).get("status") == "ok" for f in exp)
        man["complete"] = bool(man["mode"] == "full" and all_ok)  # every expected file encoded by a finished run
        man["status"] = status if status != "ok" else ("ok" if all_ok else "incomplete")
        man["freeze_digest_end"] = run["freeze_digest_end"]
        atomic_json(mpath, man)

    atomic_json(mpath, man)
    jobs = [(a.dataset, a.split, a.config, f, cfg_over, a.program, root) for f in files]
    tot_n = tot_b = tot_r = 0
    failed = []
    t0 = time.time()
    try:
        with Pool(a.workers) as pool:
            for res in pool.imap_unordered(work, jobs):
                fid = res["file"]
                if res["ok"]:
                    n, b, r, s = res["n"], res["bytes"], res["roots"], res["seconds"]
                    tot_n += n
                    tot_b += b
                    tot_r += r
                    man["files"][fid] = dict(status="ok", run=run["run"], bytes=b, n=n, archive_sha256=res["sha256"],
                                             encode_seconds=s)
                    run["n_ok"] += 1
                    print(f"{fid} n={n} B/rec={b / max(n, 1):.4f} rootsonly={r / max(n, 1):.4f} {s}s", flush=True)
                else:
                    failed.append(fid)
                    man["files"][fid] = dict(status="failed", run=run["run"], error=res["error"])
                    run["n_failed"] += 1
                    print(f"{fid} FAILED {res['error']}\n{res.get('traceback', '')}", flush=True)
                atomic_json(mpath, man)
    except BaseException as e:
        finish_manifest(1, "interrupted" if isinstance(e, KeyboardInterrupt) else "failed")
        raise
    print(f"TOTAL files={len(files)} n={tot_n} bytes={tot_b} B/rec={tot_b / max(tot_n, 1):.4f} "
          f"rootsonly={tot_r / max(tot_n, 1):.4f} wall={time.time() - t0:.0f}s", flush=True)
    if failed:
        print(f"FAILED {len(failed)} files: {sorted(failed)}", flush=True)
        finish_manifest(1, "failed")
        raise SystemExit(1)
    finish_manifest(0, "ok")
    print(f"MANIFEST {mpath} status={man['status']} complete={man['complete']}", flush=True)


if __name__ == "__main__":
    main()
