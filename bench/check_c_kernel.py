"""G3 / A11 / A12 Tier A: decode the archives of a run with the C kernel (WSL) and compare the whole decoded table with
the source bitwise: n, F, dtype codes, field names, the frame table (presence + values) and every column's words.

python -B bench/check_c_kernel.py <dataset> <split> <config> [--reps 5] [--warmup 1] [--exact-only] [--pin 2]
        [--variant ref|negctl-fma|negctl-libm] [--files a,b] [--sample K] [--limit N] [--timeout 3600]
        [--out PATH] [--timing-out PATH] [--results-root DIR] [--tmp DIR]
        [--max-host-cpu 20] [--max-wsl-load 1.5] [--force-timing]

ref (default): c/build/slr_decode (c/build.sh: -O2 -ffp-contract=off -fno-fast-math, in-house trig).
  Writes results/<ds>/<split>/<config>/c_kernel.json. g3_pass (G3) is true only if (a) the C rows cover exactly the
  run's expected file list (run_manifest.json expected_files of a full run, else registry.list_files) - so --files /
  --sample / --limit never give g3_pass; (b) verify.json says the Python check of the same run is complete (new
  format: ok and complete; legacy format: exact == files == expected, rows == expected); (c) every file is exact in C
  (n, F, dtypes, names, frames, words) and in Python, with the archive sha256 equal to verify.json's row; (d) the
  freeze digest equals config/FREEZE.sha256. The reasons for a false g3_pass are listed in g3_fail_reasons.
  Unless --exact-only: Tier A timing (PROTOCOL 4.3) = 1 warm-up +
  5 timed in-memory decodes per file, single thread pinned with `taskset -c <pin>`, median and IQR per file, written
  also as results/<ds>/<split>/timing/<codec>.jsonl (codec "slr-zstd-c" for slr-zstd; compress fields are null:
  the encoder is Python, Tier B). Timing rows are written only for files that decoded exactly.
  Idle gate: before timing, the Windows host CPU (psutil, 3 s sample) and the WSL 1-min load average are measured;
  if either is above --max-host-cpu / --max-wsl-load the run falls back to exactness only (timing_skipped in the
  json, the timing jsonl is left untouched) unless --force-timing. Every timing row carries its own load record
  (host CPU % during that file's repeats, host CPU / WSL load at start and end of the run), the binary sha256, the
  archive sha256 and a timestamp, so a row is self-describing (bench/completeness.py checks it against the archives).
negctl-fma / negctl-libm (A11 negative controls, c/build_negctl.sh): exactness only; writes c_kernel_<variant>.json
  with per-field mismatched-word counts. --sample K picks K evenly spaced archives.
A stale output file is deleted at start; the json is rewritten atomically after every archive (status "running",
then "done"). A timeout, crash or parse error of one archive is recorded as a non-exact row; the loop continues.
Archives that use the pcodec back-end are skipped and counted (the C kernel covers SLR-zstd, PROTOCOL 4.3).
Exit status (ref): 1 if any non-skipped file is not exact, or if a whole-run check (no --files/--sample/--limit)
does not reach g3_pass; 0 otherwise. negctl variants exit 0 when every sampled archive ran.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "adapters"))
sys.path.insert(0, str(ROOT / "bench"))
VARIANTS = {"ref": ("build", "slr_decode"), "negctl-fma": ("build_negctl", "slr_decode_fma"),
            "negctl-libm": ("build_negctl", "slr_decode_libm"),
            # C reference decoder + pcodec back-end (cpp/build.sh); decodes SLR-pco archives. Outputs: pass --out and
            # --timing-out under results_cpp/ (never the G3 files in results/)
            "pco": ("../cpp/build_dec", "slr_decode_pco")}
DTS = [1, 1, 2, 2, 4, 4, 8, 8, 4, 8]
UW = {1: "<u1", 2: "<u2", 4: "<u4", 8: "<u8"}


def wsl(p: Path) -> str:
    s = str(Path(p).resolve())
    return "/mnt/" + s[0].lower() + s[2:].replace("\\", "/")


def now_iso():
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def atomic_write(path: Path, data: bytes, retries: int = 20):
    path.parent.mkdir(parents=True, exist_ok=True)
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


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def wsl_loadavg():
    try:
        r = subprocess.run(["wsl.exe", "-e", "cat", "/proc/loadavg"], capture_output=True, timeout=60)
        return r.stdout.decode().strip()
    except Exception as e:
        return f"unavailable: {e!r}"


def wsl_load1(s):
    try:
        return float(str(s).split()[0])
    except Exception:
        return None


def host_cpu(interval=None):
    """Windows host CPU % (all cores): sampled over `interval` s, or since the previous call when interval is None."""
    try:
        import psutil
        return float(psutil.cpu_percent(interval=interval))
    except Exception:
        return None


def load_expected(od: Path, dataset: str, split: str):
    """The run's expected file list: run_manifest.json expected_files (mode full), else registry.list_files."""
    mp = od / "run_manifest.json"
    if mp.exists():
        man = json.loads(mp.read_text(encoding="utf-8"))
        if man.get("mode") == "full":
            return list(man.get("expected_files", [])), "run_manifest.json (full)"
        return None, f"run_manifest.json mode {man.get('mode')!r} (not a full run)"
    import registry
    return list(registry.list_files(dataset, split)), "registry.list_files (legacy run, no manifest)"


def verify_completeness(ver_doc, expected):
    """(complete, format, reason) of the run's Python verification (verify.json)."""
    if not ver_doc:
        return False, None, "no verify.json"
    rows = ver_doc.get("rows", [])
    if "ok" in ver_doc:  # verify.py since 2026-12-03: set checks + sha checks recorded
        ok = ver_doc.get("ok") is True and ver_doc.get("complete") is True
        return ok, "new", "" if ok else f"verify.json ok={ver_doc.get('ok')} complete={ver_doc.get('complete')}"
    exp = set(expected or [])
    vf = {r.get("file") for r in rows}
    ok = (expected is not None and vf == exp and ver_doc.get("files") == ver_doc.get("exact") == len(exp)
          and all(r.get("exact") for r in rows))
    return ok, "legacy", "" if ok else (f"legacy verify.json: exact {ver_doc.get('exact')}/{ver_doc.get('files')}, "
                                        f"rows {len(vf)} vs expected {len(exp)}")


def parse_out(b: bytes):
    """Parse the C kernel's out.bin (see c/slr_decode.c)."""
    if b[:4] != b"SLRD":
        raise ValueError("out.bin magic")
    off = 4
    fmt = int.from_bytes(b[off:off + 4], "little"); off += 4
    if fmt != 1:
        raise ValueError(f"out.bin format {fmt}")
    n = int.from_bytes(b[off:off + 8], "little"); off += 8
    F = int.from_bytes(b[off:off + 4], "little"); off += 4
    dts = list(b[off:off + F]); off += F
    names = []
    for _ in range(F):
        ln = int.from_bytes(b[off:off + 4], "little"); off += 4
        names.append(b[off:off + ln].decode("utf-8", "replace")); off += ln
    has_frames = b[off]; off += 1
    nfr = int.from_bytes(b[off:off + 8], "little"); off += 8
    frames = np.frombuffer(b, dtype="<u8", count=nfr, offset=off) if nfr else np.zeros(0, "<u8"); off += 8 * nfr
    cols = []
    for d in dts:
        w = DTS[d]
        cols.append(np.frombuffer(b, dtype=UW[w], count=n, offset=off)); off += w * n
    if off != len(b):
        raise ValueError(f"out.bin size {len(b)} != parsed {off}")
    return dict(n=n, F=F, dtypes=dts, names=names, has_frames=bool(has_frames), frames=frames, cols=cols)


def compare(got, src):
    from slr.util import dt_code
    want_dt = [dt_code(c.dtype) for c in src.cols]
    res = dict(n_ok=got["n"] == src.n, F_ok=got["F"] == src.F, dtypes_ok=got["dtypes"] == want_dt,
               names_ok=got["names"] == list(src.names), frames_ok=None, mismatch_fields={}, mismatched_words=0,
               rows_mismatched=0)
    if src.frames is None:
        res["frames_ok"] = not got["has_frames"]
    else:
        sf = np.asarray(src.frames).astype(np.int64)
        gf = got["frames"]
        res["frames_ok"] = bool(got["has_frames"] and gf.size == sf.size and
                                (gf.size == 0 or (gf.max() < 2 ** 63 and np.array_equal(gf.astype(np.int64), sf))))
    res["source_frames_dtype"] = None if src.frames is None else str(np.asarray(src.frames).dtype)
    words_ok = res["n_ok"] and res["F_ok"] and res["dtypes_ok"]
    if words_ok:
        anyrow = np.zeros(src.n, dtype=bool)
        for name, g, c in zip(src.names, got["cols"], src.cols):
            c = np.ascontiguousarray(c)
            if c.dtype.byteorder == ">":
                c = c.astype(c.dtype.newbyteorder("<"))
            sw = c.view(UW[c.dtype.itemsize])
            diff = g != sw
            k = int(np.count_nonzero(diff))
            if k:
                res["mismatch_fields"][name] = k
                res["mismatched_words"] += k
                anyrow |= diff
        res["rows_mismatched"] = int(np.count_nonzero(anyrow))
    res["exact"] = bool(words_ok and res["names_ok"] and res["frames_ok"] and res["mismatched_words"] == 0)
    return res


def pick(archives, a):
    if a.files:
        want = set(a.files.split(","))
        archives = [p for p in archives if p.stem in want]
    if a.sample and len(archives) > a.sample:
        idx = sorted(set(np.round(np.linspace(0, len(archives) - 1, a.sample)).astype(int).tolist()))
        archives = [archives[i] for i in idx]
    if a.limit:
        archives = archives[: a.limit]
    return archives


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("split")
    ap.add_argument("config")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--exact-only", action="store_true", help="1 decode per file, no timing outputs")
    ap.add_argument("--variant", default="ref", choices=sorted(VARIANTS))
    ap.add_argument("--files", default="")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pin", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=3600)
    ap.add_argument("--out", default="")
    ap.add_argument("--timing-out", default="")
    ap.add_argument("--results-root", default=str(ROOT / "results"))
    ap.add_argument("--tmp", default="")
    ap.add_argument("--max-host-cpu", type=float, default=20.0, help="idle gate: Windows host CPU %% before timing")
    ap.add_argument("--max-wsl-load", type=float, default=1.5, help="idle gate: WSL 1-min load average before timing")
    ap.add_argument("--force-timing", action="store_true", help="time even if the idle gate fails (recorded)")
    a = ap.parse_args()
    import registry
    from freeze import current_digest
    negctl = a.variant.startswith("negctl")
    if a.variant == "pco" and not (a.out and a.timing_out):
        raise SystemExit("--variant pco writes only to explicit --out/--timing-out paths (results_cpp/)")
    timing = not (a.exact_only or negctl)
    gate = None
    if timing:  # idle gate (review 2026-12-03): never produce Tier A rows on a visibly busy machine
        la0 = wsl_loadavg()
        cpu0 = host_cpu(3.0)
        l1 = wsl_load1(la0)
        busy = []
        if cpu0 is not None and cpu0 > a.max_host_cpu:
            busy.append(f"host CPU {cpu0:.0f}% > {a.max_host_cpu:g}%")
        if l1 is not None and l1 > a.max_wsl_load:
            busy.append(f"WSL load {l1:.2f} > {a.max_wsl_load:g}")
        if cpu0 is None or l1 is None:
            busy.append("load could not be measured")
        gate = dict(max_host_cpu=a.max_host_cpu, max_wsl_load=a.max_wsl_load, host_cpu_start=cpu0,
                    wsl_loadavg_start=la0, busy=busy, forced=bool(busy and a.force_timing), passed=not busy)
        if busy and not a.force_timing:
            print("BUSY: Tier A timing skipped (" + "; ".join(busy) + "); exactness only. Re-run on an idle machine "
                  "or pass --force-timing", flush=True)
            timing = False
    reps, warm = (a.reps, a.warmup) if timing else (1, 0)
    od = Path(a.results_root) / a.dataset / a.split / a.config
    out = Path(a.out) if a.out else od / ("c_kernel.json" if not negctl else f"c_kernel_{a.variant}.json")
    codec = "slr-zstd-c" if a.config == "slr-zstd" else f"{a.config}-c"
    tout = Path(a.timing_out) if a.timing_out else Path(a.results_root) / a.dataset / a.split / "timing" / f"{codec}.jsonl"
    out.unlink(missing_ok=True)  # never leave an earlier run's result in place
    if timing:
        tout.unlink(missing_ok=True)
    bdir, bname = VARIANTS[a.variant]
    exe_win = ROOT / "c" / bdir / bname
    if not exe_win.is_file():
        raise SystemExit(f"{exe_win} missing: build it with c/{'build.sh' if not negctl else 'build_negctl.sh'} in WSL")
    info_p = ROOT / "c" / bdir / "BUILD_INFO.json"
    info = json.loads(info_p.read_text(encoding="utf-8")) if info_p.exists() else {}
    if negctl:
        info = info.get("variants", {}).get(a.variant, {}) | {k: info.get(k) for k in ("gcc", "glibc", "source_sha256")}
    exe_sha = sha256_file(exe_win)
    tmp = Path(a.tmp) if a.tmp else ROOT / "work" / "ckernel" / f"{a.dataset}_{a.split}_{a.config}_{a.variant}"
    tmp.mkdir(parents=True, exist_ok=True)
    all_archives = sorted((od / "archives").glob("*.slr"))
    archives = pick(all_archives, a)
    ver_doc = json.loads((od / "verify.json").read_text(encoding="utf-8")) if (od / "verify.json").exists() else None
    ver = {r["file"]: r for r in (ver_doc or {}).get("rows", [])}
    try:
        expected, exp_src = load_expected(od, a.dataset, a.split)
    except Exception as e:
        expected, exp_src = None, f"error: {e!r}"
    ver_ok, ver_fmt, ver_reason = verify_completeness(ver_doc, expected)
    frozen = (ROOT / "config" / "FREEZE.sha256").read_text().strip()
    summ = dict(dataset=a.dataset, split=a.split, config=a.config, variant=a.variant, status="running",
                started=now_iso(), finished=None, binary=exe_win.relative_to(ROOT).as_posix(), binary_sha256=exe_sha,
                build_info=info, binary_matches_build_info=(info.get("binary_sha256") == exe_sha) if info else None,
                freeze_digest=current_digest(), frozen_sha256=frozen, timing=timing, reps=reps, warmup=warm,
                pin_cpu=a.pin, selection=dict(files=a.files, sample=a.sample, limit=a.limit,
                                              archives_in_run=len(all_archives)),
                expected_source=exp_src, expected_n=None if expected is None else len(expected),
                verify_format=ver_fmt, verify_complete=ver_ok, verify_reason=ver_reason,
                verify_problems=(ver_doc or {}).get("problems"), idle_gate=gate,
                timing_skipped=(gate["busy"] if gate and not timing else None),
                wsl_loadavg_start=(gate or {}).get("wsl_loadavg_start"),
                host_cpu_start=(gate or {}).get("host_cpu_start"), rows=[])
    rows = summ["rows"]

    def flush(final=False):
        done = [r for r in rows if "skipped" not in r]
        ok = [r for r in done if r.get("exact")]
        summ.update(files=len(rows), exact=len(ok), skipped_pcodec=sum("skipped" in r for r in rows),
                    errors=sum(1 for r in done if r.get("error")),
                    files_with_mismatch=sum(1 for r in done if not r.get("exact")),
                    mismatched_words_total=sum(r.get("mismatched_words", 0) for r in done))
        if not negctl:
            got = {r["file"] for r in rows}
            exp = set(expected or [])
            summ["missing_from_c"] = sorted(exp - got)[:50]
            summ["extra_in_c"] = sorted(got - exp)[:50]
            why = []
            if expected is None:
                why.append(f"no expected list ({exp_src})")
            elif got != exp:
                why.append(f"C rows ({len(got)}) != expected files ({len(exp)}): missing {len(exp - got)}, "
                           f"extra {len(got - exp)}")
            if not ver_ok:
                why.append(f"Python verification not complete: {ver_reason}")
            if len(ok) != len(rows) or not rows:
                why.append(f"C exact {len(ok)}/{len(rows)}")
            if not all(r.get("python_exact") is True and r.get("sha256_matches_verify") is True for r in ok):
                why.append("some exact rows lack python_exact / archive sha256 == verify.json row")
            if summ["freeze_digest"] != frozen:
                why.append("freeze digest != FREEZE.sha256")
            if not final:
                why.append("running")
            summ["g3_fail_reasons"] = why
            summ["g3_pass"] = not why
        if timing:
            tt = [r for r in ok if r.get("decode_s_median") is not None]
            tot_s = sum(r["decode_s_median"] for r in tt)
            tot_raw = sum(r["raw_bytes"] for r in tt)
            summ.update(total_raw_MB=tot_raw / 1e6, total_decode_s=tot_s,
                        MBps=(tot_raw / 1e6 / tot_s) if tot_s else None,
                        Mrec_per_s=(sum(r["n"] for r in tt) / 1e6 / tot_s) if tot_s else None)
        if final:
            summ.update(status="done", finished=now_iso())
            if timing:
                summ["wsl_loadavg_end"] = wsl_loadavg()
                summ["host_cpu_end"] = host_cpu(3.0)
        atomic_write(out, json.dumps(summ, indent=1).encode("utf-8"))

    trows = []
    for arc in archives:
        fid = arc.stem
        row = dict(file=fid)
        rows.append(row)
        binp = tmp / (fid + ".bin")
        binp.unlink(missing_ok=True)
        try:
            row["archive_sha256"] = sha256_file(arc)
            row["archive_bytes"] = arc.stat().st_size
            rp = od / "reports" / f"{fid}.json"
            rep = json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {}
            row["sha256_matches_report"] = (rep.get("archive_sha256") == row["archive_sha256"]) \
                if rep.get("archive_sha256") else None
            row["sha256_matches_verify"] = (ver[fid].get("sha256") == row["archive_sha256"]) if fid in ver else None
            row["python_exact"] = ver[fid].get("exact") if fid in ver else None
            row["families"] = sorted({f["inst"]["fam"] for f in rep.get("fields", []) if f.get("kind") == "rel"})
            row["report_freeze_digest"] = rep.get("freeze_digest")
            cmd = ["wsl.exe", "-e", "taskset", "-c", str(a.pin), wsl(exe_win), wsl(arc), wsl(binp), str(reps), str(warm)]
            host_cpu(None)  # start the per-file host CPU window
            t_run = now_iso()
            try:
                r = subprocess.run(cmd, capture_output=True, timeout=a.timeout)
                cpu_during = host_cpu(None)
            except subprocess.TimeoutExpired:
                subprocess.run(["wsl.exe", "-e", "pkill", "-f", wsl(binp)], capture_output=True, timeout=60)
                row.update(exact=False, error=f"timeout after {a.timeout:g}s")
                print(fid, "TIMEOUT", flush=True)
                continue
            err = r.stderr.decode("utf-8", "replace")
            if r.returncode != 0:
                if "pcodec" in err:
                    row.update(skipped="pcodec back-end")
                else:
                    row.update(exact=False, error=f"rc={r.returncode} {err[-300:]}")
                    print(fid, "C-KERNEL ERROR", err[-200:], flush=True)
                continue
            res = json.loads(r.stdout.decode().strip().splitlines()[-1])
            got = parse_out(binp.read_bytes())
            src = registry.load(a.dataset, a.split, fid)
            cmp_ = compare(got, src)
            binp.unlink(missing_ok=True)
            row.update(cmp_)
            row.update(n=res["n"], F=res["F"], nframes=res["nframes"], raw_bytes=res["raw_bytes"], mode=res["mode"],
                       c_variant=res.get("variant"))
            if timing:
                ts = np.asarray(res["times"], dtype=float)
                med = float(np.median(ts))
                iqr = float(np.percentile(ts, 75) - np.percentile(ts, 25))
                row.update(times_s=res["times"], decode_s_median=med, decode_s_iqr=iqr,
                           MBps_raw=res["raw_bytes"] / 1e6 / med if med > 0 else None,
                           Mrec_per_s=res["n"] / 1e6 / med if med > 0 else None,
                           timed_at=t_run, host_cpu_during=cpu_during)
                if row["exact"]:
                    trows.append(dict(file=fid, codec=codec, n=res["n"], raw_bytes=res["raw_bytes"], reps=reps,
                                      warmup=warm, pin_cpu=a.pin, compress_s_median=None, compress_s_iqr=None,
                                      decompress_s_median=med, decompress_s_iqr=iqr, decompress_times_s=res["times"],
                                      decompress_MBps=row["MBps_raw"], decompress_Mrec_per_s=row["Mrec_per_s"],
                                      archive_bytes=row["archive_bytes"], archive_sha256=row["archive_sha256"],
                                      exact=True, impl=f"C {a.variant} ({info.get('cflags', '?')}), WSL",
                                      binary_sha256=exe_sha, timed_at=t_run, host_cpu_during=cpu_during,
                                      host_cpu_start=gate["host_cpu_start"],
                                      wsl_loadavg_start=gate["wsl_loadavg_start"], idle_gate_passed=gate["passed"],
                                      forced=gate["forced"], note=("decode only; C reference decoder + pcodec back-end" if a.variant == "pco"
                                            else "decode only; the SLR encoder is Python (Tier B)")))
            tag = "exact" if row["exact"] else f"MISMATCH words={row['mismatched_words']} {row['mismatch_fields']}"
            extra = f" {row['MBps_raw']} MB/s (median {row['decode_s_median']:.6f}s IQR {row['decode_s_iqr']:.6f}s)" \
                if timing else ""
            print(fid, tag + extra, flush=True)
        except Exception as e:  # recorded as a failure, never skipped
            row.update(exact=False, error=f"{type(e).__name__}: {e}")
            print(fid, "ERROR", row["error"], flush=True)
        finally:
            binp.unlink(missing_ok=True)
            flush()
    flush(final=True)
    if timing:
        bad = [r["file"] for r in rows if "skipped" not in r and not r.get("exact")]
        if bad:
            trows += [dict(file=f, codec=codec, error="C decode not exact; not timed") for f in bad]
        for t_ in trows:  # the end-of-run load is known only now; every row carries the whole record
            if "error" not in t_:
                t_.update(host_cpu_end=summ.get("host_cpu_end"), wsl_loadavg_end=summ.get("wsl_loadavg_end"))
        atomic_write(tout, "".join(json.dumps(t) + "\n" for t in trows).encode("utf-8"))
    print(f"C-KERNEL[{a.variant}] exact {summ['exact']}/{summ['files'] - summ['skipped_pcodec']} "
          f"(skipped pcodec {summ['skipped_pcodec']}, errors {summ['errors']}, mismatched words "
          f"{summ['mismatched_words_total']})" + (f"; g3_pass={summ.get('g3_pass')}" if not negctl else "") +
          (f"; {summ['MBps']} MB/s raw, {summ['Mrec_per_s']} Mrec/s" if timing else "") + f" -> {out}", flush=True)
    if not negctl and not summ["g3_pass"]:
        print("G3 not passed:", "; ".join(summ["g3_fail_reasons"]), flush=True)
    if not negctl and summ["exact"] != summ["files"] - summ["skipped_pcodec"]:
        raise SystemExit(1)
    if not negctl and not (a.files or a.sample or a.limit) and not summ["g3_pass"]:
        raise SystemExit(1)
    if negctl and summ["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
