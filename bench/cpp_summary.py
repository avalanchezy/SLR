"""Summary of the C++ encoder work (C41): byte identity per run, encode throughput (Python vs C++), C decode throughput.

Reads results_cpp/ (bench/cpp_identity.py, bench/check_c_kernel.py --variant pco) and the frozen results/ (Python
reports, slr-zstd C-kernel timing). Writes results_cpp/SUMMARY.md and results_cpp/summary.json.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RC = ROOT / "results_cpp"
RS = ROOT / "results"


def jload(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def py_encode(ds, sp, cfg, files):
    """Python encode seconds (report 'seconds', one encode per file, Tier B, unpinned 8-worker pool)."""
    s = n = raw = 0
    k = 0
    for f in files:
        r = jload(RS / ds / sp / cfg / "reports" / f"{f}.json")
        if r is None:
            return None
        s += r["seconds"]; n += r["n"]; raw += r.get("raw_bytes", 0); k += 1
    return dict(files=k, seconds=s, rows=n, raw=raw)


def main():
    out = dict(identity=[], encode=[], decode=[])
    lines = ["# C++ encoder (PROTOCOL_CHANGES C41): identity and throughput", ""]
    # ---- identity
    lines += ["## Byte identity with the frozen Python archives", "",
              "| Run | identical / files | different | failed |", "|---|---|---|---|"]
    tot_i = tot_f = 0
    for p in sorted(RC.glob("*/*/*/cpp_identity.json")):
        d = jload(p)
        run = f"{d['dataset']}/{d['split']}/{d['config']}"
        out["identity"].append(dict(run=run, files=d["files"], identical=d["identical"], different=d["different"], failed=d["failed"]))
        tot_i += d["identical"]; tot_f += d["files"]
        lines.append(f"| {run} | {d['identical']}/{d['files']} | {', '.join(d['different'][:5]) or '—'} | {', '.join(d['failed'][:5]) or '—'} |")
    lines += ["", f"**Total: {tot_i}/{tot_f} archives byte-identical.**", ""]
    # ---- encode throughput
    lines += ["## Encode throughput (raw MB/s = table bytes / encode seconds; per-file median of the timed repeats)", "",
              "C++ 1T = 1 thread pinned to CPU 2 (taskset), 1 warm-up + 5 timed, in-memory table; C++ 8T = 8 threads, unpinned. "
              "Python = the frozen encoder's report seconds (one encode per file, 8-process pool, unpinned; Tier B).", "",
              "| Set | Config | files | rows (M) | raw MB | Python MB/s | C++ 1T MB/s | C++ 8T MB/s | 1T vs Python | 8T vs Python | identical (timing runs) |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    keys = sorted({(p.parts[-4], p.parts[-3], p.parts[-2]) for p in RC.glob("*/*/*/cpp_timing_t*.json")})
    for ds, sp, cfg in keys:
        row = dict(set=f"{ds}/{sp}", config=cfg)
        ident = []
        for tag in ("t1", "t8"):
            d = jload(RC / ds / sp / cfg / f"cpp_timing_{tag}.json")
            if not d:
                continue
            ok = [r for r in d["rows"] if r.get("ok")]
            med = sum(statistics.median(r["encode_seconds"]) for r in ok)
            raw = sum(json.loads((RC / ds / sp / cfg / f"reports_{tag}" / f"{r['file']}.json").read_text())["raw_bytes"] for r in ok)
            rows = sum(r["n"] for r in ok)
            row[tag] = dict(files=len(ok), seconds=med, raw=raw, rows=rows, MBps=raw / 1e6 / med if med else None,
                            identical=d["identical"], of=d["files"])
            ident.append(f"{tag}: {d['identical']}/{d['files']}")
            row["files"] = [r["file"] for r in ok]
        if "files" not in row:
            continue
        pyr = py_encode(ds, sp, cfg, row["files"])
        row["python"] = pyr and dict(pyr, MBps=pyr["raw"] / 1e6 / pyr["seconds"])
        out["encode"].append({k: v for k, v in row.items() if k != "files"})
        f = lambda x: f"{x:.2f}" if isinstance(x, (int, float)) else "—"
        t1, t8, py = row.get("t1", {}), row.get("t8", {}), row["python"] or {}
        base = t1 or t8
        lines.append(f"| {ds}/{sp} | {cfg} | {base.get('files')} | {base.get('rows', 0) / 1e6:.2f} | {base.get('raw', 0) / 1e6:.1f} | "
                     f"{f(py.get('MBps'))} | {f(t1.get('MBps'))} | {f(t8.get('MBps'))} | "
                     f"{f(t1['MBps'] / py['MBps']) + 'x' if t1 and py else '—'} | {f(t8['MBps'] / py['MBps']) + 'x' if t8 and py else '—'} | {'; '.join(ident)} |")
    # ---- decode throughput
    lines += ["", "## C decode throughput (Tier A: taskset -c 2, 1 warm-up + 5 timed, in-memory archive)", "",
              "| Set | Config | decoder | exact / files | raw MB/s | Mrec/s |", "|---|---|---|---|---|---|"]
    for p in sorted(RC.glob("*/*/*/c_kernel_pco.json")):
        d = jload(p)
        lines.append(f"| {d['dataset']}/{d['split']} | {d['config']} | C ref + pcodec | {d['exact']}/{d['files']} | "
                     f"{d.get('MBps') and round(d['MBps'], 1)} | {d.get('Mrec_per_s') and round(d['Mrec_per_s'], 2)} |")
        out["decode"].append(dict(set=f"{d['dataset']}/{d['split']}", config=d["config"], decoder="pco", exact=d["exact"],
                                  files=d["files"], MBps=d.get("MBps"), Mrec_per_s=d.get("Mrec_per_s")))
        z = jload(RS / d["dataset"] / d["split"] / "slr-zstd" / "c_kernel.json")
        if z and z.get("MBps") and d["config"] == "slr-pco":
            lines.append(f"| {d['dataset']}/{d['split']} | slr-zstd | C ref (G3 run) | {z['exact']}/{z['files']} | "
                         f"{round(z['MBps'], 1)} | {round(z['Mrec_per_s'], 2)} |")
            out["decode"].append(dict(set=f"{d['dataset']}/{d['split']}", config="slr-zstd", decoder="ref", exact=z["exact"],
                                      files=z["files"], MBps=z["MBps"], Mrec_per_s=z["Mrec_per_s"]))
    b = jload(ROOT / "cpp" / "build" / "BUILD_INFO.json")
    lines += ["", f"Encoder build: `{b and b.get('cflags')}`, binary sha256 `{b and b.get('binary_sha256', '')[:16]}`."]
    (RC / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RC / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
