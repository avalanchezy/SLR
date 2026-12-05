"""Byte-identity check of the C++ encoder (cpp/build/slr_encode) against the frozen Python reference archives.

For each file of DATASET/SPLIT: export the table (.slrt), encode it with the C++ encoder in WSL under CONFIG's policy,
and compare the archive sha256 with results/DATASET/SPLIT/CONFIG/archives/<fid>.slr (written by the frozen Python
encoder, verified exact by bench/verify.py). Writes results_cpp/DATASET/SPLIT/CONFIG/cpp_identity.json and, per file,
the C++ report (encode seconds) under results_cpp/DATASET/SPLIT/CONFIG/reports/.

usage: python -B bench/cpp_identity.py DATASET SPLIT CONFIG [--files a,b] [--limit K] [--workers W]
                                       [--reps R --warmup W] [--keep-tables] [--pin CPU]
CONFIG in slr-pco, slr-zstd, slr-l1-pco, slr-l1-zstd, slr-greedy-pco.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "adapters"), str(ROOT / "bench")]

CONFIGS = {"slr-pco": ["--policy", "pco"], "slr-zstd": ["--policy", "zstd"], "slr-l1-pco": ["--policy", "pco", "--l1"],
           "slr-l1-zstd": ["--policy", "zstd", "--l1"], "slr-greedy-pco": ["--policy", "pco", "--greedy"],
           "slr-mschema-pco": ["--policy", "pco"], "slr-mschema-zstd": ["--policy", "zstd"], "slr-radial-pco": ["--policy", "pco"],
           "slr-collinear-pco": ["--policy", "pco"]}
FAMS = ["T0", "T1", "T2", "T3", "TL"]
OPS = {"T0": ["copy", "add", "sub", "mul", "div", "muldiv", "neg", "sum3", "unit3"], "T1": ["aff"], "T2": ["proj"],
       "T3": ["polar", "scalar", "harm"], "TL": ["lookup"]}
SKINDS = ["none", "global", "frame", "run", "group", "block", "groupn"]
RMAPS = ["XOR", "ZULP", "SULP", "ZINT"]
PRECS = ["f32", "f64", "native"]


def write_prog(program_json: Path, out: Path):
    """config/programs/*.json -> .prog text for the C++ encoder, through the frozen loader (make_program.load_program)."""
    from make_program import load_program
    lines = []
    for t, insts in load_program(program_json).items():
        for i in insts:
            seg = i["seg"]
            v = [i["tgt"], FAMS.index(i["fam"]), OPS[i["fam"]].index(i["op"]), len(i["par"]), *i["par"],
                 SKINDS.index(seg[0]), len(seg) - 1, *seg[1:], RMAPS.index(i["rmap"]), PRECS.index(i["prec"]),
                 -1 if i.get("fit") is None else int(i["fit"])]
            lines.append(" ".join(str(int(x)) for x in v))
    out.write_text("\n".join(lines) + "\n")
def wsl(p: Path) -> str:
    s = str(p.resolve()).replace("\\", "/")
    if len(s) >= 2 and s[1] == ":":
        return "/mnt/" + s[0].lower() + s[2:]
    return s


BIN = wsl(ROOT / "cpp" / "build" / "slr_encode")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("split")
    ap.add_argument("config", choices=sorted(CONFIGS))
    ap.add_argument("--files", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=0)
    ap.add_argument("--pin", default="", help="taskset CPU list for timing runs (forces workers=1)")
    ap.add_argument("--keep-tables", action="store_true")
    ap.add_argument("--threads", type=int, default=1, help="encoder threads (output is identical for any value)")
    ap.add_argument("--out-name", default="cpp_identity.json")
    ap.add_argument("--tag", default="", help="separate per-file report directory (e.g. timing runs)")
    ap.add_argument("--program", default="", help="program json for mschema/radial/collinear configs")
    a = ap.parse_args()
    import registry
    from export_tables import write_slrt
    od = ROOT / "results" / a.dataset / a.split / a.config
    if not (od / "archives").exists():
        raise SystemExit(f"no reference archives at {od}")
    files = registry.list_files(a.dataset, a.split)
    if a.files:
        want = set(a.files.split(","))
        files = [f for f in files if f in want]
    if a.limit:
        files = files[: a.limit]
    tdir = ROOT / "work" / "cpp_tables" / a.dataset / a.split
    adir = ROOT / "work" / "cpp_archives" / a.dataset / a.split / a.config
    xo = ROOT / "results_cpp" / a.dataset / a.split / a.config  # outputs kept apart from the frozen results/
    rdir = xo / (f"reports_{a.tag}" if a.tag else "reports")
    for d in (tdir, adir, rdir):
        d.mkdir(parents=True, exist_ok=True)
    workers = 1 if a.pin else a.workers
    prog_args = []
    if a.config in ("slr-mschema-pco", "slr-mschema-zstd", "slr-radial-pco", "slr-collinear-pco"):
        if not a.program:
            raise SystemExit(f"{a.config} needs --program")
        pp = ROOT / "work" / "cpp_tables" / (Path(a.program).stem + ".prog")
        write_prog(Path(a.program), pp)
        prog_args = ["--program", wsl(pp)]

    def one(fid):
        ref = od / "archives" / f"{fid}.slr"
        tp = tdir / f"{fid}.slrt"
        t_exp = exported.get(fid, 0.0)
        ap_ = adir / f"{fid}.slr"
        rp = rdir / f"{fid}.json"
        cmd = ["wsl.exe", "-e", "env", "OPENBLAS_NUM_THREADS=1"]
        if a.pin:
            cmd += ["taskset", "-c", a.pin]
        cmd += [BIN, "--in", wsl(tp), "--out", wsl(ap_), "--report", wsl(rp), "--reps", str(a.reps), "--warmup", str(a.warmup), "--threads", str(a.threads)]
        cmd += CONFIGS[a.config] + prog_args
        r = subprocess.run(cmd, capture_output=True, text=True)
        row = dict(file=fid, export_seconds=round(t_exp, 2))
        if r.returncode != 0 or not ap_.exists():
            row.update(ok=False, error=(r.stderr or r.stdout)[-800:])
        else:
            rep = json.loads(rp.read_text())
            s_ref = sha(ref) if ref.exists() else None
            row.update(ok=True, identical=(rep["archive_sha256"] == s_ref), cpp_bytes=rep["bytes"],
                       ref_bytes=ref.stat().st_size if ref.exists() else None, cpp_sha256=rep["archive_sha256"],
                       ref_sha256=s_ref, n=rep["n"], encode_seconds=rep["encode_seconds"])
            if row["identical"]:
                ap_.unlink(missing_ok=True)  # identical bytes: the reference archive is the record
        if not a.keep_tables:
            tp.unlink(missing_ok=True)
        print(json.dumps({k: row.get(k) for k in ("file", "ok", "identical", "cpp_bytes", "ref_bytes", "encode_seconds", "error")}), flush=True)
        return row

    t0 = time.time()
    exported = {}

    def export(fid):  # serial in this thread: some adapters share a non-thread-safe decompressor
        tp = tdir / f"{fid}.slrt"
        if not tp.exists():
            t1 = time.time()
            write_slrt(registry.load(a.dataset, a.split, fid), tp)
            exported[fid] = round(time.time() - t1, 2)
        return fid

    # export ahead of the encoders, at most 2*workers tables on disk at a time
    from collections import deque
    rows, pend = [], deque()
    with ThreadPoolExecutor(workers) as ex:
        for fid in files:
            export(fid)
            pend.append(ex.submit(one, fid))
            while len(pend) >= 2 * workers:
                rows.append(pend.popleft().result())
        while pend:
            rows.append(pend.popleft().result())
    ident = sum(bool(r.get("identical")) for r in rows)
    summ = dict(dataset=a.dataset, split=a.split, config=a.config, files=len(files), identical=ident,
                failed=[r["file"] for r in rows if not r.get("ok")],
                different=[r["file"] for r in rows if r.get("ok") and not r.get("identical")],
                build_info=json.loads((ROOT / "cpp" / "build" / "BUILD_INFO.json").read_text()),
                reps=a.reps, warmup=a.warmup, threads=a.threads, program=a.program or None, pin=a.pin or None, wall_seconds=round(time.time() - t0, 1), rows=rows)
    if not a.files and not a.limit:
        (xo / a.out_name).write_text(json.dumps(summ, indent=1))
    print(f"IDENTICAL {ident}/{len(files)} {a.dataset}/{a.split}/{a.config}; different {summ['different'][:10]}; failed {summ['failed'][:10]}")


if __name__ == "__main__":
    main()
