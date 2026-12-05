"""M-schema: build a frozen program table from the chosen arcs of a DESIGN run (per-file M-file reports).

For every target field, the structures chosen on the DESIGN files are ranked by frequency; the top-k become
the candidate arcs of every evaluation file (latents and residuals are still fitted per file, and the
exact planner still chooses root vs relation per file).
python -B bench/make_program.py <dataset> <split> <config> <out.json> [--k 3]
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("split")
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    rd = ROOT / "results" / a.dataset / a.split / a.config / "reports"
    cnt = collections.defaultdict(collections.Counter)
    proto = {}
    files = 0
    for p in sorted(rd.glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        files += 1
        for f in r["fields"]:
            if f["kind"] != "rel":
                continue
            i = f["inst"]
            key = json.dumps({k: i[k] for k in ("fam", "op", "tgt", "par", "seg", "rmap", "prec", "fit") if k in i},
                             sort_keys=True)
            cnt[i["tgt"]][key] += 1
    prog = {}
    for t, c in sorted(cnt.items()):
        prog[str(t)] = [dict(json.loads(k), count=v) for k, v in c.most_common(a.k)]
    out = dict(source=dict(dataset=a.dataset, split=a.split, config=a.config, files=files), program=prog)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    for t, lst in prog.items():
        print(t, [(x["fam"], x["op"], x["par"], x["seg"], x["rmap"], x["count"]) for x in lst])


def load_program(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))["program"]
    prog = {}
    for t, lst in d.items():
        prog[int(t)] = []
        for x in lst:
            inst = dict(fam=x["fam"], op=x["op"], tgt=int(x["tgt"]), par=tuple(x["par"]),
                        seg=tuple(x["seg"]), rmap=x["rmap"], prec=x["prec"])
            if x.get("fit") is not None:
                inst["fit"] = x["fit"]
            prog[int(t)].append(inst)
    return prog


if __name__ == "__main__":
    main()
