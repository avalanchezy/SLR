"""Aggregate per-field bytes and chosen arcs over a run's reports.  python -B bench/field_breakdown.py <dataset> <split> <config>"""
import json, sys, collections
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
ds, split, cfg = sys.argv[1:4]
rd = ROOT / "results" / ds / split / cfg / "reports"
N = 0; B = collections.Counter(); kinds = collections.defaultdict(collections.Counter); H = 0; tot = 0
for p in sorted(rd.glob("*.json")):
    r = json.loads(p.read_text(encoding="utf-8")); N += r["n"]; H += r["header_bytes"]; tot += r["bytes"]
    for f in r["fields"]:
        B[f["name"]] += f["bytes"]
        if f["kind"] == "root": kinds[f["name"]]["root:" + f["route"]] += 1
        else:
            i = f["inst"]; names = [x["name"] for x in r["fields"]]
            byidx = {x["field"]: x["name"] for x in r["fields"]}
            kinds[f["name"]][f"{i['fam']}:{i['op']}({','.join(byidx[q] for q in i['par'])})@{'/'.join(str(s) if not isinstance(s,int) else str(byidx.get(s,s)) for s in i['seg'])}:{i['rmap']}"] += 1
print(f"files={len(list(rd.glob('*.json')))} n={N} total={tot/N:.4f} B/rec header={H/N:.4f}")
for k, v in B.most_common():
    print(f"{k:16s} {v/N:.4f}  {dict(kinds[k].most_common(3))}")
