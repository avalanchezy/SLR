"""H4 / A6: anonymous discovery is invariant to field names and field order.

For a DESIGN file: encode the original table and a version with shuffled field order and random names; map the
chosen relation set of the permuted run back to original indices and compare. Also round-trip both.
python -B tests/test_permutation.py <dataset> <split> <file> [seed]
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "adapters"))
import registry  # noqa: E402
from slr.backends import Policy  # noqa: E402
from slr.codec import Table, decode, equal  # noqa: E402
from slr.encoder import encode_table  # noqa: E402


def relset(rep, back_map=None):
    out = set()
    for f in rep["fields"]:
        if f["kind"] != "rel":
            continue
        i = f["inst"]
        m = back_map or (lambda x: x)
        seg = tuple(i["seg"][:1]) + tuple(m(s) if i["seg"][0] in ("run", "group", "groupn") else s for s in i["seg"][1:])
        out.add((m(f["field"]), i["fam"], i["op"], tuple(m(p) for p in i["par"]), seg))
    return out


def main():
    ds, split, fid = sys.argv[1:4]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    t = registry.load(ds, split, fid)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(t.F)  # new position j holds old field perm[j]
    tp = Table([t.cols[k] for k in perm], [f"c{rng.integers(1 << 30):x}" for _ in perm], t.frames)
    a, ra = encode_table(t, Policy("pco"))
    b, rb = encode_table(tp, Policy("pco"))
    sa = relset(ra)
    sb = relset(rb, back_map=lambda j: int(perm[j]))
    res = dict(file=fid, seed=seed, bytes_orig=len(a), bytes_perm=len(b), same_relations=sa == sb,
               only_in_orig=sorted(map(str, sa - sb)), only_in_perm=sorted(map(str, sb - sa)),
               exact_orig=equal(t, decode(a)), exact_perm=equal(tp, decode(b)))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
