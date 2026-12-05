"""Self-test of the B8 Virtual wrapper (bench/baselines_virtual.py + bench/virtual_worker.py). Run in creatis:

  python -B bench/virtual_selftest.py [--out work/smoke/virtual/selftest] [--part1-only]

Part 1 (no Virtual): the word comparator must reject -0.0 vs +0.0, a changed NaN payload, a changed integer, and
accept a value-preserving dtype promotion (flagged as a cast, nocast=True) and reject a non-value-preserving one
in the strict sense (exact after cast, nocast=False). The names section (uvarint length + UTF-8) must round-trip
(empty, non-ASCII, 200-character names) and cost exactly sum(len(uvarint(len)) + len). The H2(b) rule must exclude
rows whose as-released run failed (even if a no-function stand-in were exact), rows with a decode error and rows with
no exact key, and otherwise pick the per-file minimum over the exact keys.
Part 2 (Virtual end to end, encode and decode in separate venv subprocesses): synthetic tables with a planted
linear relation (float and integer), -0.0, quiet and signalling NaN payloads, +-Inf, subnormals and a frame table.
Rows are assembled as fresh_verify.two_pool does and finished with baselines_virtual.finalize_row. Wrapper invariants
(fail the run): every present key = Parquet bytes + frame table + names section; when Virtual's as-released run
fails, all four keys are null with an error, the H2(b) reference is null with a reason, and the empty-function-set
archive is only informational. Virtual's own exactness results are reported, never asserted.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "bench"))

import baselines_virtual as BV  # noqa: E402
from slr.codec import Table  # noqa: E402


def _f32(words):
    return np.asarray(words, dtype=np.uint32).view(np.float32)


def _f64(words):
    return np.asarray(words, dtype=np.uint64).view(np.float64)


def part1():
    res = {}
    base = np.array([1.5, 2.25, 0.0, 3.0], dtype=np.float32)
    t = Table(cols=[base.copy(), np.array([1, 2, 3, 4], dtype=np.int32)], names=["a", "b"])
    names = ["c0", "c1"]

    ok, nc, _ = BV.compare_columns(t, [base.copy(), np.array([1, 2, 3, 4], np.int32)], names)
    res["identical"] = (ok, nc) == (True, True)

    neg0 = base.copy()
    neg0[2] = -0.0
    ok, _, _ = BV.compare_columns(t, [neg0, np.array([1, 2, 3, 4], np.int32)], names)
    res["reject_-0.0"] = ok is False

    nan_src = _f32([0x7FC00123, 0x3F800000, 0, 0x40000000])
    t2 = Table(cols=[nan_src.copy()], names=["a"])
    ok, _, _ = BV.compare_columns(t2, [_f32([0x7FC00000, 0x3F800000, 0, 0x40000000])], ["c0"])
    res["reject_nan_payload"] = ok is False
    ok, _, _ = BV.compare_columns(t2, [nan_src.copy()], ["c0"])
    res["accept_same_nan_payload"] = ok is True

    ok, _, _ = BV.compare_columns(t, [base.copy(), np.array([1, 2, 3, 5], np.int32)], names)
    res["reject_int_change"] = ok is False

    ok, nc, notes = BV.compare_columns(t, [base.astype(np.float64), np.array([1, 2, 3, 4], np.float64)], names)
    res["accept_value_preserving_promotion"] = (ok, nc) == (True, True) and any("cast" in s for s in notes)

    off = base.astype(np.float64)
    off[0] += 1e-12  # rounds back to the same f32 word, but the decoder's value differs
    ok, nc, _ = BV.compare_columns(t, [off, np.array([1, 2, 3, 4], np.int32)], names)
    res["promotion_not_value_preserving_flagged"] = (ok, nc) == (True, False)

    ok, _, _ = BV.compare_columns(t, [base[:3].copy(), np.array([1, 2, 3, 4], np.int32)], names)
    res["reject_length"] = ok is False

    # names section
    nm = ["x", "", "vx_comp", "Geschwindigkeit_üß", "雷达", "n" * 200]
    blob = BV.names_blob(nm)
    res["names_roundtrip"] = BV.names_decode(blob) == nm
    res["names_cost"] = len(blob) == sum(len(BV._uvarint(len(s.encode("utf-8")))) + len(s.encode("utf-8")) for s in nm)
    res["names_mismatch_detected"] = BV.names_decode(BV.names_blob(["a", "c"])) != ["a", "b"]

    # H2(b) rule
    good = dict(file="f", n=10, b8_virtual=100, b8_virtual_exact=True, b8_virtual_b1=80, b8_virtual_b1_exact=True,
                b8_virtual_xs=100, b8_virtual_xs_exact=True, b8_virtual_xs_b1=80, b8_virtual_xs_b1_exact=True)
    res["h2b_min_over_exact"] = BV.h2b_reference(good)[:2] == ("b8_virtual_b1", 80)
    mixed = dict(good, b8_virtual_b1_exact=False, b8_virtual_xs=90, b8_virtual_xs_b1=70)
    res["h2b_skips_nonexact"] = BV.h2b_reference(mixed)[:2] == ("b8_virtual_xs_b1", 70)
    crashed = dict(file="f", n=10, b8_virtual=None, b8_virtual_exact=False, _b8_virtual_error="ValueError: inf",
                   b8_virtual_b1=None, b8_virtual_b1_exact=False,
                   b8_virtual_xs=50, b8_virtual_xs_exact=True,  # a stand-in must never become the reference
                   b8_virtual_xs_b1=40, b8_virtual_xs_b1_exact=True)
    k, b, why = BV.h2b_reference(crashed)
    res["h2b_excludes_as_released_failure"] = k is None and b is None and "pipeline failed" in why
    k, b, why = BV.h2b_reference(dict(good, decode_error="WorkerError: MemoryError"))
    res["h2b_excludes_decode_error"] = k is None and "decode error" in why
    nonex = {kk: (False if kk.endswith("_exact") else v) for kk, v in good.items()}
    k, b, why = BV.h2b_reference(nonex)
    res["h2b_excludes_no_exact"] = k is None and "no exact" in why
    res["h2b_excludes_file_error"] = BV.h2b_reference(dict(file="f", error="encode WorkerError"))[0] is None
    return res


def make_tables():
    rng = np.random.default_rng(20261203)
    n = 20000
    frames = np.full(n // 100, 100, dtype=np.uint16)

    # T1: planted relations + special words (+-Inf in Virtual's sample rows: its pipeline crashes)
    x = (rng.integers(-100000, 100000, n) / 100.0).astype(np.float32)
    y = (np.float32(2.0) * x + np.float32(1.0)).astype(np.float32)
    k = rng.integers(0, 50, n).astype(np.int32)
    j = (3 * k + 7).astype(np.int32)
    u = rng.integers(0, 4, n).astype(np.uint8)
    xw, yw = x.view(np.uint32), y.view(np.uint32)
    xw[5], yw[5] = 0x80000000, 0x80000000          # -0.0
    xw[7] = 0x7FC00123                             # quiet NaN with payload
    yw[9] = 0x7FA00001                             # signalling NaN with payload
    xw[11], xw[12] = 0x7F800000, 0xFF800000        # +Inf, -Inf
    yw[13] = 0x00000001                            # smallest subnormal
    t1 = Table(cols=[x, y, k, j, u], names=["x", "y", "k", "j", "u"], frames=frames)

    # T2: no relations, f32 and f64 with special words only (stored-column fidelity)
    a = rng.standard_normal(n).astype(np.float32)
    b = rng.standard_normal(n).astype(np.float64)
    aw, bw = a.view(np.uint32), b.view(np.uint64)
    aw[:4] = [0x80000000, 0x7FC00001, 0x7F800001, 0xFFC00000]
    bw[:4] = [0x8000000000000000, 0x7FF8000000000001, 0x7FF0000000000001, 0x0000000000000001]
    t2 = Table(cols=[a, b, rng.integers(0, 2 ** 40, n).astype(np.int64)], names=["a", "b", "i"], frames=None)

    # T3: integer-only exact relation (Virtual's home ground)
    p = rng.integers(0, 1000, n).astype(np.int64)
    q = rng.integers(0, 1000, n).astype(np.int64)
    t3 = Table(cols=[p, q, (p + q).astype(np.int64), (5 * p - 2).astype(np.int64)], names=["p", "q", "s", "l"],
               frames=frames)

    # T4: +-Inf in the sample rows but no NaN payloads: Virtual crashes; its no-function stand-in would be exact.
    # Before the H2(b) fix this stand-in became the 'Virtual' reference; now all four keys must be null.
    x4 = (rng.integers(-100000, 100000, n) / 100.0).astype(np.float32)
    y4 = (np.float32(2.0) * x4 + np.float32(1.0)).astype(np.float32)
    x4.view(np.uint32)[11:13] = [0x7F800000, 0xFF800000]  # +Inf, -Inf (sklearn: 'Input y contains infinity')
    x4.view(np.uint32)[5] = 0x80000000                    # -0.0 (survives Virtual's writer)
    t4 = Table(cols=[x4, y4, k.copy(), j.copy()], names=["range_m", "rcs_dB", "track ü", "j"], frames=frames)
    return dict(T1_relations_specials=t1, T2_specials_only=t2, T3_integer_relations=t3, T4_inf_no_nan=t4)


def part2(out: Path):
    res, inv = {}, {}
    for name, t in make_tables().items():
        bd = out / "blobs" / name
        shutil.rmtree(bd, ignore_errors=True)
        enc = BV.encode_table(t, bd)
        flags, info = BV.decode_compare(t, bd)
        # assemble the row as fresh_verify.two_pool does, then finish it as main() does
        row = dict(file=name, **enc["extra"], **enc["sizes"])
        for kk in enc["sizes"]:
            row[kk + "_exact"] = bool(flags.get(kk, False))
        row = BV.finalize_row(row, bd, None)
        e = json.loads((bd / "encode.json").read_text(encoding="utf-8"))
        fun = json.loads((bd / "functions.json").read_text(encoding="utf-8"))
        nb, fb = row["_names_bytes"], row["_frames_bytes"]
        checks = dict(
            names_bytes=nb == len(BV.names_blob(t.names)),
            sizes_complete=all(row[kk] == e["archives"][kk] + fb + nb for kk in BV.KEYS if row.get(kk) is not None),
            names_verified_in_decode=all("field names differ" not in s for s in row.get("_notes", [])))
        if e["archives"]["b8_virtual"] is None:
            checks.update(
                all_keys_null=all(row.get(kk) is None and row.get(kk + "_exact") is False and row.get(f"_{kk}_error")
                                  for kk in BV.KEYS),
                h2b_null_with_reason=row["_min_exact_bytes"] is None and bool(row.get("_h2b_excluded")),
                empty_fn_informational=("_empty_fn_bytes" in row and "_empty_fn_exact" in row
                                        and not any(kk.startswith("empty") for kk in row if not kk.startswith("_"))))
        else:
            ex = [kk for kk in BV.KEYS if row.get(kk + "_exact")]
            checks.update(h2b_is_min_over_exact=(row["_min_exact_bytes"] == min(row[kk] for kk in ex)) if ex
                          else row["_min_exact_bytes"] is None)
        inv[name] = checks
        res[name] = dict(row={kk: v for kk, v in row.items() if kk not in ("_versions",)},
                         chosen=[c["sql"] for c in fun["as_released"].get("chosen", [])],
                         as_released_error=fun["as_released"].get("error"),
                         xs_chosen=[c["sql"] for c in fun["exact_safe"].get("chosen", [])],
                         empty_function_set_informational=fun.get("empty_function_set_informational"),
                         invariants=checks)
        print(name, json.dumps({kk: row.get(kk + "_exact") for kk in BV.KEYS}), "sizes",
              json.dumps({kk: row.get(kk) for kk in BV.KEYS}), "h2b", row["_min_exact_key"], row["_min_exact_bytes"],
              row.get("_h2b_excluded", ""), "empty_fn", row.get("_empty_fn_bytes"), row.get("_empty_fn_exact"),
              "invariants", json.dumps(checks), flush=True)
    return res, inv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "work" / "smoke" / "virtual" / "selftest"))
    ap.add_argument("--part1-only", action="store_true")
    a = ap.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    p1 = part1()
    print("part1", json.dumps(p1))
    bad = [k for k, v in p1.items() if not v]
    p2, inv = ({}, {}) if a.part1_only else part2(out)
    bad += [f"{t}.{k}" for t, c in inv.items() for k, v in c.items() if not v]
    if not a.part1_only:
        (out / "selftest.json").write_text(json.dumps(dict(part1=p1, part2=p2), indent=1), encoding="utf-8")
        print(f"wrote {out / 'selftest.json'}")
    print("failures:", bad or "none")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
