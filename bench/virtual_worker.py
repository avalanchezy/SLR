"""B8 Virtual worker. Runs ONLY in envs/virtual (Python 3.12, virtual-parquet 0.2.2); started as a subprocess by
bench/baselines_virtual.py (creatis side). It imports nothing from this project.

  encode <src.npz> <outdir> [--threads T]
      src.npz holds the columns c0..c{F-1} (neutral names inside Virtual; the registry field names are charged by the
      creatis side in names.bin); outdir/names.json gives their order.
      1. virtual.parquet: virtual.to_format(df) with the released defaults (model types, writer). The B8 archive
         "as released" (Snappy, pyarrow default dictionary, no BYTE_STREAM_SPLIT; v_size.py:12, utils.py:170).
      2. b1.parquet: the same virtualized table and its schema metadata (Virtual's 'functions' and 'schema' keys)
         re-written with the B1 Parquet writer of bench/baselines_parquet.py: the smallest of the four B1 variants
         {PLAIN, BYTE_STREAM_SPLIT on float columns} x {dictionary off, dictionary on non-float columns}, zstd-9.
         virtual.from_format still decodes it (it reads the functions from the metadata).
      3. xs.parquet / xs_b1.parquet ("exact-safe selection"): Virtual stores a virtualized float column as
         offset = target - f(parents) in the target type, so its reconstruction f + offset is not bitwise exact for
         binary floats (seen on nuScenes). The encoder decodes its own archive in-process, and every virtualized
         column that does not round-trip bitwise has its candidate functions removed from Virtual's own driller
         output; virtual.to_format(df, functions=<remaining candidates>, schema=<same schema>) is re-run (Virtual's
         optimizer, layout and writer unchanged) until the archive is exact or no virtualized column fails. If the
         as-released archive is already exact, xs is a byte copy of it (and xs_b1 of b1). Then the B1 re-write.
         xs exists ONLY when step 1 succeeded: it is a repair of Virtual's own selection.
      Failures of Virtual's own pipeline (step 1). Only deterministic, Virtual-internal errors are reported as a result
      (ValueError incl. sklearn/numpy.linalg, ArithmeticError, AssertionError, LookupError, TypeError, AttributeError,
      NotImplementedError, duckdb.Error except OperationalError/InterruptException/FatalException), and only if a
      second attempt fails with the same type and message. Then b8_virtual, b8_virtual_b1, b8_virtual_xs and
      b8_virtual_xs_b1 are all absent (encode.json 'errors'), and empty.parquet / empty_b1.parquet are written for
      information only: virtual.to_format(df, functions=[]) = Virtual's writer with no virtualized column (never a
      method key, never the H2(b) reference). Environment errors (MemoryError, OSError incl. sharing violations left
      after the retries, duckdb OperationalError such as OutOfMemoryException/IOException, interrupts) and any other
      exception are re-raised: the worker exits with EXIT_ENV (75) or 1, and the file becomes an {file, error} row.
      If an xs re-selection run crashes with a Virtual-internal error, xs/xs_b1 are absent with an error; 1 and 2 stay.
      4. functions.json: Virtual's discovered candidate functions (driller output), the size estimates, the chosen
         layout with the SQL reconstruction formula of every virtualized column, for both selections.
      5. encode.json: sizes, timings, and per archive the optimizer-time field that Virtual 0.2.2 writes into its
         'functions' metadata (v_optimizer.py:156 'time': cp3 - cp2, wall clock). That field is the only
         run-to-run variable byte content of a Virtual archive (it is stored in the KV metadata and again inside the
         base64 ARROW:schema), so archive sizes carry a few tens of bytes of noise; its text is logged.
  decode <archive.parquet> <out.npz> [--threads T]
      virtual.from_format(archive) -> DataFrame (Virtual's own decoder: duckdb query rewriting). Columns are written
      positionally as o0..o{F-1} (the decoder's SELECT order = schema order) with their names in <out>.json. The
      creatis side compares the words with the source re-loaded through adapters/registry.py.
      Exit codes: 0 ok; EXIT_VIRTUAL (2) Virtual's decoder raised a Virtual-internal error (counted as not exact);
      EXIT_ENV (75) environment error; 1 anything else (both reported as errors, never as a Virtual result).

Two hooks are installed into Virtual's 'utils' module, both without effect on the archive bytes:
  * dump_json_data (a no-op when prefix=None) is replaced by an in-memory deep copy, to log the driller candidates;
  * its 'json' attribute gets a stand-in that serializes numpy scalars (.item(), exact): Virtual 0.2.2 otherwise
    crashes in utils.add_metadata_pq with "Object of type float32 is not JSON serializable" whenever it selects a
    function on a float32 table.
Temporary files of Virtual (.virtual_duckdb-<hash>.parquet etc.) are created in the CWD; the caller sets the CWD to a
private per-file directory, so parallel workers never collide (the hash only depends on the column names).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

EXIT_VIRTUAL = 2   # Virtual-internal failure (deterministic, input dependent)
EXIT_ENV = 75      # environment / resource failure (EX_TEMPFAIL): re-run, never a Virtual result


# ------------------------------------------------------------------------------------------------ environment
def _limit_threads(threads: int):
    import duckdb
    import pyarrow as pa
    orig = duckdb.connect

    def connect(*a, **k):
        cfg = dict(k.pop("config", None) or {})
        cfg.setdefault("threads", threads)
        return orig(*a, config=cfg, **k)

    duckdb.connect = connect
    duckdb.execute(f"SET threads={int(threads)}")  # default connection used by duckdb.sql(...)
    pa.set_cpu_count(max(1, threads))


def _np_default(o):
    import numpy as np
    if isinstance(o, np.generic):
        return o.item()  # float32 -> Python float is exact
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


class _NpJson:
    """json stand-in for virtual/utils.py: identical except that numpy scalars are serialized (see module doc)."""

    def __getattr__(self, k):
        return getattr(json, k)

    @staticmethod
    def dumps(o, **kw):
        kw.setdefault("default", _np_default)
        return json.dumps(o, **kw)

    @staticmethod
    def dump(o, fp, **kw):
        kw.setdefault("default", _np_default)
        return json.dump(o, fp, **kw)


# ------------------------------------------------------------------------------------------------ error classes
def is_environment_error(e: BaseException) -> bool:
    """Resource / environment failures. They are never turned into a Virtual result."""
    if isinstance(e, (MemoryError, OSError, KeyboardInterrupt)):
        return True
    try:
        import duckdb
        return isinstance(e, (duckdb.OperationalError, duckdb.InterruptException, duckdb.FatalException))
    except Exception:
        return False


def is_virtual_internal(e: BaseException) -> bool:
    """Deterministic, input-dependent failures inside Virtual's pipeline (sklearn / numpy / pandas / duckdb reject the
    data, or a Virtual bug). Only these may be reported as 'Virtual failed on this file'."""
    if is_environment_error(e):
        return False
    internal = (ValueError, ArithmeticError, AssertionError, LookupError, TypeError, AttributeError,
                NotImplementedError)
    try:
        import duckdb
        internal = internal + (duckdb.Error,)
    except Exception:
        pass
    return isinstance(e, internal)


def _err_str(e: BaseException) -> str:
    return f"{type(e).__name__}: {str(e)[-400:]}"


class _Virtual:
    """Imports Virtual once, with the thread cap and the two hooks of the module doc."""

    def __init__(self, threads: int):
        _limit_threads(threads)
        import virtual
        self.v = virtual
        sys.path.insert(0, str(Path(virtual.__file__).resolve().parent))
        import v_reconstructor  # Virtual's own module (formula logging)
        self.recon = v_reconstructor
        self.captured = {}
        vutils = sys.modules["utils"]  # the top-level 'utils' module that virtual/interface.py calls

        def capture(data, json_data, component_name, prefix=None):
            try:
                self.captured[component_name] = copy.deepcopy(json_data)
            except Exception as e:  # logging only
                self.captured[component_name] = f"<uncopyable: {e}>"

        vutils.dump_json_data = capture
        for name in ("utils", "virtual.utils"):
            m = sys.modules.get(name)
            if m is not None and getattr(m, "json", None) is json:
                m.json = _NpJson()

    def to_format(self, df, path: Path, functions=None, schema=None, attempts: int = 4) -> float:
        """virtual.to_format on a private copy of df, retried only on Windows sharing violations (WinError 32: Virtual
        deletes its duckdb temp file right after reading it, and a scanner can still hold a handle). Any other error
        propagates. Returns the seconds of the successful attempt."""
        for k in range(attempts):
            _retry(lambda: path.unlink(missing_ok=True))  # Virtual ends with os.rename: the target must not exist
            _clean_virtual_temps(Path.cwd())
            d = df.copy(deep=True)  # every call sees the untouched source table
            t0 = time.perf_counter()
            try:
                self.v.to_format(d, str(path), functions=copy.deepcopy(functions), schema=copy.deepcopy(schema))
                return time.perf_counter() - t0
            except OSError as e:
                if not _is_sharing_violation(e) or k == attempts - 1:
                    raise
                print(f"[virtual_worker] sharing violation ({e}); retry {k + 1}", flush=True)
                time.sleep(2.0 * (k + 1))
            finally:
                del d

    def to_format_confirmed(self, df, path: Path, functions=None, schema=None):
        """to_format; a Virtual-internal failure counts only if a second attempt fails identically (deterministic).
        Returns (seconds or None, error string or None, first error of a transient failure or None)."""
        try:
            return self.to_format(df, path, functions, schema), None, None
        except Exception as e:
            if not is_virtual_internal(e):
                raise
            first = _err_str(e)
            print(f"[virtual_worker] Virtual failed ({first}); confirming with a second attempt", flush=True)
        try:
            return self.to_format(df, path, functions, schema), None, first
        except Exception as e:
            if not is_virtual_internal(e) or _err_str(e) != first:
                raise RuntimeError(f"non-reproducible Virtual failure: first {first}; then {_err_str(e)}") from e
            path.unlink(missing_ok=True)
            return None, first, None

    def from_format(self, path: Path):
        return self.v.from_format(str(path))


# ------------------------------------------------------------------------------------------------ helpers
def _is_sharing_violation(e: BaseException) -> bool:
    return isinstance(e, PermissionError) or getattr(e, "winerror", None) in (32, 33)


def _retry(fn, attempts: int = 6):
    for k in range(attempts):
        try:
            return fn()
        except OSError as e:
            if not _is_sharing_violation(e) or k == attempts - 1:
                raise
            time.sleep(0.5 * 2 ** k)


def _clean_virtual_temps(d: Path):
    for p in list(d.glob(".virtual_*.parquet")) + list(d.glob(".base_*.parquet")):
        try:
            _retry(lambda: p.unlink(missing_ok=True))
        except OSError:
            pass


def _jsonable(o):
    import numpy as np
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, np.generic):
        o = o.item()
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return repr(o)
    return o


def _compact_model(m):
    if not isinstance(m, dict):
        return m
    out = {k: m[k] for k in ("intercept", "coeffs", "config", "metrics") if k in m}
    return out or m


def _dist_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


_TIME_RE = re.compile(rb'"time":\s*([^,}\s]+)')


def _meta(path: Path):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(str(path))
    md = pf.schema_arrow.metadata or {}
    raw_fun = md.get(b"functions", b"")
    m = _TIME_RE.search(raw_fun)
    out = dict(
        md=md,
        meta_lens={k.decode("utf-8", "replace"): len(v) for k, v in md.items()},
        functions=json.loads(raw_fun.decode("utf-8")) if raw_fun else None,
        schema=json.loads(md[b"schema"].decode("utf-8")) if b"schema" in md else None,
        opt_time=m.group(1).decode("ascii", "replace") if m else None,  # Virtual's optimizer wall clock, as stored
        header=pf.schema_arrow.names,
        vcols=[(f.name, str(f.type)) for f in pf.schema_arrow])
    chosen = out["functions"].get("greedy", {}).get("chosen", []) if isinstance(out["functions"], dict) else []
    out["chosen"] = chosen
    out["targets"] = [it.get("target-name") for it in chosen]
    return out


def _b1_rewrite(src: Path, dst: Path):
    """B1 writer settings of bench/baselines_parquet.py on Virtual's table (+ its metadata); keep the smallest."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    t0 = time.perf_counter()
    table = pq.read_table(str(src))
    vnames = table.column_names
    floats = [f.name for f in table.schema if pa.types.is_floating(f.type)]
    variants = {}
    for enc in ("plain", "bss"):
        for dic in (False, True):
            kw = dict(compression="zstd", compression_level=9, use_dictionary=dic)
            if enc == "bss":
                kw["use_byte_stream_split"] = floats if floats else False
                kw["use_dictionary"] = [nm for nm in vnames if nm not in floats] if dic else False
            key = f"{enc}_{'dict' if dic else 'nodict'}"
            p = dst.with_name(f"{dst.stem}_{key}.parquet")
            pq.write_table(table, str(p), **kw)
            variants[key] = p.stat().st_size
    best = min(variants, key=lambda k: (variants[k], k))
    for k in variants:
        p = dst.with_name(f"{dst.stem}_{k}.parquet")
        if k == best:
            _retry(lambda: os.replace(p, dst))
        else:
            _retry(lambda: p.unlink())
    md_src = pq.ParquetFile(str(src)).schema_arrow.metadata or {}
    md_dst = pq.ParquetFile(str(dst)).schema_arrow.metadata or {}
    assert md_dst.get(b"functions") == md_src.get(b"functions") and md_dst.get(b"schema") == md_src.get(b"schema"), \
        "B1 re-write lost Virtual's metadata"
    return dict(variant=best, bytes=variants[best], variants=variants, seconds=round(time.perf_counter() - t0, 4))


def _words(a):
    import numpy as np
    a = np.ascontiguousarray(a)
    return a.view(f"u{a.dtype.itemsize}") if a.dtype.itemsize in (1, 2, 4, 8) else a.view(np.uint8)


def _failing_columns(V: _Virtual, path: Path, names, src_cols):
    """Encoder-side self-check (same rule as the creatis verifier): decode with Virtual's decoder in this process,
    match columns by position, cast to the source dtype if the decoder promoted it, compare words. If Virtual's
    decoder itself fails (Virtual-internal error), every column counts as failing; environment errors propagate."""
    import numpy as np
    try:
        back = V.from_format(path)
    except Exception as e:
        if not is_virtual_internal(e):
            raise
        print(f"[virtual_worker] own decode failed: {_err_str(e)}", flush=True)
        return list(names)
    if len(back.columns) != len(names) or len(back) != len(src_cols[0]):
        return list(names)
    bad = []
    for i, nm in enumerate(names):
        src = src_cols[i]
        dec = back.iloc[:, i].to_numpy()
        if dec.dtype != src.dtype:
            if dec.dtype.kind == "O":
                bad.append(nm)
                continue
            with np.errstate(all="ignore"):
                dec = dec.astype(src.dtype)
        if not np.array_equal(_words(dec), _words(src)):
            bad.append(nm)
    return bad


def _formulas(V: _Virtual, meta):
    out = []
    for it in meta["chosen"]:
        try:
            _, f = V.recon.generate_formula(meta["schema"], meta["header"], it, meta["chosen"], enforce_replacement=True)
        except Exception as e:  # logging only
            f = f"<formula error {type(e).__name__}: {e}>"
        mt = it.get("model-type")
        out.append(dict(target=it.get("target-name"), model_type=mt,
                        model=_compact_model(it.get(mt)) if mt else None, sql=f))
    return out


def _selection_log(V: _Virtual, m, **kw):
    return dict(n_chosen=len(m["chosen"]), chosen=_formulas(V, m), virtual_columns=m["vcols"],
                metadata_bytes=m["meta_lens"], optimizer_time_field=m["opt_time"], **kw)


# ------------------------------------------------------------------------------------------------ commands
def encode(src: Path, outdir: Path, threads: int):
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    V = _Virtual(threads)
    z = np.load(src)
    nf = outdir / "names.json"
    names = json.loads(nf.read_text(encoding="utf-8")) if nf.exists() else list(z.files)
    src_cols = [np.ascontiguousarray(z[k]) for k in names]
    z.close()
    df = pd.DataFrame({k: c for k, c in zip(names, src_cols)})
    A, B1, XS, XB1 = (outdir / f for f in ("virtual.parquet", "b1.parquet", "xs.parquet", "xs_b1.parquet"))
    E0, E1 = outdir / "empty.parquet", outdir / "empty_b1.parquet"
    errors, notes = {}, []

    # 1. as released
    V.captured.clear()
    enc_s, errA, transient = V.to_format_confirmed(df, A)
    if transient:
        notes.append(f"as-released to_format failed once and then succeeded: {transient}")
    driller = copy.deepcopy(V.captured.get("driller"))
    schema_in = copy.deepcopy(V.captured.get("schema"))
    estimates = copy.deepcopy(V.captured.get("estimates"))
    schema_arg = copy.deepcopy(schema_in) if isinstance(schema_in, list) else None
    mA = _meta(A) if errA is None else None
    if errA is not None:
        for k in ("b8_virtual", "b8_virtual_b1"):
            errors[k] = errA
        for k in ("b8_virtual_xs", "b8_virtual_xs_b1"):
            errors[k] = ("as-released pipeline failed, so there is no Virtual selection to repair "
                         f"(the empty-function-set archive is informational only): {errA}")

    # 2. B1 re-write
    b1 = _b1_rewrite(A, B1) if mA is not None else None

    # 3. exact-safe selection (only as a repair of a successful as-released run)
    t0 = time.perf_counter()
    cands = driller if isinstance(driller, list) else []
    fails0 = _failing_columns(V, A, names, src_cols) if mA is not None else None
    fails, mX, iters, drop, stop, xs_b1, xs_err = fails0, mA, 0, set(), "as-released exact", None, None
    empty = None
    if mA is None:
        stop = "as-released pipeline failed; no exact-safe selection"
        fails = None
        # informational only: Virtual's writer with no virtualized column
        e_s, e_err, _ = V.to_format_confirmed(df, E0, functions=[], schema=schema_arg)
        if e_err is None:
            mE = _meta(E0)
            e_fails = _failing_columns(V, E0, names, src_cols)
            e_b1 = _b1_rewrite(E0, E1)
            empty = dict(bytes=dict(empty=E0.stat().st_size, empty_b1=e_b1["bytes"]), b1_variant=e_b1["variant"],
                         fails_at_encode=e_fails, opt_time=dict(empty=mE["opt_time"], empty_b1=mE["opt_time"]),
                         seconds=round(e_s, 4))
        else:
            empty = dict(error=e_err)
    elif fails0:
        stop = "exact"
        while fails:
            repair = set(fails) & set(mX["targets"])
            if not repair:
                stop = "failing columns are not virtualized; not repairable by selection"
                break
            if iters > len(cands) + 1:
                stop = "iteration limit"
                break
            drop |= repair
            iters += 1
            keep = [c for c in cands if c.get("target-name") not in drop]
            _, xs_err, tr = V.to_format_confirmed(df, XS, functions=copy.deepcopy(keep), schema=schema_arg)
            if tr:
                notes.append(f"xs to_format failed once and then succeeded: {tr}")
            if xs_err is not None:
                stop = f"exact-safe re-selection crashed in Virtual: {xs_err}"
                break
            mX = _meta(XS)
            fails = _failing_columns(V, XS, names, src_cols)
    dropped = sorted(drop, key=lambda s: (len(s), s))
    if mA is not None and xs_err is None:
        if iters:
            xs_b1 = _b1_rewrite(XS, XB1)
        else:  # no re-selection happened: xs = as released (byte copies)
            shutil.copyfile(A, XS)
            shutil.copyfile(B1, XB1)
            xs_b1 = dict(b1)
            xs_b1["seconds"] = 0.0
    elif xs_err is not None:
        for k in ("b8_virtual_xs", "b8_virtual_xs_b1"):
            errors[k] = f"exact-safe re-selection crashed in Virtual: {xs_err}"
        XS.unlink(missing_ok=True)
        mX = None
    else:
        mX = None
    xs_s = time.perf_counter() - t0

    # 4. functions log
    try:
        candidates = [dict(target=c.get("target-name"),
                           models={m: _compact_model(v) for m, v in (c.get("models") or {}).items()})
                      for c in driller] if isinstance(driller, list) else driller
    except Exception as e:  # logging only
        candidates = f"<driller output not loggable: {e}>"
    log = dict(virtual_version=_dist_version("virtual-parquet"),
               n_candidates=(len(candidates) if isinstance(candidates, list) else None), candidates=candidates,
               estimates=estimates,
               as_released=(_selection_log(V, mA, failing_columns_at_encode=fails0) if mA is not None
                            else dict(error=errA)),
               exact_safe=(_selection_log(V, mX, dropped_targets=dropped, iterations=iters,
                                          failing_columns_at_encode=fails, stop=stop) if mX is not None
                           else dict(error=errors.get("b8_virtual_xs"), stop=stop, dropped_targets=dropped)),
               empty_function_set_informational=empty, notes=notes)
    (outdir / "functions.json").write_text(json.dumps(_jsonable(log), indent=1), encoding="utf-8")

    # 5. summary
    archives = dict(b8_virtual=A.stat().st_size if mA is not None else None,
                    b8_virtual_b1=b1["bytes"] if b1 else None,
                    b8_virtual_xs=XS.stat().st_size if mX is not None else None,
                    b8_virtual_xs_b1=xs_b1["bytes"] if (mX is not None and xs_b1) else None)
    opt_time = dict(b8_virtual=mA["opt_time"] if mA else None, b8_virtual_b1=mA["opt_time"] if mA else None,
                    b8_virtual_xs=mX["opt_time"] if mX else None, b8_virtual_xs_b1=mX["opt_time"] if mX else None)
    res = dict(archives=archives, errors=errors, notes=notes, opt_time=opt_time, empty=empty,
               b1_variant=b1["variant"] if b1 else None, b1_variants=b1["variants"] if b1 else None,
               xs_b1_variant=xs_b1["variant"] if (mX is not None and xs_b1) else None,
               xs_b1_variants=xs_b1["variants"] if (mX is not None and xs_b1) else None,
               n_chosen=len(mA["chosen"]) if mA is not None else None,
               xs_n_chosen=len(mX["chosen"]) if mX is not None else None,
               xs_dropped=dropped, xs_iterations=iters, xs_stop=stop, fails_at_encode=fails0,
               xs_fails_at_encode=fails if mX is not None else None,
               n_virtual_columns=len(mA["vcols"]) if mA is not None else None,
               metadata_bytes=mA["meta_lens"] if mA is not None else None,
               encode_s=round(enc_s, 4) if enc_s is not None else None, b1_s=b1["seconds"] if b1 else None,
               xs_s=round(xs_s, 4), threads=threads,
               versions=dict(virtual=_dist_version("virtual-parquet"), duckdb=_dist_version("duckdb"),
                             pyarrow=pa.__version__, pandas=pd.__version__, numpy=np.__version__,
                             python=sys.version.split()[0]))
    (outdir / "encode.json").write_text(json.dumps(_jsonable(res)), encoding="utf-8")
    print(json.dumps(_jsonable(dict(archives=archives, errors=errors, n_chosen=res["n_chosen"],
                                    xs_n_chosen=res["xs_n_chosen"], fails=fails0, xs_fails=res["xs_fails_at_encode"],
                                    empty=empty))))


def decode(arch: Path, out: Path, threads: int):
    import numpy as np
    V = _Virtual(threads)
    t0 = time.perf_counter()
    df = V.from_format(arch)
    dec_s = time.perf_counter() - t0
    arrs, info = {}, []
    for i, c in enumerate(df.columns):
        a = df.iloc[:, i].to_numpy()
        info.append(dict(name=str(c), dtype=str(a.dtype)))
        arrs[f"o{i}"] = np.ascontiguousarray(a)
    np.savez(out, **arrs)
    out.with_suffix(".json").write_text(json.dumps(dict(columns=info, decode_s=round(dec_s, 4), n=int(len(df)))),
                                        encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["encode", "decode"])
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    try:
        if a.cmd == "encode":
            encode(Path(a.src).resolve(), Path(a.out).resolve(), a.threads)
        else:
            decode(Path(a.src).resolve(), Path(a.out).resolve(), a.threads)
    except Exception as e:
        traceback.print_exc()
        sys.stdout.flush()
        if is_environment_error(e):
            print(f"[virtual_worker] environment error: {_err_str(e)}", flush=True)
            sys.exit(EXIT_ENV)
        if a.cmd == "decode" and is_virtual_internal(e):
            print(f"[virtual_worker] Virtual's decoder failed: {_err_str(e)}", flush=True)
            sys.exit(EXIT_VIRTUAL)
        sys.exit(1)


if __name__ == "__main__":
    main()
