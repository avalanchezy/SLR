"""B4: VIREL-class re-implementation (PROTOCOL 3.2, B4). LABELLED RE-IMPLEMENTATION: VIREL has no public code.

Reference: Y. Zhang, J. Lin, H. Chen, "VIREL: Route-Local Lattice Residual Compression for Exact and Error-Bounded
Floating-Point Time Series", arXiv:2607.22433 (v3, 2026-10-26). Only the exact contract (VIREL-Exact) is
re-implemented, per float field (root layer only; no cross-field relations, no discrete fields, no frame table).

What is re-implemented (paper section in brackets):
  * least decimal scale per value [IV-A, Def. 2]: q_s(x) = rint(x (x) 10^s) in binary64, s = 0..18; x is ADMITTED at s
    iff x (x) 10^s is finite, |q| < 2^53 and bits(R(q, s)) == bits(x) with the decoder's own replay
    R(q, s) = double(q) / 10^s (correctly rounded IEEE division). s*(x) = least admitted s. -0.0, NaN, +-Inf and
    values with no admitted s <= 18 ("long binary fractions") are never admitted.
    f32 PORT (the paper only treats binary64): same q and s, replay R32(q, s) = fl32(double(q) / 10^s), bitwise
    against the 32-bit word; binary-lane words and raw exception words are 32 bits.
  * lanes [Def. 3]: per page a plan of <= 4 decimal scales S_1 < ... < S_L; lane j holds the values with
    S_{j-1} < s* <= S_j at coordinate u = q* 10^(S_j - s*) if |u| < 2^53. Values no lane holds are exceptions; with
    >= 8 of them a BINARY lane holds their raw words as coordinates (differences mod 2^64). The route (lane of every
    non-exception position) is one more integer stream.
  * stream coder [VI]: each stream = anchor(s) + steps (first or second differences, Upper allows both; the route
    may also be coded undifferenced), all steps divided by their exact gcd g = gcd|z_i|; then the cheapest of the
    page-local representations: CONST; BASE (base step with <= m/16 exceptions, Exp-Golomb gaps and offsets);
    BLOCKS (8-value blocks of zigzag steps, each at the width of its widest step, width changes Exp-Golomb coded).
    The stream header names the order, representation, anchors and gcd, so the decoder performs no search.
  * exceptions [VI]: raw words, positions as Exp-Golomb gaps or a bitmap, whichever is shorter.
  * raw page: one tag byte + the n words when the coded page is not shorter [VI].
  * page size 1024 values (the paper's storage setting). Plan search, profile "upper" (default; the paper's
    headline profile): binary-only plan, every single-lane plan, then greedy lane insertion up to 4 decimal lanes,
    <= 80 candidate plans per page, every candidate priced EXACTLY in bits under the representations above.
    Profile "fast" (--profile fast): the paper's Fast ranking proxy (order-1 block widths after gcd, route at its
    empirical entropy, 72 bits per binary64 exception / 40 per binary32 exception), then the proxy winner is priced
    exactly against the single lane at the page's largest scale. On 3 DESIGN files upper was 0.99-1.009x fast in
    bytes at ~2x the encode time (work/smoke/virel/fast_vs_upper.json). A chosen plan is replayed once more; any
    mismatch would turn the page raw (never observed; counted as replay_fail_pages).

Not re-implemented (stated deviations): the two rANS representations (hybrid and dictionary rANS of the Upper
profile; under-specified and impractical in Python), the coarse/residue split g2*k + rho, rational lattices for
averages, and VIREL-EB. To keep the comparison from favouring SLR through the missing entropy coder, the SAME
VIREL integer streams are also coded by two generic back-ends, and each field keeps the smallest container:
  backend 0 "page"    : the VIREL bit-level page coder above (faithful to the paper's Fast-class representations);
  backend 1 "pagezstd": zstd-9 over the backend-0 byte stream ("FOR bit-packing + zstd-9");
  backend 2 "streams" : the VIREL integer streams (plans/anchors/gcds as uvarints; route ids; exception positions;
                        raw words; gcd-divided zigzag steps) concatenated per field and coded column-wise by the best
                        of zstd-9 / byte-shuffled zstd-9 / pco Auto (pcodec 1.0.4, C1) - the same back-end family
                        SLR uses. Plans are the ones chosen under backend-0 pricing.
Field container = 1 byte (backend<<4 | word bytes) + uvarint(n) + payload; every byte is charged.

Output (one row per file): results/<dataset>/<split>/baselines/b4_virel.jsonl
  b4_virel_floats         total bytes of all float-field containers (root layer only; informational, NOT a file).
  b4_virel_floats_exact   bitwise equality of every float field, decoded in a fresh process (bench/fresh_verify).
  _float_fields           names of the float fields, in table order.
  _field_bytes            {name: chosen container bytes}  -> compare with SLR-L1 report fields[] (kind 'root').
  _field_detail           {name: {dtype, backend, page, pagezstd, streams, pages, raw_pages, admitted, exceptions,
                                  binary_lane_values, lanes_hist, ...}}
  _b4_virel_page_floats / _b4_virel_pagezstd_floats / _b4_virel_streams_floats   per-back-end totals (informational)
  _raw_float_bytes, _encode_s.
Root-layer comparison (PROTOCOL B4): per file, b4_virel_floats vs the SLR-L1 root bytes of the SAME float fields,
i.e. sum over name in _float_fields of fields[j].bytes (kind 'root') in results/<ds>/<split>/slr-l1-pco/reports/<fid>.json
(identical to that report's root_bytes[str(j)]); if slr-l1-pco was not run, root_bytes[str(j)] of the slr-pco report
(equal to slr-l1-pco fields[].bytes on all 366 files where both exist). NEVER slr-zstd / slr-l1-zstd root bytes: those
are zstd-only root routes (larger), while B4's "streams" back-end may use pco. SLR-L1 reports with mode == 1 stored
the type-split fallback, not the L1 roots (slr-l1-pco mode 1 <=> slr-pco roots_only_bytes > fallback_bytes, 366/366):
flag those files and report the pooled ratio with and without them. Never against complete-file sizes; there is no
_plus_discrete key.

python -B bench/baselines_b4_virel.py <dataset> <split> [--workers 4] [--files a,b] [--profile upper|fast]
                                      [--out F] [--blob-root DIR] [--keep] [--rows N (smoke only)]
python -B bench/baselines_b4_virel.py <dataset> <split> --timing [--files f] [--reps 5] [--warmup 1]
   -> results/<ds>/<split>/timing_tierb/b4_virel_python.jsonl: Tier B (Python reference). Deliberately NOT under
      results/<ds>/<split>/timing/ (the Tier A directory), so it can never land in a Tier A column (PROTOCOL 4.3).
      Rows carry no 'raw_bytes' key: _raw_float_bytes (bytes actually coded and timed = the base for any MB/s) and
      _raw_record_bytes (whole table, Table.bytes_raw(), for reference only).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "adapters", ROOT / "bench"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

VERSION = 1
PAGE = 1024
SMAX = 18
MAX_DEC_LANES = 4
MAX_CAND = 80
MIN_BIN = 8
CONST, BASE, BLOCKS = 0, 1, 2
MASK64 = (1 << 64) - 1
UINT = {4: np.uint32, 8: np.uint64}
FLT = {4: np.float32, 8: np.float64}
P10F = np.array([10.0 ** s for s in range(SMAX + 1)], dtype=np.float64)    # exact for s <= 22
P10I = np.array([10 ** s for s in range(SMAX + 1)], dtype=np.int64)
LIFT = np.array([(2 ** 53 - 1) // 10 ** d for d in range(SMAX + 1)], dtype=np.int64)
LIFT_ASC = LIFT[::-1].copy()
POW2 = np.array([1 << k for k in range(64)], dtype=np.uint64)
TWO53 = float(2 ** 53)
Z9 = zstd.ZstdCompressor(level=9)
U1, U0 = np.uint64(1), np.uint64(0)


# ---------------------------------------------------------------- integer helpers
def bitlen(u):
    """uint64 array -> int64 bit lengths (0 for 0)."""
    return np.searchsorted(POW2, u, side="right").astype(np.int64)


def zz(d):
    d = np.asarray(d).astype(np.int64, copy=False)
    return ((d << 1) ^ (d >> 63)).view(np.uint64)


def unzz(z):
    z = np.asarray(z).astype(np.uint64, copy=False)
    return (z >> U1) ^ (U0 - (z & U1))


def zz_s(v: int) -> int:        # signed python int in [-2^63, 2^63) -> uint
    return ((v << 1) ^ (v >> 63)) & MASK64


def unzz_s(z: int) -> int:      # -> uint64 bit pattern as python int
    return ((z >> 1) ^ -(z & 1)) & MASK64


def signed(u: int) -> int:
    return u - (1 << 64) if u >= (1 << 63) else u


def eglen(v):
    """Exp-Golomb length of non-negative ints (< 2^63)."""
    return 2 * bitlen(np.asarray(v, dtype=np.uint64) + U1) - 1


def eglen_s(v: int) -> int:
    return 2 * (v + 1).bit_length() - 1


def uvarint(x: int) -> bytes:
    out = bytearray()
    while True:
        b = x & 0x7F
        x >>= 7
        if x:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def read_uvarint(buf, p):
    x = s = 0
    while True:
        b = buf[p]
        p += 1
        x |= (b & 0x7F) << s
        if not b & 0x80:
            return x, p
        s += 7


# ---------------------------------------------------------------- bit I/O (MSB first)
def pack_bits(V, W, T):
    """MSB-first concatenation of the low W[i] bits of V[i] (1 <= W <= 64), O(len(V)): every value lands in at most
    two big-endian 64-bit words; contributions never overlap, so per-word sums equal ORs."""
    off = np.cumsum(W) - W
    k0 = off >> 6
    r = (off & 63)
    nw = (T + 63) // 64 + 1
    out = np.zeros(nw, dtype=np.uint64)
    st = r + W > 64
    sh = np.where(st, r + W - 64, 64 - r - W).astype(np.uint64)
    first = np.where(st, V >> sh, V << sh)
    starts = np.flatnonzero(np.r_[True, k0[1:] != k0[:-1]])
    out[k0[starts]] += np.add.reduceat(first, starts)
    if st.any():
        out[k0[st] + 1] += V[st] << (128 - r[st] - W[st]).astype(np.uint64)
    return out.astype(">u8").tobytes()[:(T + 7) // 8]


class BitWriter:
    def __init__(self):
        self.out = bytearray()
        self.chunks = []
        self.sv, self.sw = [], []
        self.nbits = 0

    def put(self, val: int, width: int):
        if width:
            self.sv.append(val)
            self.sw.append(width)
            self.nbits += width

    def eg(self, v: int):
        assert 0 <= v < (1 << 63)
        x = v + 1
        L = x.bit_length()
        if L > 1:
            self.put(0, L - 1)
        self.put(x, L)

    def lp(self, v: int):          # 7-bit length prefix + value
        L = v.bit_length()
        self.put(L, 7)
        self.put(v, L)

    def _flush_scalars(self):
        if self.sv:
            self.chunks.append((np.array(self.sv, dtype=np.uint64), np.array(self.sw, dtype=np.int64)))
            self.sv, self.sw = [], []

    def arr(self, vals, widths):
        self._flush_scalars()
        vals = np.asarray(vals, dtype=np.uint64)
        widths = np.asarray(widths, dtype=np.int64)
        self.chunks.append((vals, widths))
        self.nbits += int(widths.sum())

    def eg_arr(self, v):
        v = np.asarray(v, dtype=np.uint64)
        if v.size == 0:
            return
        assert int(v.max()) < (1 << 63)
        x = v + U1
        L = bitlen(x)
        vals = np.stack([np.zeros_like(x), x], 1).ravel()
        wid = np.stack([L - 1, L], 1).ravel()
        self.arr(vals, wid)

    def align(self, flush_bits=1 << 18):
        """Pad to a byte boundary; expand the pending bits once enough have accumulated (amortises overhead)."""
        self.put(0, (-self.nbits) % 8)
        if self.nbits >= flush_bits:
            self.align_flush()

    def align_flush(self):
        pad = (-self.nbits) % 8
        self.put(0, pad)
        self._flush_scalars()
        if self.chunks:
            V = np.concatenate([c[0] for c in self.chunks])
            W = np.concatenate([c[1] for c in self.chunks])
            nz = W > 0
            V, W = V[nz], W[nz]
            T = int(W.sum())
            self.out += pack_bits(V, W, T)
        self.chunks = []
        self.nbits = 0

    def getvalue(self) -> bytes:
        self.align_flush()
        return bytes(self.out)


class BitReader:
    """MSB-first reader over a byte string. Bits are materialised in a sliding window (callers announce an upper
    bound with ensure() at every page start: a page never exceeds 8 + 8*W*n bits), so memory stays bounded."""
    WIN = 1 << 22

    def __init__(self, data: bytes):
        self.data = bytes(data)
        self.nbits_total = 8 * len(self.data)
        self.p = self.base = self.end = 0
        self.bits, self.s = np.zeros(0, dtype=np.uint8), ""

    def ensure(self, nbits: int):
        if self.p + nbits <= self.end:
            return
        b0 = self.p // 8
        b1 = min(len(self.data), b0 + (max(self.WIN, nbits) + 64) // 8)
        self.bits = np.unpackbits(np.frombuffer(self.data, dtype=np.uint8, count=b1 - b0, offset=b0))
        self.s = (self.bits + 48).tobytes().decode("ascii")
        self.base, self.end = 8 * b0, 8 * b1

    def get(self, n: int) -> int:
        if n == 0:
            return 0
        i = self.p - self.base
        v = int(self.s[i:i + n], 2)
        self.p += n
        return v

    def eg(self) -> int:
        i = self.p - self.base
        z = self.s.index("1", i)
        L = z - i + 1
        v = int(self.s[z:z + L], 2) - 1
        self.p += 2 * L - 1
        return v

    def lp(self) -> int:
        return self.get(self.get(7))

    def arr(self, widths):
        widths = np.asarray(widths, dtype=np.int64)
        out = np.zeros(widths.size, dtype=np.uint64)
        nz = widths > 0
        W = widths[nz]
        T = int(W.sum())
        if T:
            i = self.p - self.base
            idx = np.repeat(np.arange(W.size), W)
            starts = np.cumsum(W) - W
            j = np.arange(T, dtype=np.int64) - np.repeat(starts, W)
            sh = (W[idx] - 1 - j).astype(np.uint64)
            b = self.bits[i:i + T].astype(np.uint64) << sh
            out[nz] = np.add.reduceat(b, starts)
            self.p += T
        return out

    def align(self):
        self.p = (self.p + 7) // 8 * 8


# ---------------------------------------------------------------- least decimal scale (replay admission)
def least_scale(x, chunk=1 << 20):
    """Per value: s* (int8, -1 = never admitted) and q* (int64). Replay = the decoder's own arithmetic."""
    if x.size > chunk:
        parts = [least_scale(x[i:i + chunk], chunk) for i in range(0, x.size, chunk)]
        return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    W = x.dtype.itemsize
    dt = FLT[W]
    wd = x.view(UINT[W])
    xd = x.astype(np.float64)
    n = x.size
    s = np.full(n, -1, dtype=np.int8)
    q = np.zeros(n, dtype=np.int64)
    rem = np.flatnonzero(np.isfinite(xd))
    with np.errstate(all="ignore"):
        for S in range(SMAX + 1):
            if rem.size == 0:
                break
            p = xd[rem] * P10F[S]
            qf = np.rint(p)
            ok = np.isfinite(p) & (np.abs(qf) < TWO53)
            qi = np.where(ok, qf, 0.0).astype(np.int64)
            rep = (qi.astype(np.float64) / P10F[S]).astype(dt)
            ok &= rep.view(UINT[W]) == wd[rem]
            hit = rem[ok]
            s[hit] = S
            q[hit] = qi[ok]
            rem = rem[~ok]
    return s, q


def replay(u_i64, S, W):
    with np.errstate(all="ignore"):
        return (u_i64.astype(np.float64) / P10F[S]).astype(FLT[W]).view(UINT[W])


# ---------------------------------------------------------------- stream coder
class Stream:
    __slots__ = ("bits", "order", "rep", "anchors", "g", "dp", "b", "pos", "off", "w", "cnt", "m")


def _stream_k(a, k):
    st = Stream()
    st.order, st.m = k, a.size
    anchors, d = [], a
    for _ in range(k):
        anchors.append(int(d[0]))
        d = d[1:] - d[:-1]                       # uint64, wraps mod 2^64
    st.anchors = anchors
    hdr = 4 + sum(7 + zz_s(signed(x)).bit_length() for x in anchors)
    m2 = d.size
    st.g, st.dp = 0, None
    if m2 == 0:
        st.rep, st.bits = CONST, hdr
        return st
    di = d.view(np.int64)
    absd = np.where(di < 0, U0 - d, d)
    g = int(np.gcd.reduce(absd))
    if g == 0:
        st.rep, st.bits = CONST, hdr
        return st
    if g == 1:
        dp = di
    elif g < (1 << 63):
        dp = di // np.int64(g)
    else:
        dp = np.where(di != 0, np.int64(-1), np.int64(0))
    st.g, st.dp = g, dp
    hdr += 7 + g.bit_length()
    z = zz(dp)
    nb = (m2 + 7) // 8
    zp = np.zeros(nb * 8, dtype=np.uint64)
    zp[:m2] = z
    w = bitlen(zp.reshape(nb, 8).max(1))
    cnt = np.full(nb, 8, dtype=np.int64)
    cnt[-1] = m2 - 8 * (nb - 1)
    bits_blocks = 7 + int(eglen(zz(np.diff(w))).sum()) + int((cnt * w).sum())
    st.rep, st.bits, st.w, st.cnt = BLOCKS, hdr + bits_blocks, w, cnt
    b = np.partition(dp, m2 // 2)[m2 // 2]      # the majority value, if one exists, is the median
    mask = dp != b
    e = int(mask.sum())
    if e <= m2 // 16:
        pos = np.flatnonzero(mask)
        off = zz(dp[mask] - b)
        if off.size == 0 or int(off.max()) < (1 << 62):
            gaps = np.diff(pos, prepend=-1) - 1
            bits_base = 7 + zz_s(int(b)).bit_length() + eglen_s(e) + int(eglen(gaps).sum()) + int(eglen(off).sum())
            if hdr + bits_base < st.bits:
                st.rep, st.bits, st.b, st.pos, st.off = BASE, hdr + bits_base, int(b), pos, off
    return st


def stream_best(a, orders):
    best = None
    for k in orders:
        if k > a.size:
            continue
        st = _stream_k(a, k)
        if best is None or st.bits < best.bits:
            best = st
    return best


def put_stream(bw: BitWriter, st: Stream):
    bw.put(st.order, 2)
    bw.put(st.rep, 2)
    for x in st.anchors:
        bw.lp(zz_s(signed(x)))
    if st.rep == CONST:
        return
    bw.lp(st.g)
    if st.rep == BASE:
        bw.lp(zz_s(st.b))
        bw.eg(int(st.pos.size))
        bw.eg_arr(np.diff(st.pos, prepend=-1) - 1)
        bw.eg_arr(st.off)
    else:
        bw.put(int(st.w[0]), 7)
        bw.eg_arr(zz(np.diff(st.w)))
        bw.arr(zz(st.dp), np.repeat(st.w, st.cnt))


def _integrate(d, anchors):
    for x in reversed(anchors):
        d = np.cumsum(np.concatenate([np.array([x], dtype=np.uint64), d]), dtype=np.uint64)
    return d


def get_stream(br: BitReader, m: int):
    k = br.get(2)
    rep = br.get(2)
    anchors = [unzz_s(br.lp()) for _ in range(k)]
    m2 = m - k
    if rep == CONST:
        d = np.zeros(m2, dtype=np.uint64)
    else:
        g = br.lp()
        if rep == BASE:
            b = unzz_s(br.lp())
            e = br.eg()
            gaps = np.array([br.eg() for _ in range(e)], dtype=np.int64)
            offs = np.array([br.eg() for _ in range(e)], dtype=np.uint64)
            dp = np.full(m2, b, dtype=np.uint64)
            if e:
                pos = np.cumsum(gaps + 1) - 1
                dp[pos] = np.uint64(b) + unzz(offs)
        elif rep == BLOCKS:
            nb = (m2 + 7) // 8
            w = [br.get(7)]
            for _ in range(nb - 1):
                w.append(w[-1] + signed(unzz_s(br.eg())))
            cnt = np.full(nb, 8, dtype=np.int64)
            cnt[-1] = m2 - 8 * (nb - 1)
            dp = unzz(br.arr(np.repeat(np.array(w, dtype=np.int64), cnt)))
        else:
            raise ValueError(f"bad stream representation {rep}")
        d = dp * np.uint64(g)
    return _integrate(d, anchors)


# ---------------------------------------------------------------- page model
class Plan:
    __slots__ = ("bits", "S", "hb", "exc", "lane", "u", "keep", "route", "lanes", "route_vals", "exc_bitmap")


class PageCtx:
    """One page: per-value (s*, q*, word). D = distinct admitted scales; rank = index of s* in D (-1: none).
    maxok = largest lift Delta with |q| 10^Delta < 2^53. A decimal lane is fully determined by its (previous scale,
    scale) pair and the binary lane by the unassigned set, so lane streams/proxies are cached per page."""

    def __init__(self, s, q, wd, W):
        self.s, self.q, self.wd, self.W, self.n = s, q, wd, W, s.size
        self.D = np.unique(s[s >= 0])
        self.Dl = [int(v) for v in self.D]
        self.rank = np.where(s >= 0, np.searchsorted(self.D, s), -1)
        dec = self.rank >= 0
        self.cntD = np.bincount(self.rank[dec], minlength=len(self.Dl)).tolist()
        self.n_nondec = int((~dec).sum())
        self.maxok = SMAX - np.searchsorted(LIFT_ASC, np.abs(q), side="left")
        self.fail = None
        if (self.maxok[dec] < SMAX).any():
            h = np.zeros((len(self.Dl), SMAX + 1), dtype=np.int64)
            np.add.at(h, (self.rank[dec], self.maxok[dec]), 1)
            cs = np.cumsum(h, axis=1)
            self.fail = np.concatenate([np.zeros((len(self.Dl), 1), dtype=np.int64), cs[:, :-1]], 1).tolist()
        self.exact, self.proxy = {}, {}

    def _map(self, S):
        lanes, deltas, j, L = [], [], 0, len(S)
        for sc in self.Dl:
            while j < L and S[j] < sc:
                j += 1
            if j < L:
                lanes.append(j)
                deltas.append(S[j] - sc)
            else:
                lanes.append(-1)
                deltas.append(0)
        return lanes, deltas

    def assign(self, S):
        lanes, deltas = self._map(S)
        lt = np.array(lanes + [-1], dtype=np.int64)          # rank -1 picks the trailing -1
        dt = np.array(deltas + [0], dtype=np.int64)
        lane = lt[self.rank]
        dl = dt[self.rank]
        ok = (lane >= 0) & (self.maxok >= dl)
        lane = np.where(ok, lane, -1)
        u = np.zeros(self.n, dtype=np.uint64)
        u[ok] = (self.q[ok] * P10I[dl[ok]]).view(np.uint64)
        un = ~ok
        k = int(un.sum())
        hb = k >= MIN_BIN
        if hb:
            lane[un] = len(S)
            u[un] = self.wd[un]
        return lane, u, un, k, hb

    def header_bits(self, S):
        L = len(S)
        return 8 + 5 + (5 + sum(eglen_s(S[i] - S[i - 1] - 1) for i in range(1, L)) if L else 0)

    # ---- exact pricing (the representations actually written)
    def price_exact(self, S):
        S = tuple(S)
        lane, u, un, k, hb = self.assign(S)
        pl = Plan()
        pl.S, pl.lane, pl.hb, pl.u = S, lane, hb, u
        bits = self.header_bits(S)
        if hb or not k:
            pl.exc, pl.keep = np.zeros(0, dtype=np.int64), None
        else:
            pl.exc, pl.keep = np.flatnonzero(un), ~un
            gb = int(eglen(np.diff(pl.exc, prepend=-1) - 1).sum())
            pl.exc_bitmap = self.n < gb
            bits += eglen_s(k - 1) + 1 + min(self.n, gb) + k * 8 * self.W
        Lt = len(S) + int(hb)
        lr = lane if pl.keep is None else lane[pl.keep]
        pl.route_vals, pl.route = lr, None
        if Lt >= 2:
            pl.route = stream_best(lr.astype(np.uint64), (0, 1))
            bits += pl.route.bits
        keys = [(S[i - 1] if i else -1, S[i]) for i in range(len(S))]
        if hb:
            keys.append(("b", np.packbits(un).tobytes()))
        pl.lanes = []
        for jx, key in enumerate(keys):
            if key not in self.exact:
                a = u[lane == jx]
                self.exact[key] = stream_best(a, (1, 2)) if a.size else None
            st = self.exact[key]
            pl.lanes.append(st)
            bits += st.bits if st is not None else 0
        pl.bits = bits
        return pl

    # ---- proxy pricing (Fast profile): order-1 block widths after gcd, route at its empirical entropy,
    #      exceptions at 8 + word bits each (72 bits for binary64 as in the paper; 40 bits for the f32 port)
    def price_proxy(self, S):
        S = tuple(S)
        L = len(S)
        lanes, deltas = self._map(S)
        cnt, k, failsig = [0] * L, self.n_nondec, []
        for d, j in enumerate(lanes):
            c = self.cntD[d]
            if j < 0:
                k += c
                continue
            f = self.fail[d][deltas[d]] if self.fail is not None else 0
            if f:
                failsig.append((d, deltas[d]))
                k += f
            cnt[j] += c - f
        hb = k >= MIN_BIN
        bits = float(self.header_bits(S))
        if not hb:
            bits += k * (8 + 8 * self.W)
        if L + int(hb) >= 2:
            cs = [c for c in cnt if c] + ([k] if hb and k else [])
            tot = sum(cs)
            bits += -sum(c * math.log2(c / tot) for c in cs)
        for j in range(L):
            if cnt[j]:
                key = (S[j - 1] if j else -1, S[j])
                if key not in self.proxy:
                    lo, hi = key
                    m = (self.s > lo) & (self.s <= hi)
                    dl = hi - self.s[m]
                    ok = self.maxok[m] >= dl
                    self.proxy[key] = _proxy_bits((self.q[m][ok] * P10I[dl[ok]]).view(np.uint64))
                bits += self.proxy[key]
        if hb and k:
            key = ("b", S[-1] if L else -1, tuple(failsig))
            if key not in self.proxy:
                m = (self.rank < 0) | (self.s > key[1])
                for d, dlt in failsig:
                    m |= (self.rank == d) & (self.maxok < dlt)
                self.proxy[key] = _proxy_bits(self.wd[m])
            bits += self.proxy[key]
        return bits


def _proxy_bits(a):
    m = a.size
    if m == 0:
        return 0.0
    if m == 1:
        return 4.0 + 7 + 64
    d = a[1:] - a[:-1]
    di = d.view(np.int64)
    g = int(np.gcd.reduce(np.where(di < 0, U0 - d, d)))
    if g == 0:
        return 4.0 + 7 + 64
    if g > 1:
        di = di // np.int64(g) if g < (1 << 63) else np.where(di != 0, np.int64(-1), np.int64(0))
    m2 = m - 1
    nb = (m2 + 7) // 8
    zp = np.zeros(nb * 8, dtype=np.uint64)
    zp[:m2] = zz(di)
    w = bitlen(zp.reshape(nb, 8).max(1))
    return float(4 + 7 + 64 + 7 + g.bit_length() + 7 + nb + 8 * int(w.sum()) - int(w[-1]) * (8 * nb - m2))


PROFILE = os.environ.get("B4V_PROFILE", "upper")


def choose_plan(s, q, wd, W, profile=None):
    """fast  : paper's Fast profile - rank plans by the proxy (binary-only, every single lane, then greedy lane
               insertion up to 4 decimal lanes), then price exactly the proxy winner against the single lane at the
               page's largest scale; keep the exact minimum.
       upper : greedy over the same plan space with every candidate priced exactly (<= 80 plans per page)."""
    profile = profile or PROFILE
    ctx = PageCtx(s, q, wd, W)
    D = ctx.Dl
    if profile == "upper":
        cache = {}

        def price(S):
            S = tuple(sorted(S))
            if S not in cache and len(cache) < MAX_CAND:
                cache[S] = ctx.price_exact(S)
            return cache.get(S)

        best = price(())
        for S in D:
            c = price((S,))
            if c is not None and c.bits < best.bits:
                best = c
        cur = best
        while len(cur.S) < MAX_DEC_LANES and len(cache) < MAX_CAND:
            step = None
            for S in D:
                if S in cur.S:
                    continue
                c = price(cur.S + (S,))
                if c is not None and c.bits < cur.bits and (step is None or c.bits < step.bits):
                    step = c
            if step is None:
                break
            cur = step
        return cur, len(cache)
    pc = {}

    def proxy(S):
        S = tuple(sorted(S))
        if S not in pc:
            pc[S] = ctx.price_proxy(S)
        return pc[S]

    singles = sorted(((proxy((S,)), (S,)) for S in D))
    cur = min([(proxy(()), ())] + singles)[1]
    while len(cur) < MAX_DEC_LANES and len(pc) < MAX_CAND:
        opts = [(proxy(cur + (S,)), tuple(sorted(cur + (S,)))) for S in D if S not in cur]
        if not opts:
            break
        b, S2 = min(opts)
        if b >= proxy(cur):
            break
        cur = S2
    finals = {cur, (D[-1],)} if D else {()}       # the proxy winner against the single lane, as in the paper
    best = None
    for S in sorted(finals):
        c = ctx.price_exact(S)
        if best is None or c.bits < best.bits:
            best = c
    return best, len(pc) + len(finals)


def plan_replays(pl, wd, W):
    for jx, S in enumerate(pl.S):
        sel = pl.lane == jx
        if sel.any() and not np.array_equal(replay(pl.u[sel].view(np.int64), S, W), wd[sel]):
            return False
    return True


def write_page(bw: BitWriter, pl, wd, W):
    n = wd.size
    L = len(pl.S)
    bw.put(1, 8)
    bw.put(L, 3)
    bw.put(int(pl.hb), 1)
    k = int(pl.exc.size)
    bw.put(1 if k else 0, 1)
    if L:
        bw.put(pl.S[0], 5)
        for i in range(1, L):
            bw.eg(pl.S[i] - pl.S[i - 1] - 1)
    if k:
        bw.eg(k - 1)
        bw.put(int(pl.exc_bitmap), 1)
        if pl.exc_bitmap:
            bm = np.zeros(n, dtype=np.uint64)
            bm[pl.exc] = 1
            bw.arr(bm, np.ones(n, dtype=np.int64))
        else:
            bw.eg_arr(np.diff(pl.exc, prepend=-1) - 1)
        bw.arr(wd[pl.exc], np.full(k, 8 * W, dtype=np.int64))
    if pl.route is not None:
        put_stream(bw, pl.route)
    for st in pl.lanes:
        if st is not None:
            put_stream(bw, st)


def write_raw_page(bw: BitWriter, wd, W):
    bw.put(0, 8)
    bw.arr(wd, np.full(wd.size, 8 * W, dtype=np.int64))


def read_page(br: BitReader, n, W):
    tag = br.get(8)
    if tag == 0:
        return br.arr(np.full(n, 8 * W, dtype=np.int64))
    if tag != 1:
        raise ValueError(f"bad page tag {tag}")
    L = br.get(3)
    hb = br.get(1)
    he = br.get(1)
    S = []
    if L:
        S.append(br.get(5))
        for _ in range(1, L):
            S.append(S[-1] + 1 + br.eg())
    out = np.zeros(n, dtype=np.uint64)
    excm = np.zeros(n, dtype=bool)
    if he:
        k = br.eg() + 1
        if br.get(1):
            pos = np.flatnonzero(br.arr(np.ones(n, dtype=np.int64)))
        else:
            pos = np.cumsum(np.array([br.eg() for _ in range(k)], dtype=np.int64) + 1) - 1
        out[pos] = br.arr(np.full(k, 8 * W, dtype=np.int64))
        excm[pos] = True
    rest = np.flatnonzero(~excm)
    Lt = L + hb
    if Lt >= 2:
        route = get_stream(br, rest.size)
    else:
        route = np.zeros(rest.size, dtype=np.uint64)
    for jx in range(Lt):
        sel = route == jx
        m = int(sel.sum())
        if not m:
            continue
        a = get_stream(br, m)
        out[rest[sel]] = replay(a.view(np.int64), S[jx], W) if jx < L else a
    return out


# ---------------------------------------------------------------- backend 2: VIREL streams + generic coder
def _narrow(a):
    a = np.asarray(a, dtype=np.uint64)
    mx = int(a.max()) if a.size else 0
    for t in (np.uint8, np.uint16, np.uint32, np.uint64):
        if mx <= np.iinfo(t).max:
            return a.astype(t)


def _shuf(a):
    return a.view(np.uint8).reshape(-1, a.itemsize).T.copy().tobytes() if a.itemsize > 1 else a.tobytes()


def _unshuf(b, dt, n):
    it = np.dtype(dt).itemsize
    return np.frombuffer(b, dtype=np.uint8).reshape(it, n).T.copy().view(dt).ravel()


ITC = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}


def code_arr(a) -> bytes:
    """tag(1) [itemsize(1) count payload_len payload]: 0 zstd-9, 1 shuffled zstd-9, 2 pco Auto, 255 empty."""
    a = np.asarray(a)
    if a.size == 0:
        return bytes([255])
    from pcodec import ChunkConfig
    from pcodec import standalone as pco
    a = _narrow(a)
    cands = [(0, Z9.compress(a.tobytes()))]
    if a.itemsize > 1:
        cands.append((1, Z9.compress(_shuf(a))))
    pa = a.astype(np.uint16) if a.itemsize == 1 else a
    cands.append((2, pco.simple_compress(np.ascontiguousarray(pa), ChunkConfig())))
    tag, pay = min(cands, key=lambda c: len(c[1]))
    return bytes([tag, a.itemsize]) + uvarint(a.size) + uvarint(len(pay)) + pay


def decode_arr(buf, p):
    tag = buf[p]
    p += 1
    if tag == 255:
        return np.zeros(0, dtype=np.uint64), p
    it = buf[p]
    p += 1
    n, p = read_uvarint(buf, p)
    L, p = read_uvarint(buf, p)
    pay = bytes(buf[p:p + L])
    p += L
    dt = ITC[it]
    if tag == 0:
        a = np.frombuffer(zstd.ZstdDecompressor().decompress(pay), dtype=dt)
    elif tag == 1:
        a = _unshuf(zstd.ZstdDecompressor().decompress(pay), dt, n)
    elif tag == 2:
        from pcodec import standalone as pco
        a = pco.simple_decompress(pay).astype(dt)
    else:
        raise ValueError(f"bad array tag {tag}")
    assert a.size == n
    return a.astype(np.uint64), p


class StreamSink:
    """Collects the VIREL integer streams of every page for backend 2."""

    def __init__(self):
        self.meta, self.route, self.excpos, self.words, self.steps = [], [], [], [], []

    def raw_page(self, wd):
        self.meta.append(0)
        self.words.append(wd.astype(np.uint64))

    def page(self, pl, wd):
        L = len(pl.S)
        self.meta += [1, L, int(pl.hb), int(pl.exc.size)] + list(pl.S)
        if pl.exc.size:
            self.excpos.append(pl.exc.astype(np.uint64))
            self.words.append(wd[pl.exc].astype(np.uint64))
        if pl.route is not None:
            self.route.append(pl.route_vals.astype(np.uint64))
        for st in pl.lanes:
            if st is None:
                continue
            self.meta += [st.order] + [zz_s(signed(x)) for x in st.anchors] + [st.g]
            if st.g:
                self.steps.append(zz(st.dp))

    def payload(self) -> bytes:
        cat = (lambda xs: np.concatenate(xs) if xs else np.zeros(0, dtype=np.uint64))
        meta = Z9.compress(b"".join(uvarint(v) for v in self.meta))
        out = uvarint(len(meta)) + meta
        for xs in (self.route, self.excpos, self.words, self.steps):
            out += code_arr(cat(xs))
        return out


def decode_streams(buf, n, W):
    L0, p = read_uvarint(buf, 0)
    mraw = zstd.ZstdDecompressor().decompress(bytes(buf[p:p + L0]))
    p += L0
    meta, mp = [], 0
    while mp < len(mraw):
        v, mp = read_uvarint(mraw, mp)
        meta.append(v)
    arrs = []
    for _ in range(4):
        a, p = decode_arr(buf, p)
        arrs.append(a)
    route, excpos, words, steps = arrs
    it = iter(meta)
    ri = ei = wi = si = 0
    out = np.zeros(n, dtype=np.uint64)
    for p0 in range(0, n, PAGE):
        m = min(PAGE, n - p0)
        page = out[p0:p0 + m]
        if next(it) == 0:
            page[:] = words[wi:wi + m]
            wi += m
            continue
        L, hb, k = next(it), next(it), next(it)
        S = [next(it) for _ in range(L)]
        excm = np.zeros(m, dtype=bool)
        if k:
            pos = excpos[ei:ei + k].astype(np.int64)
            ei += k
            page[pos] = words[wi:wi + k]
            wi += k
            excm[pos] = True
        rest = np.flatnonzero(~excm)
        Lt = L + hb
        if Lt >= 2:
            rv = route[ri:ri + rest.size]
            ri += rest.size
        else:
            rv = np.zeros(rest.size, dtype=np.uint64)
        for jx in range(Lt):
            sel = rv == jx
            mj = int(sel.sum())
            if not mj:
                continue
            order = next(it)
            anchors = [unzz_s(next(it)) for _ in range(order)]
            g = next(it)
            m2 = mj - order
            if g:
                d = unzz(steps[si:si + m2]) * np.uint64(g)
                si += m2
            else:
                d = np.zeros(m2, dtype=np.uint64)
            a = _integrate(d, anchors)
            page[rest[sel]] = replay(a.view(np.int64), S[jx], W) if jx < L else a
    if next(it, None) is not None or ri != route.size or ei != excpos.size or wi != words.size or si != steps.size:
        raise ValueError("streams container not fully consumed")
    return out


# ---------------------------------------------------------------- field container
def encode_field(col):
    """-> (container bytes, detail dict). Keeps the smallest of the three back-ends."""
    W = col.dtype.itemsize
    assert col.dtype.kind == "f" and W in (4, 8), col.dtype
    col = np.ascontiguousarray(col)
    wd_all = col.view(UINT[W])
    n = col.size
    s_all, q_all = least_scale(col)
    bw = BitWriter()
    sink = StreamSink()
    det = dict(dtype=str(col.dtype), n=int(n), pages=0, raw_pages=0, replay_fail_pages=0,
               admitted=int((s_all >= 0).sum()), exceptions=0, binary_lane_values=0,
               lanes_hist={}, candidates=0, profile=PROFILE)
    for p0 in range(0, n, PAGE):
        sl = slice(p0, min(n, p0 + PAGE))
        s, q, wd = s_all[sl].astype(np.int64), q_all[sl], wd_all[sl].astype(np.uint64)
        m = wd.size
        pl, nc = choose_plan(s, q, wd, W)
        det["pages"] += 1
        det["candidates"] += nc
        ok = plan_replays(pl, wd, W)
        if not ok:
            det["replay_fail_pages"] += 1
        if not ok or (pl.bits + 7) // 8 >= 1 + W * m:
            write_raw_page(bw, wd, W)
            sink.raw_page(wd)
            det["raw_pages"] += 1
        else:
            b0 = bw.nbits
            write_page(bw, pl, wd, W)
            if bw.nbits - b0 != pl.bits:          # pricing must equal the written bits (raw decision, reader bound)
                raise AssertionError(f"page {p0 // PAGE}: priced {pl.bits} bits, wrote {bw.nbits - b0}")
            sink.page(pl, wd)
            det["exceptions"] += int(pl.exc.size)
            if pl.hb:
                det["binary_lane_values"] += int((pl.lane == len(pl.S)).sum())
            key = f"{len(pl.S)}{'+b' if pl.hb else ''}"
            det["lanes_hist"][key] = det["lanes_hist"].get(key, 0) + 1
        bw.align()
    page_pay = bw.getvalue()
    pays = {0: page_pay, 1: Z9.compress(page_pay), 2: sink.payload()}
    head = {b: bytes([(b << 4) | W]) + uvarint(n) for b in pays}
    sizes = {b: len(head[b]) + len(pays[b]) for b in pays}
    det.update(page=sizes[0], pagezstd=sizes[1], streams=sizes[2])
    best = min(sizes, key=lambda b: (sizes[b], b))
    det["backend"] = ("page", "pagezstd", "streams")[best]
    det["bytes"] = sizes[best]
    return head[best] + pays[best], det, {b: head[b] + pays[b] for b in pays}


def decode_field(buf: bytes):
    """-> words (uint32/uint64 array) and the float dtype."""
    tagb = buf[0]
    backend, W = tagb >> 4, tagb & 0x0F
    n, p = read_uvarint(buf, 1)
    pay = buf[p:]
    if backend == 1:
        pay = zstd.ZstdDecompressor().decompress(pay)
        backend = 0
    if backend == 0:
        br = BitReader(pay)
        out = np.zeros(n, dtype=UINT[W])
        for p0 in range(0, n, PAGE):
            m = min(PAGE, n - p0)
            br.ensure(8 + 8 * W * m + 64)
            out[p0:p0 + m] = read_page(br, m, W)
            br.align()
        if br.p != br.nbits_total:
            raise ValueError("page container not fully consumed")
    elif backend == 2:
        out = decode_streams(pay, n, W)
    else:
        raise ValueError(f"bad backend {backend}")
    return out.astype(UINT[W]), FLT[W]


# ---------------------------------------------------------------- dataset wrappers (fresh_verify.two_pool)
def _load(dataset, split, fid):
    import registry
    t = registry.load(dataset, split, fid)
    rows = int(os.environ.get("B4V_ROWS", "0") or 0)   # smoke-test row slice only
    if rows:
        t.cols = [c[:rows] for c in t.cols]
        t.frames = None
    return t


def _float_idx(t):
    return [i for i, c in enumerate(t.cols) if c.dtype.kind == "f"]


def encode_fn(dataset, split, fid, blobdir: Path):
    t0 = time.time()
    t = _load(dataset, split, fid)
    fb, det, tot = {}, {}, {"page": 0, "pagezstd": 0, "streams": 0}
    for i in _float_idx(t):
        name = t.names[i]
        blob, d, _ = encode_field(t.cols[i])
        (Path(blobdir) / f"{i:04d}.b4v").write_bytes(blob)
        fb[name] = len(blob)
        det[name] = d
        for k in tot:
            tot[k] += d[k]
    names = [t.names[i] for i in _float_idx(t)]
    extra = dict(n=t.n, _float_fields=names, _field_bytes=fb, _field_detail=det,
                 _raw_float_bytes=int(sum(t.cols[i].nbytes for i in _float_idx(t))),
                 _b4_virel_page_floats=tot["page"], _b4_virel_pagezstd_floats=tot["pagezstd"],
                 _b4_virel_streams_floats=tot["streams"], _encode_s=round(time.time() - t0, 3),
                 _impl=f"VIREL-class re-implementation (no public code), profile {PROFILE}; f32 port; root layer only")
    return dict(sizes={"b4_virel_floats": int(sum(fb.values()))}, extra=extra)


def decode_fn(dataset, split, fid, blobdir: Path):
    t = _load(dataset, split, fid)
    idx = _float_idx(t)
    blobs = sorted(Path(blobdir).glob("*.b4v"))
    if [int(b.stem) for b in blobs] != idx:
        return {"b4_virel_floats": False}
    ok = True
    for i, b in zip(idx, blobs):
        words, _ = decode_field(b.read_bytes())
        src = np.ascontiguousarray(t.cols[i])
        ok &= words.size == src.size and np.array_equal(words, src.view(UINT[src.dtype.itemsize]))
    return {"b4_virel_floats": bool(ok)}


# ---------------------------------------------------------------- Tier B timing (Python reference, NOT Tier A)
def timing_out_path(dataset, split):
    """Tier B output: a sibling of the Tier A directory 'timing/', never inside it (PROTOCOL 4.3)."""
    return ROOT / "results" / dataset / split / "timing_tierb" / "b4_virel_python.jsonl"


def timing(dataset, split, fid, reps, warmup):
    t = _load(dataset, split, fid)
    idx = _float_idx(t)
    cols = [np.ascontiguousarray(t.cols[i]) for i in idx]
    raw = int(sum(c.nbytes for c in cols))         # float fields only: exactly what is encoded and timed
    ct, dt = [], []
    for r in range(warmup + reps):
        a = time.perf_counter()
        blobs = [encode_field(c)[0] for c in cols]
        b = time.perf_counter()
        back = [decode_field(x)[0] for x in blobs]
        c_ = time.perf_counter()
        assert all(np.array_equal(w, c.view(UINT[c.dtype.itemsize])) for w, c in zip(back, cols))
        if r >= warmup:
            ct.append(b - a)
            dt.append(c_ - b)

    def iqr(x):
        if len(x) < 2:
            return 0.0
        qs = statistics.quantiles(x, n=4, method="inclusive")
        return qs[2] - qs[0]
    # no 'raw_bytes' key on purpose: Tier A rows use whole-record raw_bytes, B4 times the float fields only
    return dict(file=fid, codec="b4_virel_python", tier="B-python (not comparable with Tier A native codecs)",
                n=t.n, _raw_float_bytes=raw, _raw_record_bytes=int(t.bytes_raw()),
                _float_fields=[t.names[i] for i in idx], reps=reps, warmup=warmup, pin_cpu=None,
                compress_s_median=statistics.median(ct), compress_s_iqr=iqr(ct),
                decompress_s_median=statistics.median(dt), decompress_s_iqr=iqr(dt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("split")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--files", default="")
    ap.add_argument("--rows", type=int, default=0, help="smoke only: first N rows of each file")
    ap.add_argument("--out", default="")
    ap.add_argument("--blob-root", default="")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--profile", choices=("fast", "upper"), default="upper",
                    help="plan search: upper = exact greedy (default, the paper's headline profile); "
                         "fast = proxy ranking + exact pricing of the winner against the single lane")
    a = ap.parse_args()
    global PROFILE
    PROFILE = os.environ["B4V_PROFILE"] = a.profile      # inherited by the spawned pool workers
    if a.rows:
        os.environ["B4V_ROWS"] = str(a.rows)
    import registry
    files = registry.list_files(a.dataset, a.split)
    if a.files:
        want = a.files.split(",")
        missing = [f for f in want if f not in files]
        if missing:
            raise SystemExit(f"unknown files: {missing}")
        files = want
    if a.timing:
        out = Path(a.out) if a.out else timing_out_path(a.dataset, a.split)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for fid in files:
                r = timing(a.dataset, a.split, fid, a.reps, a.warmup)
                f.write(json.dumps(r) + "\n")
                print(json.dumps(r))
        return
    from fresh_verify import two_pool
    blob_root = Path(a.blob_root) if a.blob_root else ROOT / "work" / "blobs" / "b4_virel"
    jobs = [(a.dataset, a.split, f) for f in files]
    rows = two_pool(jobs, encode_fn, decode_fn, workers=a.workers, blob_root=str(blob_root), keep=a.keep)
    out = Path(a.out) if a.out else ROOT / "results" / a.dataset / a.split / "baselines" / "b4_virel.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for fid in files:
            f.write(json.dumps(rows.get(fid, dict(file=fid, error="missing row"))) + "\n")
    good = [rows[f] for f in files if "b4_virel_floats" in rows.get(f, {})]
    N = sum(r["n"] for r in good)
    ex = sum(bool(r.get("b4_virel_floats_exact")) for r in good)
    tot = sum(r["b4_virel_floats"] for r in good)
    raw = sum(r["_raw_float_bytes"] for r in good)
    print(f"FILES {len(good)}/{len(files)} EXACT {ex}/{len(files)}  b4_virel_floats {tot} B "
          f"({tot / max(N, 1):.4f} B/rec, {tot / max(raw, 1):.4f} of raw float bytes) -> {out}")


if __name__ == "__main__":
    main()
