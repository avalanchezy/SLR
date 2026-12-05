# SLR: Replay-Exact Segment-Latent Relations for Lossless Compression of Floating-Point Sensor Records

**Authors:** Yi Zhu, Xinjie Cui, Zheyu Wang, Wanzi Xiao

Official implementation of **SLR (*Segment-Latent Replay*)**, a lossless, name-free, cross-platform columnar codec for typed floating-point sensor record streams.

---

## Overview

Modern autonomous-driving, robotics, and cyber-physical data lakes archive billions of typed sensor records mixing IEEE 754 binary32/binary64 floating-point columns with discrete metadata. Single-column floating-point codecs (ALP, Pcodec, Chimp128, Elf) treat columns independently and leave 32–52% of archive bytes untouched when columns obey physical kinematics, coordinate transforms, or sensor-mounting equations.

**SLR** closes this gap with strict unconditional bitwise exactness across hardware and compilers:

- **Two-Layer Representation (`L1` + `L2`):** Pairs a root layer (integer coding, delta/ramp routes, and division-replay decimal lattices avoiding binary64→binary32 double rounding) with a compact cross-column template library (`T0` parameter-free algebraic/rational ops, `T1` segment-affine, `T2` segment-latent projection, `T3` polar/harmonic trigonometry, and `TL` categorical lookup) evaluated over automatically discovered packet, run, or categorical segmentations.
- **Deterministic Portable Replay:** Both encoder and decoder replay predictions through an identical FMA-free (`-ffp-contract=off -fno-fast-math`), `libm`-free IEEE 754 binary64 kernel with in-house Cody–Waite/Horner trigonometry, and encode exact residuals via bijective ULP-ordered integer word maps (`ZULP` / `SULP` / `XOR`).
- **Exact Acyclic Planning & Safety Certificate:** Canonicalizes column order by content hash for strict name and permutation invariance, solves minimum-byte acyclic dependency planning via exact subset dynamic programming, and enforces a 1-byte never-worse fallback certificate.
- **Cross-Language Byte Identity:** Includes the frozen Python reference implementation (`src/slr/`), a portable C11 reference decoder (`c/slr_decode.c`) with FMA/`libm` negative controls, and a multithreaded C++20 encoder + Pcodec FFI (`cpp/`) verified **4,479/4,479 SHA-256 byte-identical** to Python.

---

## Summary of Main Results

### Complete-Archive Compression (Bytes/Record, Lower is Better)

All headers, column names, discrete metadata, and frame counts are charged in full.

| Corpus / Split | Role | Raw | **SLR-pco** | SLR-zstd | SLR-L1 | Pco+disc | Best Generic | ALP+disc | Exact Virtual |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RadarScenes (143 seq, 106.0M rows) | Held-out | 45.000 | **13.604** | 13.884 | 26.388 | 26.587 | 26.865 | 29.915 | 28.448 |
| RadarScenes full-row (+side-car, 143) | Held-out | 110.000 | **31.082** | 31.362 | 43.866 | 44.064 | 44.343 | 47.393 | 45.926 |
| MAN TruckScenes (60 files, 11.1M rows) | Held-out | 28.000 | **13.585** | 13.846 | 19.842 | 19.864 | 20.259 | 21.475 | — |
| nuScenes radar final (100 scenes, 11.3M) | Exposed | 43.000 | **5.936** | 6.071 | 11.983 | 12.345 | 12.760 | 15.153 | 14.934 |
| NYC TLC HVFHV (19 chunks) | Held-out | 120.000 | **16.749** | 21.004 | 16.750 | 17.350 | 19.711 | 23.008 | 22.435 |
| FCBench multi-col (27 chunks) | Held-out | 40.013 | **9.061** | 9.740 | 9.239 | 11.272 | 9.973 | 24.979 | — |
| DeXOR (22 series, bits/val) | Control | 64.000 | **13.461** | 14.831 | 13.461 | 15.416 | 19.855 | 25.252 | — |
| ALP binary (238 files, 3.42B vals, b/val) | Control | 50.000 | **13.548** | 14.371 | 13.548 | 14.100 | 20.098 | 17.758 | — |

### Native Single-Core C Decode & Byte-Identical C++20 Encode Throughput

| Corpus / Split | SLR-zstd C Dec (MB/s) | SLR-pco C Dec (MB/s) | Python Enc (MB/s) | C++ 1T Enc (MB/s) | C++ 8T Enc (MB/s) |
|---|---:|---:|---:|---:|---:|
| DeXOR (22) | 727.2 | **754.8** | 2.47 | 6.61 (2.7x) | 9.82 (4.0x) |
| nuScenes final `SLR-L1` (100) | — | **337.9** | 3.28 | 7.50 (2.3x) | **24.85** (7.6x) |
| nuScenes final `M-schema` (100) | — | 77.7 | 2.57 | 5.72 (2.2x) | **17.91** (7.0x) |
| nuScenes final `M-file` (100) | 91.9 | 87.6 | 0.16 | 0.42 (2.5x) | 1.77 (10.8x) |
| RadarScenes FIT `M-file` (15) | 229.3 | 219.1 | 0.61 | 1.69 (2.8x) | 6.16 (10.2x) |
| MAN TruckScenes `M-file` (60) | 320.4 | **392.2** | 0.21 | 1.12 (5.4x) | 4.03 (19.5x) |

---

## Repository Structure

```text
.
├── src/slr/                 # Frozen Python reference implementation
│   ├── wordmaps.py          # Bijective ZULP / SULP / XOR / ZINT word maps
│   ├── kernel.py            # Portable FMA-free, libm-free IEEE 754 binary64 kernel
│   ├── segment.py           # Frame, run, categorical, and block segmentations
│   ├── routes.py            # Layer L1 root routes (division-replay decimal lattices, delta, ramp)
│   ├── relations.py         # Layer L2 templates (T0, T1, T2, T3, TL) and residual coding
│   ├── discover.py          # Content-hash-canonicalized anonymous relation discovery
│   ├── planner.py           # Exact subset-DP / branch-and-bound acyclic planner
│   ├── backends.py          # Zstd / Pcodec section codecs
│   ├── codec.py             # SLR1 binary container reader/writer
│   └── encoder.py           # End-to-end encoder with 1-byte never-worse certificate
├── c/                       # Portable C11 reference decoder & portability negative controls
│   ├── slr_decode.c         # Standalone C11 decoder (0 FMA instructions, in-house trig)
│   ├── build.sh             # Reference build (-O2 -ffp-contract=off -fno-fast-math)
│   └── build_negctl.sh      # Negative controls (FMA contraction & glibc libm sin/cos)
├── cpp/                     # Multithreaded C++20 encoder + Rust Pcodec FFI + C pco decoder
│   ├── src/common.hpp       # Shared kernel, word maps, and SLR1 framing
│   ├── src/slr_encode.cpp   # Byte-identical multithreaded C++ encoder
│   ├── pco_ffi/             # Rust C-ABI bridge pinned to pco 1.0.4
│   ├── build.sh             # Builds cpp/build/slr_encode and cpp/build_dec/slr_decode_pco
│   └── build_dec.sh         # Builds C reference decoder with Pcodec back-end
├── config/                  # Frozen code digest & schema-frozen M-schema programs
│   ├── FREEZE.json
│   ├── FREEZE.sha256
│   └── programs/            # nuscenes.json, radarscenes.json, imu.json, radial controls
├── tests/                   # Unit, edge-case, permutation-invariance, and synthetic tests
├── adapters/                # Dataset adapters (D1–D11, unified via adapters/registry.py)
└── bench/                   # Encoding, fresh-process verification, C/C++ identity & timing harnesses
```

---

## Quickstart

### 1. Python Environment

```bash
python -m pip install -r requirements.txt
```

Verify the frozen code digest:

```bash
python -B bench/freeze.py check
```

Run the verification tests (edge cases including `-0.0`/NaN payloads, synthetic D11 suite, exhaustive 2^32 binary32 word-map bijection, and column-permutation/renaming invariance):

```bash
python -B tests/test_edge.py
python -B tests/test_synthetic.py
python -B tests/test_wordmaps.py
python -B tests/test_permutation.py synthetic planted d6_T0-none_s0_o0
```

### 2. Minimal Python API Example

```python
import sys
sys.path.insert(0, "src")

import numpy as np
from slr.backends import Policy
from slr.codec import Table, decode, equal
from slr.encoder import encode_table

# Construct a typed record table with a nonlinear radial relation
rng = np.random.default_rng(0)
n = 10_000
x = rng.uniform(5.0, 80.0, size=n).astype("<f4")
y = rng.uniform(-30.0, 30.0, size=n).astype("<f4")
vx = rng.normal(0.0, 10.0, size=n).astype("<f4")
vy = ((vx.astype("<f8") * y.astype("<f8")) / x.astype("<f8")).astype("<f4")

tbl = Table(cols=[x, y, vx, vy], names=["x", "y", "vx", "vy"], frames=None)
archive, report = encode_table(tbl, Policy("pco"))
restored = decode(archive)

# Verify bit-for-bit equality (including sign of zero and NaN payloads)
assert equal(tbl, restored)
raw_bytes = sum(c.nbytes for c in tbl.cols)
print(f"Raw: {raw_bytes} B -> SLR-pco: {len(archive)} B")
```

### 3. Build C Reference Decoder & Portability Negative Controls (Linux / WSL)

Requires `gcc`, `curl`, and `tar` (automatically fetches `zstd 1.5.7` source if not vendored under `third_party/`):

```bash
bash c/build.sh          # Builds c/build/slr_decode (0 FMA instructions)
bash c/build_negctl.sh   # Builds c/build_negctl/slr_decode_fma and slr_decode_libm
```

### 4. Build Multithreaded C++20 Encoder & `SLR-pco` C Decoder (Linux / WSL)

Requires `g++` (OpenMP), `rustc` / `cargo`, `python3`, and `curl`:

```bash
bash cpp/build.sh
```

This builds:
- `cpp/build/slr_encode` — multithreaded C++ encoder (`--threads N`, output independent of `N`, SHA-256 identical to `src/slr/`).
- `cpp/build_dec/slr_decode_pco` — C11 reference decoder extended with the pinned `pco 1.0.4` back-end.

### 5. Reproducing Benchmarks & Verification

Synthetic benchmark (requires no external dataset download):

```bash
python -B bench/run_slr.py synthetic planted slr-pco
python -B bench/verify.py synthetic planted slr-pco
python -B bench/synthetic_eval.py
```

Cross-language byte-identity check between frozen Python and C++20:

```bash
python -B bench/cpp_identity.py synthetic planted slr-pco --threads 8
```

Cross-platform C reference decoder check & FMA/`libm` negative controls:

```bash
python -B bench/check_c_kernel.py synthetic planted slr-zstd --variant ref
python -B bench/check_c_kernel.py synthetic planted slr-pco --variant pco
```

---

## Citation

If you use this codebase in your research, please cite:

```bibtex
@article{zhu2026slr,
  title   = {Replay-Exact Segment-Latent Relations for Lossless Compression of Floating-Point Sensor Records},
  author  = {Yi Zhu and Xinjie Cui and Zheyu Wang and Wanzi Xiao},
  journal = {IEEE Transactions on Knowledge and Data Engineering},
  year    = {2026},
  note    = {Submitted}
}
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
