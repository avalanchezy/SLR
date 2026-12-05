#!/usr/bin/env bash
# Build the C++ SLR encoder in WSL. Inputs (all pinned):
#   zstd 1.5.7 (third_party/zstd, the libzstd version inside python-zstandard 0.25.0)
#   pco 1.0.4 (third_party/pcodec_sdist, the sources of the PyPI wheel pcodec 1.0.4) through cpp/pco_ffi
#   OpenBLAS 0.3.29 = libscipy_openblas64_ from the numpy 2.2.6 manylinux wheel (numpy.linalg's LAPACK)
# FP flags keep IEEE semantics: no FMA contraction, no fast-math.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=$(pwd)
W=$HOME/slr_build
mkdir -p "$W" build/lib
# zstd 1.5.7
if [ ! -f "$W/zstd/lib/libzstd.a" ]; then
  mkdir -p "$W/zstd"
  if [ -d "../third_party/zstd/zstd-1.5.7/lib" ]; then
    cp -r ../third_party/zstd/zstd-1.5.7/lib "$W/zstd/"
  else
    curl -sSL https://github.com/facebook/zstd/releases/download/v1.5.7/zstd-1.5.7.tar.gz \
      | tar -xz -C "$W"
    cp -r "$W/zstd-1.5.7/lib" "$W/zstd/"
  fi
  make -C "$W/zstd/lib" -j8 libzstd.a ZSTD_LEGACY_SUPPORT=0 >/dev/null
fi
# pco
source "$HOME/.cargo/env"
( cd pco_ffi && PCO_DISMISS_BUILD_WARNINGS=1 RUSTFLAGS="-C target-cpu=x86-64-v3" CARGO_TARGET_DIR="$W/pco_target_v3" cargo build --release -q )
# OpenBLAS from the numpy 2.2.6 wheel
if [ ! -f "$W/obl/npx/numpy.libs/libscipy_openblas64_-56d6093b.so" ]; then
  mkdir -p "$W/obl" && cd "$W/obl"
  curl -sSL -o np.whl https://files.pythonhosted.org/packages/b4/63/3de6a34ad7ad6646ac7d2f55ebc6ad439dbbf9c4370017c50cf403fb19b5/numpy-2.2.6-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
  python3 -m zipfile -e np.whl npx >/dev/null
  cd "$ROOT"
fi
cp "$W"/obl/npx/numpy.libs/*.so* build/lib/
FP="-O2 -march=x86-64-v3 -ffp-contract=off -fno-fast-math"
g++ -std=c++17 -fopenmp $FP -Wall -Wextra -Wno-unused-parameter -I"$W/zstd/lib" src/slr_encode.cpp \
    "$W/pco_target_v3/release/libslr_pco_ffi.a" "$W/zstd/lib/libzstd.a" \
    -Lbuild/lib -l:libscipy_openblas64_-56d6093b.so -Wl,-rpath,'$ORIGIN/lib' -fopenmp -lpthread -ldl -lm -o build/slr_encode
NFMA=$(objdump -d build/slr_encode | grep -cE 'vf(n)?m(add|sub)[0-9]+[sp]d' || true)
cat > build/BUILD_INFO.json <<EOF
{"binary": "cpp/build/slr_encode", "binary_sha256": "$(sha256sum build/slr_encode | cut -d' ' -f1)",
 "source_sha256": {"slr_encode.cpp": "$(sha256sum src/slr_encode.cpp | cut -d' ' -f1)", "common.hpp": "$(sha256sum src/common.hpp | cut -d' ' -f1)", "pco_ffi/lib.rs": "$(sha256sum pco_ffi/src/lib.rs | cut -d' ' -f1)"},
 "cflags": "$FP", "fma_instructions_in_binary": $NFMA, "gcc": "$(g++ --version | head -1)", "rustc": "$(rustc --version)",
 "openblas": "$(sha256sum build/lib/libscipy_openblas64_-56d6093b.so | cut -d' ' -f1)", "uname": "$(uname -srm)", "built": "$(date -Iseconds)"}
EOF
cat build/BUILD_INFO.json

bash build_dec.sh
