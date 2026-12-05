#!/usr/bin/env bash
# Build the SLR C reference decoder: zstd 1.5.7 decompression sources + slr_decode.c.
# Reference flags: -O2 -ffp-contract=off -fno-fast-math -fno-builtin-sincos (in-house trig).
# Usage: bash c/build.sh
set -euo pipefail
cd "$(dirname "$0")"
if [ -d "../third_party/zstd/zstd-1.5.7/lib" ]; then
  Z=../third_party/zstd/zstd-1.5.7/lib
else
  ZROOT="${SLR_BUILD_DIR:-$HOME/slr_build}/zstd-1.5.7"
  if [ ! -d "$ZROOT/lib" ]; then
    mkdir -p "${SLR_BUILD_DIR:-$HOME/slr_build}"
    curl -sSL https://github.com/facebook/zstd/releases/download/v1.5.7/zstd-1.5.7.tar.gz \
      | tar -xz -C "${SLR_BUILD_DIR:-$HOME/slr_build}"
  fi
  Z="$ZROOT/lib"
fi
OUT=build
mkdir -p "$OUT"
FP="-O2 -ffp-contract=off -fno-fast-math -fno-builtin-sincos"
CFLAGS="$FP -DZSTD_DISABLE_ASM -DZSTD_LEGACY_SUPPORT=0 -I$Z"
for s in common/entropy_common common/error_private common/fse_decompress common/xxhash common/zstd_common common/debug \
         decompress/huf_decompress decompress/zstd_ddict decompress/zstd_decompress decompress/zstd_decompress_block; do
  gcc $CFLAGS -c "$Z/$s.c" -o "$OUT/$(basename "$s").o"
done
gcc $CFLAGS -std=c11 -D_POSIX_C_SOURCE=199309L -Wall -Wextra -Wno-unused-parameter \
    -DSLR_VARIANT='"ref"' -DSLR_CFLAGS="\"$FP\"" slr_decode.c "$OUT"/*.o -lm -o "$OUT/slr_decode"
GCC=$(gcc --version | head -1)
NFMA=$(objdump -d "$OUT/slr_decode" | grep -cE 'vf(n)?m(add|sub)[0-9]+[sp]d' || true)
cat > "$OUT/BUILD_INFO.json" <<EOF
{"variant": "ref", "binary": "c/$OUT/slr_decode", "binary_sha256": "$(sha256sum "$OUT/slr_decode" | cut -d' ' -f1)",
 "source_sha256": "$(sha256sum slr_decode.c | cut -d' ' -f1)", "cflags": "$FP", "fma_instructions": $NFMA,
 "gcc": "$GCC", "uname": "$(uname -srm)", "built": "$(date -Iseconds)"}
EOF
cat "$OUT/BUILD_INFO.json"
echo built "$OUT/slr_decode"
