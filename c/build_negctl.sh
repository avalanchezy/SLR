#!/usr/bin/env bash
# A11 negative controls (PROTOCOL 7): the same slr_decode.c built in two deliberately non-portable ways.
#   build_negctl/slr_decode_fma   -O3 -ffp-contract=fast -mfma  (multiply-adds fused; in-house trig kept)
#   build_negctl/slr_decode_libm  reference flags (-O2 -ffp-contract=off -fno-fast-math) + SLR_LIBM_TRIG (glibc sin/cos)
# Each isolates one portability rule of Lemma 1; bench/check_c_kernel.py --variant negctl-fma|negctl-libm reports
# their bitwise mismatch counts. The reference build (c/build.sh) is not touched.
# Run inside WSL:  bash c/build_negctl.sh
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
OUT=build_negctl
mkdir -p "$OUT/zstd"
ZFLAGS="-O2 -DZSTD_DISABLE_ASM -DZSTD_LEGACY_SUPPORT=0 -I$Z"
for s in common/entropy_common common/error_private common/fse_decompress common/xxhash common/zstd_common common/debug \
         decompress/huf_decompress decompress/zstd_ddict decompress/zstd_decompress decompress/zstd_decompress_block; do
  gcc $ZFLAGS -c "$Z/$s.c" -o "$OUT/zstd/$(basename "$s").o"   # integer-only code; shared by both variants
done
COMMON="-std=c11 -D_POSIX_C_SOURCE=199309L -Wall -Wextra -Wno-unused-parameter -DZSTD_DISABLE_ASM -I$Z"
FP_FMA="-O3 -ffp-contract=fast -mfma"
FP_LIBM="-O2 -ffp-contract=off -fno-fast-math -DSLR_LIBM_TRIG"
gcc $FP_FMA $COMMON -DSLR_VARIANT='"negctl-fma"' -DSLR_CFLAGS="\"$FP_FMA\"" slr_decode.c "$OUT"/zstd/*.o -lm \
    -o "$OUT/slr_decode_fma"
gcc $FP_LIBM $COMMON -DSLR_VARIANT='"negctl-libm"' -DSLR_CFLAGS="\"$FP_LIBM\"" slr_decode.c "$OUT"/zstd/*.o -lm \
    -o "$OUT/slr_decode_libm"
# evidence that the FMA build really contains fused multiply-adds (count of vfmadd/vfnmadd/vfmsub instructions)
NFMA=$(objdump -d "$OUT/slr_decode_fma" | grep -cE 'vf(n)?m(add|sub)[0-9]+[sp]d' || true)
NFMA_REF=null
if [ -f build/slr_decode ]; then
  NFMA_REF=$(objdump -d build/slr_decode | grep -cE 'vf(n)?m(add|sub)[0-9]+[sp]d' || true)
fi
GCC=$(gcc --version | head -1)
cat > "$OUT/BUILD_INFO.json" <<EOF
{"variants": {
  "negctl-fma": {"binary": "c/$OUT/slr_decode_fma", "binary_sha256": "$(sha256sum "$OUT/slr_decode_fma" | cut -d' ' -f1)",
                 "cflags": "$FP_FMA", "fma_instructions": $NFMA},
  "negctl-libm": {"binary": "c/$OUT/slr_decode_libm", "binary_sha256": "$(sha256sum "$OUT/slr_decode_libm" | cut -d' ' -f1)",
                  "cflags": "$FP_LIBM", "libm": "$(ldd "$OUT/slr_decode_libm" | grep -o 'libm.so[^ ]*' | head -1)"}},
 "reference_fma_instructions": $NFMA_REF,
 "source_sha256": "$(sha256sum slr_decode.c | cut -d' ' -f1)", "gcc": "$GCC", "glibc": "$(ldd --version | head -1)",
 "uname": "$(uname -srm)", "built": "$(date -Iseconds)"}
EOF
cat "$OUT/BUILD_INFO.json"
echo built negative controls
