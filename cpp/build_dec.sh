#!/usr/bin/env bash
# Build the C reference decoder with the pcodec back-end (needs the zstd and pco libraries from build.sh).
set -euo pipefail
cd "$(dirname "$0")"
W=$HOME/slr_build
# ---- C reference decoder + pcodec back-end (for decoding SLR-pco archives in C). Generated from the unmodified
# c/slr_decode.c (the G3 kernel): only the pcodec branch of decode_stream is filled in; same reference FP flags.
mkdir -p build_dec
SRC=../c/slr_decode.c
grep -q 'die("backend not supported in C kernel (pcodec)");' $SRC || { echo "anchor missing in $SRC"; exit 1; }
sed -e 's|#include "zstd.h"|#include "zstd.h"\nint slr_pco_decompress(int dt, const uint8_t *src, size_t len, uint8_t *dst, size_t n);|' \
    -e 's|    } else die("backend not supported in C kernel (pcodec)");|    } else if (bid == 3) {\n        if (slr_pco_decompress(dt, pl, len, buf, n) != 0) die("pco decode");\n    } else die("backend");|' \
    $SRC > build_dec/slr_decode_pco.c
DFP="-O2 -ffp-contract=off -fno-fast-math -fno-builtin-sincos"
gcc -std=c11 -D_POSIX_C_SOURCE=199309L $DFP -Wall -Wextra -Wno-unused-parameter -I"$W/zstd/lib" \
    -DSLR_VARIANT='"pco"' -DSLR_CFLAGS="\"$DFP\"" build_dec/slr_decode_pco.c \
    "$W/zstd/lib/libzstd.a" "$W/pco_target_v3/release/libslr_pco_ffi.a" -lpthread -ldl -lm -o build_dec/slr_decode_pco
cat > build_dec/BUILD_INFO.json <<EOF2
{"variant": "pco", "binary": "cpp/build_dec/slr_decode_pco", "binary_sha256": "$(sha256sum build_dec/slr_decode_pco | cut -d' ' -f1)",
 "source": "c/slr_decode.c + pcodec branch (cpp/build.sh)", "source_sha256": "$(sha256sum $SRC | cut -d' ' -f1)",
 "generated_sha256": "$(sha256sum build_dec/slr_decode_pco.c | cut -d' ' -f1)", "cflags": "$DFP",
 "fma_instructions_in_kernel": $(objdump -d --no-show-raw-insn build_dec/slr_decode_pco | awk '/^[0-9a-f]+ <.*>:/{fn=$2} /vf(n)?m(add|sub)[0-9]+[sp]d/{print fn}' | grep -vc "pco\|compiler_builtins" || true),
 "gcc": "$(gcc --version | head -1)", "built": "$(date -Iseconds)"}
EOF2
cat build_dec/BUILD_INFO.json
