#!/bin/bash
# Build the B2 (ALP) and B6 (Chimp/Chimp128/Gorilla/Patas) column wrappers in WSL.
#   alp_col      ALP @31ca0ed library sources + bench/native/alp_col.cpp, -O3 (ALP's Release flags + -march=native)
#   alp_col_O0   same sources at -O0 (PROTOCOL B2 rate fallback; used per file only where the -O3 build is not exact)
#   b6_col       third_party/alp_publication codec headers + bench/native/b6_col.cpp, -O3 -march=native
#   *_gcc        optional cross-check builds with the system g++ (BUILD_GCC=1)
# Toolchain: envs/ins-bench/bin/clang++ = clang 18.1.6 as bundled in zig 0.13.0 (PyPI ziglang 0.13.0), pruned to the
# x86_64-linux-gnu target by bench/native/toolchain.sh (re-unpacked from the wheel if missing); see PROTOCOL_CHANGES.
# Usage (from Windows): wsl.exe -d Ubuntu-26.04 -- bash /mnt/e/.../bench/native/build_native.sh
# Env: OUT=<dir> (default bench/native/build; a smoke rebuild can go elsewhere), BUILD_GCC=1, KEEP_ZIG_CACHE=1.
# Do not run two zig builds at once (shared cache on drvfs).
set -euo pipefail
source "$(dirname "$0")/toolchain.sh"
ALP=$ROOT/third_party/ALP
PUB=$ROOT/third_party/alp_publication
OUT=${OUT:-$ROOT/bench/native/build}
CXX=$E/bin/clang++
test "$(git -C "$ALP" rev-parse HEAD)" = "31ca0ed11c93c99d3f5b5c30e01a3e1c3832d3ce"
ensure_zig
mkdir -p "$OUT"
# Link into a WSL-native temp dir, then copy: on /mnt/e (drvfs over exFAT) bytes that ld.lld leaves unwritten
# (alignment gaps, GOT slots filled by ld.so, the null .symtab entry) read back as stale disk data, so binaries linked
# there are not byte-reproducible (code sections were identical; verified 2026-12-03). A fixed working directory
# keeps the DW_AT_comp_dir strings (debug info of zig's compiler_rt/libunwind) identical between builds.
TMPB=$(mktemp -d /tmp/ins-bench-build.XXXXXX)
trap 'rm -rf "$TMPB"' EXIT
cd "$ROOT"
ALP_SRC="falp fastlanes_generated_unffor fastlanes_generated_ffor fastlanes_ffor fastlanes_unffor"
COMMON="-std=c++17 -fPIC -I$ALP/include"
O3="-O3 -DNDEBUG -march=native"

build_alp() {  # <compiler> <flags> <suffix>
  # One compiler invocation per binary: linking separately compiled zig objects from /mnt/e fails in ld.lld
  # ("invalid section index"), while a single invocation (objects kept in zig's cache) links correctly.
  local cxx=$1 flags=$2 sfx=$3 srcs=""
  for f in $ALP_SRC; do srcs="$srcs $ALP/src/$f.cpp"; done
  $cxx $COMMON $flags "$ROOT/bench/native/alp_col.cpp" $srcs -o "$TMPB/alp_col$sfx"
}

build_alp "$CXX" "$O3" ""
build_alp "$CXX" "-O0 -fno-sanitize=all" "_O0"  # zig enables a trapping UBSan at -O0 by default
$CXX -std=c++17 $O3 -I"$PUB/include" "$ROOT/bench/native/b6_col.cpp" -o "$TMPB/b6_col"
BINS="alp_col alp_col_O0 b6_col"
if [ "${BUILD_GCC:-0}" = "1" ]; then
  build_alp g++ "$O3" "_gcc"
  g++ -std=c++17 $O3 -I"$PUB/include" "$ROOT/bench/native/b6_col.cpp" -o "$TMPB/b6_col_gcc"
  BINS="$BINS alp_col_gcc b6_col_gcc"
fi
for b in $BINS; do cp "$TMPB/$b" "$OUT/$b.tmp" && mv -f "$OUT/$b.tmp" "$OUT/$b"; done
(cd "$TMPB" && sha256sum $BINS) > "$TMPB/sha_tmp"
(cd "$OUT" && sha256sum $BINS) | diff - "$TMPB/sha_tmp" >/dev/null || { echo "copy to $OUT changed bytes"; exit 1; }

{
  echo "date: $(date -Iseconds)"
  echo "alp_commit: $(git -C "$ALP" rev-parse HEAD)"
  echo "compiler: $($CXX --version | head -1)"
  echo "toolchain: zig 0.13.0 wheel sha256 $ZIG_SHA, pruned to x86_64-linux-gnu (bench/native/toolchain.sh)"
  echo "flags_O3: $COMMON $O3"
  echo "flags_O0: $COMMON -O0 -fno-sanitize=all"
  echo "b6_flags: -std=c++17 $O3 -I third_party/alp_publication/include"
  [ "${BUILD_GCC:-0}" = "1" ] && echo "gcc: $(g++ --version | head -1)"
  echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2-)"
  echo "avx512f: $(grep -c avx512f /proc/cpuinfo || true)"
  echo "link: ld.lld output in a WSL-native temp dir, then copied (see above); build cwd $ROOT"
  (cd "$OUT" && sha256sum $BINS)
  (cd "$ROOT" && sha256sum bench/native/alp_col.cpp bench/native/b6_col.cpp)
} > "$OUT/BUILD_INFO.txt"
cat "$OUT/BUILD_INFO.txt"
clean_zig_cache
footprint
echo BUILD_NATIVE_DONE
