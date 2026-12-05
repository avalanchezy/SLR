#!/bin/bash
# B2 step 1 (PROTOCOL 3.2): Release build of the fresh cwida/ALP clone @31ca0ed + its unit tests, in WSL.
# Toolchain: envs/ins-bench (clang 18.1.6 as bundled in zig 0.13.0, cmake 3.31.10, ninja 1.13.2; see PROTOCOL_CHANGES).
# cmake is unpacked from its wheel for this build only and removed afterwards (KEEP_CMAKE=1 keeps it); the build tree
# third_party/ALP/build-release is removed after the tests (KEEP_BUILD=1 keeps it); the zig cache is removed
# (KEEP_ZIG_CACHE=1 keeps it). Reason: 1 MiB clusters on E: (see bench/native/toolchain.sh). ALP's CMake fetches
# googletest from GitHub at configure time (network needed).
# Usage (from Windows): wsl.exe -d Ubuntu-26.04 -- bash /mnt/e/.../bench/native/build_alp_tests.sh
# Do not run two zig builds at once (shared cache on drvfs).
set -euo pipefail
source "$(dirname "$0")/toolchain.sh"
SRC=$ROOT/third_party/ALP
B=$SRC/build-release
test "$(git -C "$SRC" rev-parse HEAD)" = "31ca0ed11c93c99d3f5b5c30e01a3e1c3832d3ce"
ensure_zig
ensure_cmake
mkdir -p "$B"
"$E/bin/cmake" -S "$SRC" -B "$B" -G Ninja -DCMAKE_MAKE_PROGRAM="$E/bin/ninja" \
  -DCMAKE_C_COMPILER="$E/bin/clang" -DCMAKE_CXX_COMPILER="$E/bin/clang++" \
  -DCMAKE_AR="$E/bin/ar" -DCMAKE_RANLIB="$E/bin/ranlib" \
  -DCMAKE_BUILD_TYPE=Release -DALP_BUILD_TESTING=ON -DALP_ENABLE_CLANG_TIDY=OFF
"$E/bin/cmake" --build "$B" -j 2
(cd "$B" && "$E/bin/ctest" --output-on-failure)
echo "ALP_TESTS_PASSED"
[ "${KEEP_BUILD:-0}" = "1" ] || rm -rf "$B"
test -z "$(git -C "$SRC" status --porcelain)" && echo "third_party/ALP clean (unmodified @31ca0ed)"
drop_cmake
clean_zig_cache
footprint
echo "ALP_TESTS_DONE"
