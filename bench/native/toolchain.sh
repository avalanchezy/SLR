#!/bin/bash
# envs/ins-bench toolchain helpers, sourced by build_native.sh and build_alp_tests.sh (WSL Ubuntu-26.04).
# Disk footprint: E: is exFAT with 1 MiB clusters, so every file costs >= 1 MiB. The unpacked wheels held 20,597 files
# (21 GB allocated for 650 MB of data). Hence: the zig tree is pruned to the native x86_64-linux-gnu target
# (prune_zig), cmake is unpacked only for the optional ALP unit-test build and removed afterwards (ensure_cmake /
# drop_cmake), and the zig cache is deleted after each build (clean_zig_cache; KEEP_ZIG_CACHE=1 keeps it).
# The wheels themselves stay in envs/ins-bench/wheels (sha256 below and in envs/ins-bench/README.txt), so every
# removed file can be restored by re-unpacking. Nothing from the wheels is executed except the zig/cmake/ninja
# binaries that ARE the toolchain.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
E=$ROOT/envs/ins-bench
ZIG_WHL=ziglang-0.13.0-py3-none-manylinux_2_12_x86_64.manylinux2010_x86_64.musllinux_1_1_x86_64.whl
ZIG_SHA=3ce0c9f16547e5d61b32e0d226926e9a2552ef4b91fccf7ab5ea1a623a77824b
CMAKE_WHL=cmake-3.31.10-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl
CMAKE_SHA=2f766bb46367e5e0559fa33184653754bce044583a06014dcaebf8e6dff8a1f1

unpack_wheel() {  # <wheel file name> <sha256> <destination dir>
  local w=$E/wheels/$1
  echo "$2  $w" | sha256sum -c --quiet -
  rm -rf "$3.partial"
  mkdir -p "$3.partial"
  unzip -q "$w" -d "$3.partial"
  mv "$3.partial" "$3"
}

prune_zig() {  # idempotent: keep only what zig c++/cc needs for the native x86_64-linux-gnu (glibc) target
  local L=$E/zig_whl/ziglang/lib d
  rm -rf "$L/libc/darwin" "$L/libc/mingw" "$L/libc/musl" "$L/libc/wasi" "$L/tsan" "$L/docs"
  for d in "$L"/libc/include/*/; do
    case "$(basename "$d")" in
      any-linux-any|generic-glibc|x86-linux-any|x86_64-linux-gnu) ;;
      *) rm -rf "$d" ;;
    esac
  done
}

ensure_zig() {
  if [ ! -e "$E/zig_whl/ziglang/zig" ]; then
    echo "unpacking $ZIG_WHL"
    unpack_wheel "$ZIG_WHL" "$ZIG_SHA" "$E/zig_whl"
    chmod +x "$E/zig_whl/ziglang/zig" 2>/dev/null || true
  fi
  prune_zig
}

ensure_cmake() {
  if [ ! -e "$E/cmake_whl/cmake/data/bin/cmake" ]; then
    echo "unpacking $CMAKE_WHL"
    unpack_wheel "$CMAKE_WHL" "$CMAKE_SHA" "$E/cmake_whl"
    chmod +x "$E/cmake_whl/cmake/data/bin/"* 2>/dev/null || true
  fi
}

drop_cmake() { [ "${KEEP_CMAKE:-0}" = "1" ] || rm -rf "$E/cmake_whl"; }

clean_zig_cache() { [ "${KEEP_ZIG_CACHE:-0}" = "1" ] || rm -rf "$E/zig-cache"; }

footprint() {  # files and apparent size of envs/ins-bench (allocated >= files x 1 MiB on this exFAT volume)
  echo "envs/ins-bench: $(find "$E" -type f | wc -l) files, $(du -s --apparent-size -m "$E" | cut -f1) MB apparent"
}
