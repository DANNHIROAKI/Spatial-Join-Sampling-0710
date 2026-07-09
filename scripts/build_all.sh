#!/usr/bin/env bash
# Configure and build the C++ runners/tests.
# Usage:
#   bash scripts/build_all.sh fast
#   bash scripts/build_all.sh full -DANCHOR_EXPERIMENTS_OPT_FLAG=-O3
#   bash scripts/build_all.sh '2;3;4;5' -DCMAKE_BUILD_TYPE=Release
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DIMS="${1:-2;3;4;5}"
if [[ $# -gt 0 ]]; then
  shift
fi

TEST_MAX_DIM="${ANCHOR_EXPERIMENTS_TEST_MAX_DIM:-3}"
case "$DIMS" in
  fast)
    DIMS="1;2;3"
    TEST_MAX_DIM="${ANCHOR_EXPERIMENTS_TEST_MAX_DIM:-3}"
    ;;
  full)
    DIMS="1;2;3;4;5"
    TEST_MAX_DIM="${ANCHOR_EXPERIMENTS_TEST_MAX_DIM:-5}"
    ;;
esac

BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}"
JOBS="${JOBS:-}"
if [[ -z "$JOBS" ]]; then
  if command -v nproc >/dev/null 2>&1; then
    detected="$(nproc)"
    # Template-heavy high-dimensional builds can overrun small CI containers
    # when every core is used.  Default to a conservative cap; callers that
    # know the machine can still override JOBS explicitly.
    if [[ "$detected" -gt 4 ]]; then JOBS="4"; else JOBS="$detected"; fi
  else
    JOBS="4"
  fi
fi

cmake_args=(
  -S "$ROOT"
  -B "$BUILD_DIR"
  "-DCMAKE_BUILD_TYPE=$BUILD_TYPE"
  "-DANCHOR_EXPERIMENTS_DIMS=$DIMS"
  "-DANCHOR_EXPERIMENTS_TEST_MAX_DIM=$TEST_MAX_DIM"
)
cmake_args+=("$@")

cmake "${cmake_args[@]}"

if [[ -n "${TARGETS:-}" ]]; then
  # TARGETS may be whitespace- or comma-separated.
  IFS=', ' read -r -a targets <<< "$TARGETS"
  for target in "${targets[@]}"; do
    [[ -n "$target" ]] || continue
    cmake --build "$BUILD_DIR" --target "$target" -j"$JOBS"
  done
else
  cmake --build "$BUILD_DIR" -j"$JOBS"
fi
