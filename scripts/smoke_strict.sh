#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; export PYTHONPATH="$ROOT/python:${PYTHONPATH:-}"; cd "$ROOT"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
JOBS="${JOBS:-2}" BUILD_DIR="$BUILD_DIR" bash scripts/build_all.sh fast -DANCHOR_EXPERIMENTS_OPT_FLAG="${OPT_FLAG:--O1}"
PYTHONPATH=python python -m pytest -q
ctest --test-dir "$BUILD_DIR" --output-on-failure
SMOKE_TUNE_SAMPLES="${SMOKE_TUNE_SAMPLES:-20000}" bash scripts/smoke.sh
SEMANTIC_MATRIX_PRESET=fast SEMANTIC_MATRIX_DIMS="1,2,3" BUILD_DIR="$BUILD_DIR" bash scripts/run_semantic_matrix.sh "$ROOT/results/checked/semantic_matrix_strict.json"
