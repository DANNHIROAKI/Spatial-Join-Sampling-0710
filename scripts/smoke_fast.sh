#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; export PYTHONPATH="$ROOT/python:${PYTHONPATH:-}"; cd "$ROOT"
BUILD_DIR="${BUILD_DIR:-$ROOT/build_fast}"
JOBS="${JOBS:-2}" TARGETS="brute_force_join liftedrt_runner sweeprt_runner anchor_runner_d1 anchor_runner_d2" BUILD_DIR="$BUILD_DIR" bash scripts/build_all.sh '1;2' -DANCHOR_EXPERIMENTS_OPT_FLAG="${OPT_FLAG:--O0}"
PYTHONPATH=python python -m pytest -q tests/test_repository_hardening.py tests/test_regression_edge_cases.py tests/test_semantic_matrix.py
SEMANTIC_MATRIX_PRESET=fast SEMANTIC_MATRIX_DIMS="1,2" SEMANTIC_MATRIX_SAMPLES="${SEMANTIC_MATRIX_SAMPLES:-1024}" BUILD_DIR="$BUILD_DIR" bash scripts/run_semantic_matrix.sh "$ROOT/results/checked/semantic_matrix_fast.json"
