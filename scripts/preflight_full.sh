#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; export PYTHONPATH="$ROOT/python:${PYTHONPATH:-}"; cd "$ROOT"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
JOBS="${JOBS:-2}" BUILD_DIR="$BUILD_DIR" bash scripts/build_all.sh full -DANCHOR_EXPERIMENTS_OPT_FLAG="${OPT_FLAG:--O2}"
PYTHONPATH=python python -m pytest -q
ctest --test-dir "$BUILD_DIR" --output-on-failure
SEMANTIC_MATRIX_PRESET=full BUILD_DIR="$BUILD_DIR" bash scripts/run_semantic_matrix.sh "$ROOT/results/checked/semantic_matrix_full.json"
UNIFORMITY_MATRIX_PRESET=full BUILD_DIR="$BUILD_DIR" bash scripts/run_uniformity_matrix.sh "$ROOT/results/checked/uniformity_matrix_full.json"
SUITE=smoke SEEDS=0 REPORT_SAMPLES="${REPORT_SAMPLES:-200000}" REPORT_SAMPLES_MAX="${REPORT_SAMPLES_MAX:-1000000}" bash scripts/generate_synthetic.sh
bash scripts/make_plan.sh smoke "$ROOT/plans/smoke.preflight.jsonl"
OVERWRITE_RAW=1 BUILD_DIR="$BUILD_DIR" VALIDATE_SAMPLES=1 bash scripts/run_dual_mode.sh smoke
bash scripts/aggregate_results.sh "$ROOT/results/raw/smoke.dual.jsonl" "$ROOT/results/aggregated/smoke.preflight.csv"
