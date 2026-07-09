#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/python:${PYTHONPATH:-}"
ARG1="${1:-}"
if [[ -n "$ARG1" && "$ARG1" != *.json && "$ARG1" != *.jsonl ]]; then
  BUILD_DIR="${BUILD_DIR:-$ARG1}"
  OUT="${2:-$ROOT/results/checked/uniformity_matrix.json}"
else
  BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
  OUT="${1:-$ROOT/results/checked/uniformity_matrix.json}"
fi
WORK_DIR="${UNIFORMITY_MATRIX_WORK_DIR:-$ROOT/results/checked/uniformity_matrix_work}"
PRESET="${UNIFORMITY_MATRIX_PRESET:-full}"
DIMS_ARG=(); if [[ -n "${UNIFORMITY_MATRIX_DIMS:-}" ]]; then DIMS_ARG=(--dims "$UNIFORMITY_MATRIX_DIMS"); fi
python -m sjs_exp.validation.semantic_matrix --build-dir "$BUILD_DIR" --work-dir "$WORK_DIR" --out "$OUT" --preset "$PRESET" "${DIMS_ARG[@]}" --uniformity-only --sample-count "${UNIFORMITY_MATRIX_SAMPLES:-8192}" --chunk-size "${UNIFORMITY_MATRIX_CHUNK_SIZE:-257}" --uniformity official --buckets "${UNIFORMITY_MATRIX_BUCKETS:-16}" --fail-pvalue-below "${UNIFORMITY_MATRIX_FAIL_PVALUE_BELOW:-1e-8}" --min-samples "${UNIFORMITY_MATRIX_MIN_SAMPLES:-100}"
