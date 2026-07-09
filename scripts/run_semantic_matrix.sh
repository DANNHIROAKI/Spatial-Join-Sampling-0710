#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/python:${PYTHONPATH:-}"
ARG1="${1:-}"
if [[ -n "$ARG1" && "$ARG1" != *.json && "$ARG1" != *.jsonl ]]; then
  BUILD_DIR="${BUILD_DIR:-$ARG1}"
  OUT="${2:-$ROOT/results/checked/semantic_matrix.json}"
else
  BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
  OUT="${1:-$ROOT/results/checked/semantic_matrix.json}"
fi
WORK_DIR="${SEMANTIC_MATRIX_WORK_DIR:-$ROOT/results/checked/semantic_matrix_work}"
PRESET="${SEMANTIC_MATRIX_PRESET:-full}"
DIMS_ARG=(); CASES_ARG=()
if [[ -n "${SEMANTIC_MATRIX_DIMS:-}" ]]; then DIMS_ARG=(--dims "$SEMANTIC_MATRIX_DIMS"); fi
if [[ -n "${SEMANTIC_MATRIX_CASES:-}" ]]; then CASES_ARG=(--cases "$SEMANTIC_MATRIX_CASES"); fi
python -m sjs_exp.validation.semantic_matrix --build-dir "$BUILD_DIR" --work-dir "$WORK_DIR" --out "$OUT" --preset "$PRESET" "${DIMS_ARG[@]}" "${CASES_ARG[@]}" --sample-count "${SEMANTIC_MATRIX_SAMPLES:-4096}" --chunk-size "${SEMANTIC_MATRIX_CHUNK_SIZE:-257}" --uniformity "${SEMANTIC_MATRIX_UNIFORMITY:-official}" --buckets "${SEMANTIC_MATRIX_BUCKETS:-16}" --fail-pvalue-below "${SEMANTIC_MATRIX_FAIL_PVALUE_BELOW:-1e-8}" --min-samples "${SEMANTIC_MATRIX_MIN_SAMPLES:-100}"
