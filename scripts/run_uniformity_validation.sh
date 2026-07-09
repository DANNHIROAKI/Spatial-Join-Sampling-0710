#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/python:${PYTHONPATH:-}"
DATASET="${1:?usage: scripts/run_uniformity_validation.sh DATASET SAMPLE_OUTPUT [OUT_JSON]}"
SAMPLES="${2:?usage: scripts/run_uniformity_validation.sh DATASET SAMPLE_OUTPUT [OUT_JSON]}"
OUT="${3:-$ROOT/results/checked/uniformity.json}"
python -m sjs_exp.validation.uniformity \
  --dataset "$DATASET" \
  --samples-file "$SAMPLES" \
  --out "$OUT" \
  --buckets "${UNIFORMITY_BUCKETS:-64}" \
  --fail-pvalue-below "${UNIFORMITY_FAIL_PVALUE_BELOW:-1e-8}" \
  --max-invalid-pairs "${UNIFORMITY_MAX_INVALID_PAIRS:-0}" \
  --min-samples "${UNIFORMITY_MIN_SAMPLES:-100}"
