#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/python:${PYTHONPATH:-}"
PLAN="${1:-$ROOT/plans/smoke.jsonl}"
RAW="${2:-$ROOT/results/raw/smoke.jsonl}"
OUT="${3:-$ROOT/results/checked/smoke.exhaustive.jsonl}"
python -m sjs_exp.validation.exhaustive --plan "$PLAN" --raw "$RAW" --out "$OUT" --build-dir "$ROOT/build"
# Optional official small-instance sampling sanity check.  Supply a dataset and
# a runner --sample-output TSV; this remains separate from exhaustive count
# validation because official performance plans usually do not materialize all samples.
if [[ "${UNIFORMITY_VALIDATE:-0}" =~ ^(1|true|TRUE|yes|YES|on|ON)$ ]]; then
  : "${UNIFORMITY_DATASET:?set UNIFORMITY_DATASET to the .anchorbox path}"
  : "${UNIFORMITY_SAMPLES:?set UNIFORMITY_SAMPLES to a runner --sample-output TSV}"
  "$ROOT/scripts/run_uniformity_validation.sh" "$UNIFORMITY_DATASET" "$UNIFORMITY_SAMPLES" "${UNIFORMITY_OUT:-$ROOT/results/checked/uniformity.json}"
fi
