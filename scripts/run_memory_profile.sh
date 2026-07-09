#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/python:${PYTHONPATH:-}"
PLAN="${1:-$ROOT/plans/smoke.jsonl}"
OUT="${2:-$ROOT/results/memory_raw/smoke.memory.jsonl}"
VALIDATE_MEMORY_SAMPLES="${VALIDATE_MEMORY_SAMPLES:-0}"
VALIDATE_FLAG=()
if [[ "$VALIDATE_MEMORY_SAMPLES" == "1" || "$VALIDATE_MEMORY_SAMPLES" == "true" ]]; then
  VALIDATE_FLAG=(--validate-samples)
fi
python -m sjs_exp.execution.runner \
  --plan "$PLAN" \
  --out "$OUT" \
  --build-dir "$ROOT/build" \
  --mode memory \
  "${VALIDATE_FLAG[@]}" \
  --rss-interval-ms 100 \
  --memory-cap-fraction "${MEMORY_CAP_FRACTION:-0.8}"
