#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/python:${PYTHONPATH:-}"
SUITE="${1:-smoke}"
PLAN="$ROOT/plans/$SUITE.jsonl"
OUT="$ROOT/results/raw/$SUITE.jsonl"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
VALIDATE_SAMPLES="${VALIDATE_SAMPLES:-0}"
DRY_RUN="${DRY_RUN:-0}"
if [[ ! -f "$PLAN" ]]; then
  "$ROOT/scripts/make_plan.sh" "$SUITE" "$PLAN"
fi
args=(python -m sjs_exp.execution.runner --plan "$PLAN" --out "$OUT" --build-dir "$BUILD_DIR" --mode time)
if [[ "${OVERWRITE_RAW:-0}" == "1" || "${OVERWRITE_RAW:-0}" == "true" ]]; then
  args+=(--overwrite)
fi
if [[ "$VALIDATE_SAMPLES" == "1" || "$VALIDATE_SAMPLES" == "true" ]]; then
  args+=(--validate-samples)
fi
if [[ "$DRY_RUN" == "1" || "$DRY_RUN" == "true" ]]; then
  printf ' '
  printf '%q ' "${args[@]}"
  printf '\n'
  exit 0
fi
"${args[@]}"
