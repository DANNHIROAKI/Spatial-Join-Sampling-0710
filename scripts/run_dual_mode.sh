#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/python:${PYTHONPATH:-}"
SUITE="${1:-smoke}"
PLAN="$ROOT/plans/$SUITE.jsonl"
RAW="$ROOT/results/raw/$SUITE.dual.jsonl"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
if [[ ! -f "$PLAN" ]]; then
  "$ROOT/scripts/make_plan.sh" "$SUITE" "$PLAN"
fi
: > "$RAW"
TIME_FLAGS=()
MEM_FLAGS=()
if [[ "${VALIDATE_SAMPLES:-0}" == "1" || "${VALIDATE_SAMPLES:-0}" == "true" ]]; then
  TIME_FLAGS+=(--validate-samples)
fi
if [[ "${VALIDATE_MEMORY_SAMPLES:-0}" == "1" || "${VALIDATE_MEMORY_SAMPLES:-0}" == "true" ]]; then
  MEM_FLAGS+=(--validate-samples)
fi
python -m sjs_exp.execution.runner --plan "$PLAN" --out "$RAW" --build-dir "$BUILD_DIR" --mode time "${TIME_FLAGS[@]}"
python -m sjs_exp.execution.runner --plan "$PLAN" --out "$RAW" --build-dir "$BUILD_DIR" --mode memory --rss-interval-ms "${RSS_INTERVAL_MS:-100}" --memory-cap-fraction "${MEMORY_CAP_FRACTION:-0.8}" "${MEM_FLAGS[@]}"
agg_args=(python -m sjs_exp.analysis.aggregate --raw "$RAW" --out "$ROOT/results/aggregated/$SUITE.csv")
case "${ALLOW_UNCERTIFIED_SYNTHETIC_AGG:-0}" in
  1|true|TRUE|yes|YES|on|ON) agg_args+=(--allow-uncertified-synthetic) ;;
esac
"${agg_args[@]}"
