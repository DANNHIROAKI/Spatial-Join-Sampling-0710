#!/usr/bin/env bash
# End-to-end synthetic G1--G5 runner.
# The experiment matrix is sourced from sjs_exp.planning.suites and
# sjs_exp.data.synthetic_alacarte, so this script cannot drift from the Python
# planner definitions.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/python:${PYTHONPATH:-}"

SEEDS="${SEEDS:-0,1,2,3,4}"
SYN_GROUPS="${SYN_GROUPS:-G1,G2,G3,G4,G5}"
TUNE_SAMPLES="${TUNE_SAMPLES:-200000}"
REPORT_SAMPLES="${REPORT_SAMPLES:-0}"
REPORT_SAMPLES_MAX="${REPORT_SAMPLES_MAX:-0}"
ALLOW_UNRESOLVED_DEBUG_OUTPUT="${ALLOW_UNRESOLVED_DEBUG_OUTPUT:-${ALLOW_UNRESOLVED_DEBUG:-0}}"
ALLOW_UNCERTIFIED_DEBUG_PLAN="${ALLOW_UNCERTIFIED_DEBUG_PLAN:-0}"
ALLOW_UNCERTIFIED_DEBUG_AGG="${ALLOW_UNCERTIFIED_DEBUG_AGG:-0}"
FORCE_DATA="${FORCE_DATA:-0}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
STEM="${STEM:-ANCHOR_G1-G5_synthetic_runs_${RUN_ID}}"
PLAN="${PLAN:-$ROOT/plans/${STEM}.jsonl}"
RAW_JSONL="${RAW_JSONL:-$ROOT/results/raw/${STEM}.jsonl}"
AGG_CSV="${AGG_CSV:-$ROOT/results/aggregated/${STEM}.csv}"
SKIP_BUILD="${SKIP_BUILD:-0}"
SKIP_DATA="${SKIP_DATA:-0}"
SKIP_PLAN="${SKIP_PLAN:-0}"
SKIP_RUN="${SKIP_RUN:-0}"
SKIP_AGG="${SKIP_AGG:-0}"
VALIDATE_SAMPLES="${VALIDATE_SAMPLES:-0}"
RSS_INTERVAL_MS="${RSS_INTERVAL_MS:-100}"
MEMORY_CAP_FRACTION="${MEMORY_CAP_FRACTION:-0.8}"
TIMEOUT_SEC="${TIMEOUT_SEC:-900}"
LIMIT="${LIMIT:-0}"

truthy() { case "${1:-0}" in 1|true|TRUE|yes|YES|on|ON) return 0 ;; *) return 1 ;; esac; }
log() { printf '\n[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"; }

mkdir -p "$ROOT/data/synthetic" "$ROOT/plans" "$ROOT/results/raw" "$ROOT/results/aggregated" "$BUILD_DIR"

if ! truthy "$SKIP_BUILD"; then
  log "Building C++ runners"
  BUILD_DIR="$BUILD_DIR" "$ROOT/scripts/build_all.sh"
fi

if ! truthy "$SKIP_DATA"; then
  IFS=',' read -r -a groups <<< "$SYN_GROUPS"
  for group in "${groups[@]}"; do
    group="${group//[[:space:]]/}"
    [[ -z "$group" ]] && continue
    args=(python -m sjs_exp.data.synthetic_alacarte --suite "$group" --seeds "$SEEDS" --out-dir "$ROOT/data/synthetic" --tune-samples "$TUNE_SAMPLES")
    if [[ "$REPORT_SAMPLES" != "0" ]]; then args+=(--report-samples "$REPORT_SAMPLES"); fi
    if [[ "$REPORT_SAMPLES_MAX" != "0" ]]; then args+=(--report-samples-max "$REPORT_SAMPLES_MAX"); fi
    if truthy "$FORCE_DATA"; then args+=(--force); fi
    if truthy "$ALLOW_UNRESOLVED_DEBUG_OUTPUT"; then args+=(--debug-allow-unresolved); fi
    log "Generating synthetic suite $group"
    "${args[@]}"
  done
fi

if ! truthy "$SKIP_PLAN"; then
  if truthy "$ALLOW_UNRESOLVED_DEBUG_OUTPUT" && ! truthy "$ALLOW_UNCERTIFIED_DEBUG_PLAN"; then
    echo "Refusing to create an official plan from debug/uncertified synthetic outputs." >&2
    echo "Set ALLOW_UNCERTIFIED_DEBUG_PLAN=1 only for local diagnostics." >&2
    exit 2
  fi
  log "Writing plan via sjs_exp.planning.suites"
  export SYN_GROUPS SEEDS TIMEOUT_SEC PLAN
  export ALLOW_UNCERTIFIED_DEBUG_PLAN
  python - <<'PY'
import json, os
from pathlib import Path
from sjs_exp.planning.suites import build_synthetic_plan

groups=[x.strip() for x in os.environ["SYN_GROUPS"].split(',') if x.strip()]
seeds=[int(x) for x in os.environ["SEEDS"].split(',') if x.strip()]
allow_debug=os.environ.get("ALLOW_UNCERTIFIED_DEBUG_PLAN", "0") in {"1", "true", "TRUE", "yes", "YES", "on", "ON"}
rows=build_synthetic_plan(groups, seeds, Path("data/synthetic"), timeout_sec=int(os.environ.get("TIMEOUT_SEC", "900")), require_certified_synthetic=not allow_debug)
plan=Path(os.environ["PLAN"])
plan.parent.mkdir(parents=True, exist_ok=True)
with plan.open("w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps(r, sort_keys=True)+"\n")
print(f"wrote {len(rows)} rows to {plan}")
PY
fi

if ! truthy "$SKIP_RUN"; then
  : > "$RAW_JSONL"
  time_flags=()
  if truthy "$VALIDATE_SAMPLES"; then time_flags+=(--validate-samples); fi
  log "Running timing mode"
  run_args=(python -m sjs_exp.execution.runner --plan "$PLAN" --out "$RAW_JSONL" --build-dir "$BUILD_DIR" --mode time "${time_flags[@]}")
  if [[ "$LIMIT" != "0" ]]; then run_args+=(--limit "$LIMIT"); fi
  "${run_args[@]}"
  log "Running memory mode"
  mem_args=(python -m sjs_exp.execution.runner --plan "$PLAN" --out "$RAW_JSONL" --build-dir "$BUILD_DIR" --mode memory --rss-interval-ms "$RSS_INTERVAL_MS" --memory-cap-fraction "$MEMORY_CAP_FRACTION")
  if [[ "$LIMIT" != "0" ]]; then mem_args+=(--limit "$LIMIT"); fi
  "${mem_args[@]}"
fi

if ! truthy "$SKIP_AGG"; then
  log "Aggregating results"
  agg_args=(python -m sjs_exp.analysis.aggregate --raw "$RAW_JSONL" --out "$AGG_CSV")
  if truthy "$ALLOW_UNCERTIFIED_DEBUG_AGG"; then agg_args+=(--allow-uncertified-synthetic); fi
  "${agg_args[@]}"
fi

log "Done"
echo "PLAN=$PLAN"
echo "RAW_JSONL=$RAW_JSONL"
echo "AGG_CSV=$AGG_CSV"
