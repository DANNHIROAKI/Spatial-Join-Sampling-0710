#!/usr/bin/env bash
# Run the full Setup synthetic experiment suite (G1--G5) end-to-end.
#
# Default behavior is official/strict:
#   1. build all C++ runners for d=1..5,
#   2. generate certified Alacarte synthetic workloads for G1--G5,
#   3. create the synthetic_all plan,
#   4. run timing mode and memory-profile mode,
#   5. run scalable count-consistency validation,
#   6. aggregate final CSVs and sidecars.
#
# Common overrides:
#   SEEDS=0,1,2,3,4
#   SKIP_BUILD=1 SKIP_DATA=1 SKIP_PLAN=1 SKIP_RUN=1 SKIP_CHECK=1 SKIP_AGG=1
#   LIMIT=10 VALIDATE_SAMPLES=1 INCLUDE_SWEEPRT=0 INCLUDE_LIFTEDRT=0
#   REPORT_SAMPLES=250000 REPORT_SAMPLES_MAX=1000000
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/python:${PYTHONPATH:-}"

truthy() {
  case "${1:-0}" in
    1|true|TRUE|yes|YES|on|ON) return 0 ;;
    *) return 1 ;;
  esac
}

log() {
  printf '\n[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
STEM="${STEM:-setup_synthetic_G1-G5_${RUN_ID}}"

SYN_GROUPS="${SYN_GROUPS:-G1,G2,G3,G4,G5}"
SEEDS="${SEEDS:-0,1,2,3,4}"
SYNTHETIC_DATA_DIR="${SYNTHETIC_DATA_DIR:-$ROOT/data/synthetic}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
BUILD_PROFILE="${BUILD_PROFILE:-full}"
CMAKE_BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}"

TUNE_SAMPLES="${TUNE_SAMPLES:-200000}"
REPORT_SAMPLES="${REPORT_SAMPLES:-250000}"
REPORT_SAMPLES_MAX="${REPORT_SAMPLES_MAX:-1000000}"
TIMEOUT_SEC="${TIMEOUT_SEC:-900}"
RSS_INTERVAL_MS="${RSS_INTERVAL_MS:-100}"
MEMORY_CAP_FRACTION="${MEMORY_CAP_FRACTION:-0.8}"
LIMIT="${LIMIT:-0}"

PLAN="${PLAN:-$ROOT/plans/${STEM}.jsonl}"
RAW_JSONL="${RAW_JSONL:-$ROOT/results/raw/${STEM}.jsonl}"
CHECKED_JSONL="${CHECKED_JSONL:-$ROOT/results/checked/${STEM}.checked.jsonl}"
AGG_CSV="${AGG_CSV:-$ROOT/results/aggregated/${STEM}.csv}"

SKIP_BUILD="${SKIP_BUILD:-0}"
SKIP_DATA="${SKIP_DATA:-0}"
SKIP_PLAN="${SKIP_PLAN:-0}"
SKIP_RUN="${SKIP_RUN:-0}"
SKIP_CHECK="${SKIP_CHECK:-0}"
SKIP_AGG="${SKIP_AGG:-0}"
OVERWRITE_RAW="${OVERWRITE_RAW:-1}"
FORCE_DATA="${FORCE_DATA:-0}"
VALIDATE_SAMPLES="${VALIDATE_SAMPLES:-0}"
VALIDATE_MEMORY_SAMPLES="${VALIDATE_MEMORY_SAMPLES:-0}"
INCLUDE_LIFTEDRT="${INCLUDE_LIFTEDRT:-1}"
INCLUDE_SWEEPRT="${INCLUDE_SWEEPRT:-1}"
SKIP_HIGH_DIM_BASELINES="${SKIP_HIGH_DIM_BASELINES:-0}"

ALLOW_UNRESOLVED_DEBUG_OUTPUT="${ALLOW_UNRESOLVED_DEBUG_OUTPUT:-${ALLOW_UNRESOLVED_DEBUG:-0}}"
ALLOW_UNCERTIFIED_DEBUG_PLAN="${ALLOW_UNCERTIFIED_DEBUG_PLAN:-0}"
ALLOW_UNCERTIFIED_DEBUG_AGG="${ALLOW_UNCERTIFIED_DEBUG_AGG:-0}"

mkdir -p "$SYNTHETIC_DATA_DIR" "$ROOT/plans" "$ROOT/results/raw" "$ROOT/results/checked" "$ROOT/results/aggregated" "$BUILD_DIR"

if ! truthy "$SKIP_BUILD"; then
  log "Building C++ runners/tests with BUILD_PROFILE=$BUILD_PROFILE, CMAKE_BUILD_TYPE=$CMAKE_BUILD_TYPE"
  BUILD_DIR="$BUILD_DIR" CMAKE_BUILD_TYPE="$CMAKE_BUILD_TYPE" "$ROOT/scripts/build_all.sh" "$BUILD_PROFILE"
fi

if ! truthy "$SKIP_DATA"; then
  IFS=',' read -r -a groups <<< "$SYN_GROUPS"
  for group in "${groups[@]}"; do
    group="${group//[[:space:]]/}"
    [[ -n "$group" ]] || continue
    args=(
      python -m sjs_exp.data.synthetic_alacarte
      --suite "$group"
      --seeds "$SEEDS"
      --out-dir "$SYNTHETIC_DATA_DIR"
      --tune-samples "$TUNE_SAMPLES"
    )
    if [[ "$REPORT_SAMPLES" != "0" ]]; then
      args+=(--report-samples "$REPORT_SAMPLES")
    fi
    if [[ "$REPORT_SAMPLES_MAX" != "0" ]]; then
      args+=(--report-samples-max "$REPORT_SAMPLES_MAX")
    fi
    if truthy "$FORCE_DATA"; then
      args+=(--force)
    fi
    if truthy "$ALLOW_UNRESOLVED_DEBUG_OUTPUT"; then
      args+=(--debug-allow-unresolved)
    fi
    log "Generating synthetic workload group $group"
    "${args[@]}"
  done
fi

if ! truthy "$SKIP_PLAN"; then
  if truthy "$ALLOW_UNRESOLVED_DEBUG_OUTPUT" && ! truthy "$ALLOW_UNCERTIFIED_DEBUG_PLAN"; then
    echo "Refusing to create an official synthetic plan from debug/uncertified outputs." >&2
    echo "Set ALLOW_UNCERTIFIED_DEBUG_PLAN=1 only for local diagnostic runs." >&2
    exit 2
  fi
  log "Creating synthetic_all plan at $PLAN"
  plan_args=(
    python -m sjs_exp.planning.suites
    --suite synthetic_all
    --out "$PLAN"
    --synthetic-data-dir "$SYNTHETIC_DATA_DIR"
    --seeds "$SEEDS"
    --timeout-sec "$TIMEOUT_SEC"
  )
  if truthy "$INCLUDE_LIFTEDRT"; then plan_args+=(--include-liftedrt); else plan_args+=(--exclude-liftedrt); fi
  if truthy "$INCLUDE_SWEEPRT"; then plan_args+=(--include-sweeprt); else plan_args+=(--exclude-sweeprt); fi
  if truthy "$ALLOW_UNCERTIFIED_DEBUG_PLAN"; then plan_args+=(--allow-uncertified-debug-datasets); fi
  "${plan_args[@]}"
  if truthy "$SKIP_HIGH_DIM_BASELINES"; then
    log "Filtering d>=4 LiftedRT/SweepRT rows from plan at $PLAN"
    tmp_plan="${PLAN}.tmp.$$"
    python - "$PLAN" "$tmp_plan" <<'PYFILTER'
import json
import sys
from pathlib import Path

inp = Path(sys.argv[1])
out = Path(sys.argv[2])
dropped = 0
kept = 0
with inp.open() as src, out.open('w') as dst:
    for line in src:
        if not line.strip():
            continue
        row = json.loads(line)
        try:
            d = int(row.get('d', 0))
        except (TypeError, ValueError):
            d = 0
        method = str(row.get('method') or row.get('algorithm') or '')
        if d >= 4 and method in {'LiftedRT', 'SweepRT'}:
            dropped += 1
            continue
        dst.write(json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n')
        kept += 1
print(f'kept {kept} plan rows; dropped {dropped} high-dimensional baseline rows', file=sys.stderr)
PYFILTER
    mv "$tmp_plan" "$PLAN"
  fi
fi

if ! truthy "$SKIP_RUN"; then
  if [[ ! -f "$PLAN" ]]; then
    echo "Missing plan: $PLAN" >&2
    exit 2
  fi
  if truthy "$OVERWRITE_RAW"; then
    : > "$RAW_JSONL"
  fi

  log "Running synthetic timing mode"
  time_args=(
    python -m sjs_exp.execution.runner
    --plan "$PLAN"
    --out "$RAW_JSONL"
    --build-dir "$BUILD_DIR"
    --mode time
  )
  if [[ "$LIMIT" != "0" ]]; then time_args+=(--limit "$LIMIT"); fi
  if truthy "$VALIDATE_SAMPLES"; then time_args+=(--validate-samples); fi
  "${time_args[@]}"

  log "Running synthetic memory-profile mode"
  mem_args=(
    python -m sjs_exp.execution.runner
    --plan "$PLAN"
    --out "$RAW_JSONL"
    --build-dir "$BUILD_DIR"
    --mode memory
    --rss-interval-ms "$RSS_INTERVAL_MS"
    --memory-cap-fraction "$MEMORY_CAP_FRACTION"
  )
  if [[ "$LIMIT" != "0" ]]; then mem_args+=(--limit "$LIMIT"); fi
  if truthy "$VALIDATE_MEMORY_SAMPLES"; then mem_args+=(--validate-samples); fi
  "${mem_args[@]}"
fi

AGG_INPUT="$RAW_JSONL"
if ! truthy "$SKIP_CHECK"; then
  if [[ ! -f "$RAW_JSONL" ]]; then
    echo "Missing raw JSONL: $RAW_JSONL" >&2
    exit 2
  fi
  log "Running scalable count-consistency validation"
  python -m sjs_exp.validation.scalable --raw "$RAW_JSONL" --out "$CHECKED_JSONL"
  AGG_INPUT="$CHECKED_JSONL"
fi

if ! truthy "$SKIP_AGG"; then
  if [[ ! -f "$AGG_INPUT" ]]; then
    echo "Missing aggregation input: $AGG_INPUT" >&2
    exit 2
  fi
  log "Aggregating synthetic results"
  agg_args=(python -m sjs_exp.analysis.aggregate --raw "$AGG_INPUT" --out "$AGG_CSV")
  if truthy "$ALLOW_UNCERTIFIED_DEBUG_AGG"; then
    agg_args+=(--allow-uncertified-synthetic)
  fi
  "${agg_args[@]}"
fi

log "Synthetic G1--G5 run complete"
echo "PLAN=$PLAN"
echo "RAW_JSONL=$RAW_JSONL"
echo "CHECKED_JSONL=$CHECKED_JSONL"
echo "AGG_CSV=$AGG_CSV"
