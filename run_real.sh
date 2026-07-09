#!/usr/bin/env bash
# Run the full Setup real-data experiment suite end-to-end on CMAB, GeoLife, and COCO.
#
# This script can either build the real workloads from source paths or use already
# materialized .anchorbox/.meta.json files under data/real_workloads.
#
# Required for building from sources:
#   CMAB_INPUT=/path/to/cmab_table_or_partition_root
#   CMAB_CRS_ID='EPSG:xxxx or proj string for a metric CRS'
#   GEOLIFE_INPUT=/path/to/geolife_partition_root
#   COCO_SOURCE_ROOT=/path/to/coco-spatial-1b
#
# If a source variable is unset, the script expects the corresponding official
# .anchorbox/.meta.json artifacts to already exist in REAL_DATA_DIR.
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

require_file_pair() {
  local stem="$1"
  local box="$REAL_DATA_DIR/${stem}.anchorbox"
  local meta="$REAL_DATA_DIR/${stem}.meta.json"
  if [[ ! -f "$box" ]]; then MISSING_REAL_ARTIFACTS+=("$box"); fi
  if [[ ! -f "$meta" ]]; then MISSING_REAL_ARTIFACTS+=("$meta"); fi
}

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
STEM="${STEM:-setup_real_all_${RUN_ID}}"

REAL_DATA_DIR="${REAL_DATA_DIR:-$ROOT/data/real_workloads}"
BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
BUILD_PROFILE="${BUILD_PROFILE:-full}"
CMAKE_BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}"
REPEATS="${REPEATS:-0,1,2}"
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
VALIDATE_SAMPLES="${VALIDATE_SAMPLES:-0}"
VALIDATE_MEMORY_SAMPLES="${VALIDATE_MEMORY_SAMPLES:-0}"
INCLUDE_LIFTEDRT="${INCLUDE_LIFTEDRT:-1}"
INCLUDE_SWEEPRT="${INCLUDE_SWEEPRT:-1}"
ALLOW_MISSING_REAL_METADATA="${ALLOW_MISSING_REAL_METADATA:-0}"
REQUIRE_REAL_ARTIFACTS="${REQUIRE_REAL_ARTIFACTS:-1}"

CMAB_INPUT="${CMAB_INPUT:-}"
CMAB_CRS_ID="${CMAB_CRS_ID:-UNKNOWN_METRIC_CRS}"
CMAB_PROJECTION_UNIT="${CMAB_PROJECTION_UNIT:-meter}"
CMAB_PROVINCE="${CMAB_PROVINCE:-guangdong}"
CMAB_LEVELS="${CMAB_LEVELS:-1,2,3,4}"
CMAB_TARGET_R="${CMAB_TARGET_R:-471643}"
CMAB_TARGET_S="${CMAB_TARGET_S:-471642}"
CMAB_UID_COL="${CMAB_UID_COL:-building_uid}"
CMAB_FUNCTION_CLASS_COL="${CMAB_FUNCTION_CLASS_COL:-function_class}"
CMAB_BASE_COLS="${CMAB_BASE_COLS:-xmin,ymin,xmax,ymax}"
CMAB_EXPANDED_COLS="${CMAB_EXPANDED_COLS:-}"
CMAB_ALLOW_UNKNOWN_CRS="${CMAB_ALLOW_UNKNOWN_CRS:-0}"
CMAB_ALLOW_PREFILTER="${CMAB_ALLOW_PREFILTER:-0}"
CMAB_NO_RANK_COMPRESS="${CMAB_NO_RANK_COMPRESS:-0}"

GEOLIFE_INPUT="${GEOLIFE_INPUT:-}"
GEOLIFE_DIMS="${GEOLIFE_DIMS:-3,4}"
GEOLIFE_LEVELS="${GEOLIFE_LEVELS:-1,2,3}"
GEOLIFE_MAX_PER_SIDE="${GEOLIFE_MAX_PER_SIDE:-500000}"
GEOLIFE_NO_RANK_COMPRESS="${GEOLIFE_NO_RANK_COMPRESS:-0}"

COCO_SOURCE_ROOT="${COCO_SOURCE_ROOT:-}"
COCO_SHARDS="${COCO_SHARDS:-0,1,2}"
COCO_IMAGES_PER_SHARD="${COCO_IMAGES_PER_SHARD:-100}"

mkdir -p "$REAL_DATA_DIR" "$ROOT/plans" "$ROOT/results/raw" "$ROOT/results/checked" "$ROOT/results/aggregated" "$BUILD_DIR"

if ! truthy "$SKIP_BUILD"; then
  log "Building C++ runners/tests with BUILD_PROFILE=$BUILD_PROFILE, CMAKE_BUILD_TYPE=$CMAKE_BUILD_TYPE"
  BUILD_DIR="$BUILD_DIR" CMAKE_BUILD_TYPE="$CMAKE_BUILD_TYPE" "$ROOT/scripts/build_all.sh" "$BUILD_PROFILE"
fi

if ! truthy "$SKIP_DATA"; then
  if [[ -n "$CMAB_INPUT" ]]; then
    if [[ "$CMAB_CRS_ID" == "UNKNOWN_METRIC_CRS" ]] && ! truthy "$CMAB_ALLOW_UNKNOWN_CRS"; then
      echo "CMAB_CRS_ID must name the projected metric CRS used by CMAB_INPUT." >&2
      echo "For dry-run fixtures only, set CMAB_ALLOW_UNKNOWN_CRS=1." >&2
      exit 2
    fi
    log "Building CMAB official workloads"
    cmab_args=(
      python -m sjs_exp.data.real_cmab
      --input "$CMAB_INPUT"
      --out-dir "$REAL_DATA_DIR"
      --dataset-prefix CMAB_1M
      --province "$CMAB_PROVINCE"
      --levels "$CMAB_LEVELS"
      --uid-col "$CMAB_UID_COL"
      --function-class-col "$CMAB_FUNCTION_CLASS_COL"
      --base-cols "$CMAB_BASE_COLS"
      --target-R "$CMAB_TARGET_R"
      --target-S "$CMAB_TARGET_S"
      --crs-id "$CMAB_CRS_ID"
      --projection-unit "$CMAB_PROJECTION_UNIT"
    )
    if [[ -n "$CMAB_EXPANDED_COLS" ]]; then cmab_args+=(--expanded-cols "$CMAB_EXPANDED_COLS"); fi
    if truthy "$CMAB_ALLOW_UNKNOWN_CRS"; then cmab_args+=(--allow-unknown-crs); fi
    if truthy "$CMAB_ALLOW_PREFILTER"; then cmab_args+=(--allow-prefilter); fi
    if truthy "$CMAB_NO_RANK_COMPRESS"; then cmab_args+=(--no-rank-compress); fi
    "${cmab_args[@]}"
  else
    log "CMAB_INPUT is unset; expecting prebuilt CMAB_1M_level*.anchorbox/.meta.json in $REAL_DATA_DIR"
  fi

  if [[ -n "$GEOLIFE_INPUT" ]]; then
    log "Building GeoLife official workloads"
    geolife_args=(
      python -m sjs_exp.data.real_geolife
      --input "$GEOLIFE_INPUT"
      --out-dir "$REAL_DATA_DIR"
      --dims "$GEOLIFE_DIMS"
      --levels "$GEOLIFE_LEVELS"
      --max-per-side "$GEOLIFE_MAX_PER_SIDE"
    )
    if truthy "$GEOLIFE_NO_RANK_COMPRESS"; then geolife_args+=(--no-rank-compress); fi
    "${geolife_args[@]}"
  else
    log "GEOLIFE_INPUT is unset; expecting prebuilt GeoLife_*_1M_level*.anchorbox/.meta.json in $REAL_DATA_DIR"
  fi

  if [[ -n "$COCO_SOURCE_ROOT" ]]; then
    log "Building COCO official workloads"
    python -m sjs_exp.data.real_coco \
      --source-root "$COCO_SOURCE_ROOT" \
      --out-dir "$REAL_DATA_DIR" \
      --shards "$COCO_SHARDS" \
      --images-per-shard "$COCO_IMAGES_PER_SHARD" \
      --dataset-prefix COCO_1M
  else
    log "COCO_SOURCE_ROOT is unset; expecting prebuilt COCO_1M_coco_hash_shard_*.anchorbox/.meta.json in $REAL_DATA_DIR"
  fi
fi

if truthy "$REQUIRE_REAL_ARTIFACTS" && ! truthy "$ALLOW_MISSING_REAL_METADATA"; then
  MISSING_REAL_ARTIFACTS=()
  for lev in 1 2 3 4; do require_file_pair "CMAB_1M_level${lev}"; done
  for dim in 3 4; do
    for lev in 1 2 3; do require_file_pair "GeoLife_${dim}D_1M_level${lev}"; done
  done
  for shard in 0 1 2; do require_file_pair "COCO_1M_coco_hash_shard_${shard}"; done
  if [[ "${#MISSING_REAL_ARTIFACTS[@]}" -gt 0 ]]; then
    echo "Missing official real workload artifacts:" >&2
    printf '  %s\n' "${MISSING_REAL_ARTIFACTS[@]}" >&2
    echo "Provide CMAB_INPUT / GEOLIFE_INPUT / COCO_SOURCE_ROOT, or prebuild the artifacts under REAL_DATA_DIR=$REAL_DATA_DIR." >&2
    exit 2
  fi
fi

if ! truthy "$SKIP_PLAN"; then
  log "Creating real_all plan at $PLAN"
  plan_args=(
    python -m sjs_exp.planning.suites
    --suite real_all
    --out "$PLAN"
    --real-data-dir "$REAL_DATA_DIR"
    --repeats "$REPEATS"
    --timeout-sec "$TIMEOUT_SEC"
  )
  if truthy "$INCLUDE_LIFTEDRT"; then plan_args+=(--include-liftedrt); else plan_args+=(--exclude-liftedrt); fi
  if truthy "$INCLUDE_SWEEPRT"; then plan_args+=(--include-sweeprt); else plan_args+=(--exclude-sweeprt); fi
  if truthy "$ALLOW_MISSING_REAL_METADATA"; then plan_args+=(--allow-missing-real-metadata); fi
  "${plan_args[@]}"
fi

if ! truthy "$SKIP_RUN"; then
  if [[ ! -f "$PLAN" ]]; then
    echo "Missing plan: $PLAN" >&2
    exit 2
  fi
  if truthy "$OVERWRITE_RAW"; then
    : > "$RAW_JSONL"
  fi

  log "Running real-data timing mode"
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

  log "Running real-data memory-profile mode"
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
  log "Aggregating real-data results"
  python -m sjs_exp.analysis.aggregate --raw "$AGG_INPUT" --out "$AGG_CSV"
fi

log "Real-data run complete"
echo "PLAN=$PLAN"
echo "RAW_JSONL=$RAW_JSONL"
echo "CHECKED_JSONL=$CHECKED_JSONL"
echo "AGG_CSV=$AGG_CSV"
