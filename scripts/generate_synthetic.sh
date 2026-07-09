#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/python:${PYTHONPATH:-}"
SUITE="${SUITE:-smoke}"
SEEDS="${SEEDS:-0}"
TUNE_SAMPLES="${TUNE_SAMPLES:-200000}"
REPORT_SAMPLES="${REPORT_SAMPLES:-0}"
REPORT_SAMPLES_MAX="${REPORT_SAMPLES_MAX:-0}"
ALLOW_UNRESOLVED_DEBUG_OUTPUT="${ALLOW_UNRESOLVED_DEBUG_OUTPUT:-${ALLOW_UNRESOLVED_DEBUG:-0}}"
args=(python -m sjs_exp.data.synthetic_alacarte --suite "$SUITE" --seeds "$SEEDS" --out-dir "$ROOT/data/synthetic" --tune-samples "$TUNE_SAMPLES")
if [[ "$REPORT_SAMPLES" != "0" ]]; then args+=(--report-samples "$REPORT_SAMPLES"); fi
if [[ "$REPORT_SAMPLES_MAX" != "0" ]]; then args+=(--report-samples-max "$REPORT_SAMPLES_MAX"); fi
case "$ALLOW_UNRESOLVED_DEBUG_OUTPUT" in
  1|true|TRUE|yes|YES|on|ON) args+=(--debug-allow-unresolved) ;;
esac
"${args[@]}" "$@"
