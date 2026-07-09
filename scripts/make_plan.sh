#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/python:${PYTHONPATH:-}"
SUITE="${1:-smoke}"
OUT="${2:-$ROOT/plans/$SUITE.jsonl}"
args=(python -m sjs_exp.planning.suites --suite "$SUITE" --out "$OUT" --timeout-sec "${TIMEOUT_SEC:-900}")
case "${INCLUDE_LIFTEDRT:-1}" in
  0|false|FALSE|no|NO|off|OFF) args+=(--exclude-liftedrt) ;;
  *) args+=(--include-liftedrt) ;;
esac
case "${INCLUDE_SWEEPRT:-1}" in
  0|false|FALSE|no|NO|off|OFF) args+=(--exclude-sweeprt) ;;
  *) args+=(--include-sweeprt) ;;
esac
case "${ALLOW_UNCERTIFIED_DEBUG_DATASETS:-${ALLOW_UNCERTIFIED_DEBUG_PLAN:-0}}" in
  1|true|TRUE|yes|YES|on|ON) args+=(--allow-uncertified-debug-datasets) ;;
esac
case "${ALLOW_MISSING_REAL_METADATA:-0}" in
  1|true|TRUE|yes|YES|on|ON) args+=(--allow-missing-real-metadata) ;;
esac
"${args[@]}"
