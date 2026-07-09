#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/python:${PYTHONPATH:-}"
RAW="${1:-$ROOT/results/raw/smoke.jsonl}"
OUT="${2:-$ROOT/results/aggregated/smoke.csv}"
args=(python -m sjs_exp.analysis.aggregate --raw "$RAW" --out "$OUT")
case "${ALLOW_UNCERTIFIED_SYNTHETIC_AGG:-0}" in
  1|true|TRUE|yes|YES|on|ON) args+=(--allow-uncertified-synthetic) ;;
esac
"${args[@]}"
