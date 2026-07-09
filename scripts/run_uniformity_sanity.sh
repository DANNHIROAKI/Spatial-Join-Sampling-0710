#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/python:${PYTHONPATH:-}"
DATASET="${DATASET:-${1:-}}"
SAMPLES_FILE="${SAMPLES_FILE:-${2:-}}"
OUT="${OUT:-${3:-$ROOT/results/checked/uniformity_sanity.json}}"
BUCKETS="${BUCKETS:-${4:-128}}"
PVALUE_THRESHOLD="${PVALUE_THRESHOLD:-1e-8}"
if [[ -z "$DATASET" || -z "$SAMPLES_FILE" ]]; then
  echo "usage: DATASET=path.anchorbox SAMPLES_FILE=samples.tsv $0 [dataset] [samples_file] [out] [buckets]" >&2
  exit 2
fi
python -m sjs_exp.validation.uniformity_debug \
  --dataset "$DATASET" \
  --samples-file "$SAMPLES_FILE" \
  --buckets "$BUCKETS" \
  --pvalue-threshold "$PVALUE_THRESHOLD" \
  --fail-on-warning \
  --out "$OUT"
