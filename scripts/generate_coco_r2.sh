#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/python:${PYTHONPATH:-}"
COCO_SOURCE_ROOT="${COCO_SOURCE_ROOT:-$ROOT/data/raw/coco-spatial-1b}"
python -m sjs_exp.data.real_coco \
  --source-root "$COCO_SOURCE_ROOT" \
  --out-dir "$ROOT/data/real_workloads" \
  --images-per-shard "${COCO_IMAGES_PER_SHARD:-100}" \
  --shards "${COCO_SHARDS:-0,1,2}" \
  --dataset-prefix "${COCO_DATASET_PREFIX:-COCO_1M}"
