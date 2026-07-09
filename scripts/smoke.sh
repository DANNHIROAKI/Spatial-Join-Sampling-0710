#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/python:${PYTHONPATH:-}"
cd "$ROOT"

BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
SMOKE_TUNE_SAMPLES="${SMOKE_TUNE_SAMPLES:-20000}"
TARGETS="anchor_runner_d2 anchor_runner_d3 liftedrt_runner sweeprt_runner" BUILD_DIR="$BUILD_DIR" bash scripts/build_all.sh '2;3' -DANCHOR_EXPERIMENTS_OPT_FLAG="${OPT_FLAG:--O1}"
python -m pytest -q
python -m sjs_exp.data.synthetic_alacarte --suite smoke --seeds 0 --out-dir data/synthetic --tune-samples "$SMOKE_TUNE_SAMPLES" --debug-allow-unresolved
python - <<'PY'
import os
from pathlib import Path
from sjs_exp.data.synthetic_alacarte import generate_one
generate_one(Path('data/synthetic'), N=512, d=3, alpha=2, shape_sigma=0, seed=1, group='smoke3d', tune_samples=int(os.environ.get('SMOKE_TUNE_SAMPLES', '20000')), allow_unresolved_debug_output=True, force=False)
PY

D2=data/synthetic/smoke_N256_d2_alpha2_shape0_seed0.anchorbox
D3=data/synthetic/smoke3d_N512_d3_alpha2_shape0_seed1.anchorbox
"$BUILD_DIR"/bin/liftedrt_runner --dataset "$D2" --samples 1000 --sample-seed 123 --validate-samples true
"$BUILD_DIR"/bin/sweeprt_runner --dataset "$D2" --samples 1000 --sample-seed 123 --validate-samples true
"$BUILD_DIR"/bin/anchor_runner_d2 --dataset "$D2" --family streaming --samples 1000 --sample-seed 123 --validate-samples true
"$BUILD_DIR"/bin/anchor_runner_d2 --dataset "$D2" --family compiled  --samples 1000 --sample-seed 123 --validate-samples true
if [[ -z "${UNIFORMITY_SAMPLE_FILE:-}" ]]; then
  UNIFORMITY_SAMPLE_FILE="$(mktemp "${TMPDIR:-/tmp}/anchor_uniformity_samples.XXXXXX.tsv")"
fi
"$BUILD_DIR"/bin/anchor_runner_d2 --dataset "$D2" --family compiled --samples 5000 --sample-seed 999 --validate-samples true --sample-output "$UNIFORMITY_SAMPLE_FILE" >/dev/null
DATASET="$D2" SAMPLES_FILE="$UNIFORMITY_SAMPLE_FILE" BUCKETS="${UNIFORMITY_BUCKETS:-32}" PVALUE_THRESHOLD="${UNIFORMITY_PVALUE_THRESHOLD:-1e-8}" bash scripts/run_uniformity_sanity.sh >/dev/null
"$BUILD_DIR"/bin/liftedrt_runner --dataset "$D3" --samples 1000 --sample-seed 321 --validate-samples true
"$BUILD_DIR"/bin/sweeprt_runner --dataset "$D3" --samples 1000 --sample-seed 321 --validate-samples true
"$BUILD_DIR"/bin/anchor_runner_d3 --dataset "$D3" --family streaming --samples 1000 --sample-seed 321 --validate-samples true
"$BUILD_DIR"/bin/anchor_runner_d3 --dataset "$D3" --family compiled  --samples 1000 --sample-seed 321 --validate-samples true
