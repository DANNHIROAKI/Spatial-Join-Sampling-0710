# Runbook

## 1. Install Python dependencies

```bash
# Full development/real-data environment.
python -m pip install -r requirements.txt
python -m pip install -e .

# Minimal synthetic-only environment.
python -m pip install -e .

# Real-data builders require pyarrow.
python -m pip install -e '.[real]'
```

Installing the package is optional for local development because `pyproject.toml` configures `pytest` to add `python/` to `PYTHONPATH`.

## 2. Build C++ runners

```bash
bash scripts/build_all.sh full -DCMAKE_BUILD_TYPE=Release -DANCHOR_EXPERIMENTS_OPT_FLAG=-O3
```

For low-resource CI, use the fast profile, two compile jobs, and low optimization:

```bash
JOBS=2 bash scripts/build_all.sh fast -DANCHOR_EXPERIMENTS_OPT_FLAG=-O0
```

To build only selected targets:

```bash
TARGETS="anchor_runner_d2 sweeprt_runner brute_force_join" \
  bash scripts/build_all.sh '2' -DCMAKE_BUILD_TYPE=Release
```

## 3. Test

```bash
python -m pytest -q
ctest --test-dir build --output-on-failure
```

For an end-to-end sanity check that builds small ANCHOR runners, generates toy data, and validates samples:

```bash
bash scripts/smoke_fast.sh
```

## 4. Generate synthetic data

```bash
SUITE=smoke SEEDS=0 REPORT_SAMPLES=200000 REPORT_SAMPLES_MAX=1000000 bash scripts/generate_synthetic.sh
SUITE=G1 SEEDS=0,1,2,3,4 REPORT_SAMPLES=250000 REPORT_SAMPLES_MAX=1000000 bash scripts/generate_synthetic.sh
```

Alacarte synthetic generation is strict by default: positive-density datasets are written only when the formal expected-density certificate succeeds. For smoke/debug generation, explicitly enable diagnostic output:

```bash
SUITE=smoke SEEDS=0 ALLOW_UNRESOLVED_DEBUG_OUTPUT=1 bash scripts/generate_synthetic.sh
SUITE=G1 SEEDS=0,1,2,3,4 REPORT_SAMPLES=250000 REPORT_SAMPLES_MAX=1000000 bash scripts/generate_synthetic.sh
```


`ALLOW_UNRESOLVED_DEBUG` is accepted as a backward-compatible alias, but new scripts and docs use `ALLOW_UNRESOLVED_DEBUG_OUTPUT`.

Diagnostic datasets are marked in their `.meta.json` with `formal_density_certificate=false` and `status=debug_generated_*`. They should not be mixed into certified synthetic-density experiments. Official planning refuses missing/non-certified synthetic metadata by default; diagnostic plans require `ALLOW_UNCERTIFIED_DEBUG_DATASETS=1` for `scripts/make_plan.sh` or `ALLOW_UNCERTIFIED_DEBUG_PLAN=1` for the full synthetic driver. Official aggregation rejects uncertified synthetic rows by default as a second guard. Data are written to `data/synthetic/` and are intentionally ignored by Git.

## 5. Create experiment plans

```bash
bash scripts/make_plan.sh smoke plans/smoke.jsonl
INCLUDE_SWEEPRT=0 bash scripts/make_plan.sh smoke plans/smoke_no_sweeprt.jsonl
```

Available synthetic suites include `smoke`, `G1`, `G2`, `G3`, `G4`, `G5`, and `synthetic_all`. Synthetic plans require both the `.anchorbox` file and its certified `.meta.json` sidecar unless the explicit debug override is set. Real-data suites require prebuilt `.anchorbox` workloads under `data/real_workloads/`.

## 6. Run a plan

```bash
python -m sjs_exp.execution.runner \
  --plan plans/smoke.jsonl \
  --out results/raw/smoke.jsonl \
  --build-dir build \
  --validate-samples
```

Memory-profile runs are separate from timing runs.  Use `mode=time` for timing rows and `mode=memory` for RSS rows:

```bash
python -m sjs_exp.execution.runner \
  --plan plans/smoke.jsonl \
  --out results/raw/smoke.dual.jsonl \
  --build-dir build \
  --mode time
python -m sjs_exp.execution.runner \
  --plan plans/smoke.jsonl \
  --out results/raw/smoke.dual.jsonl \
  --build-dir build \
  --mode memory \
  --rss-interval-ms 100 \
  --memory-cap-fraction 0.8
```


All four C++ runners process large sample requests in chunks controlled by the plan row field `chunk_size` and the runner flag `--chunk-size`. This keeps ANCHOR, LiftedRT, and SweepRT on the same output-buffer policy for memory profiling.

To avoid appending duplicate raw rows during local reruns, pass `--overwrite` to `python -m sjs_exp.execution.runner` or set `OVERWRITE_RAW=1` for the shell wrappers that support it.

The helper script runs both modes and aggregates them with count-consistency checks:

```bash
bash scripts/run_dual_mode.sh smoke
```

## 7. Aggregate results

```bash
bash scripts/aggregate_results.sh results/raw/smoke.jsonl results/aggregated/smoke.csv
```

Aggregation hard-drops COUNT/MEMBERSHIP mismatches and uncertified synthetic rows by default. Use `ALLOW_UNCERTIFIED_SYNTHETIC_AGG=1` or `--allow-uncertified-synthetic` only for local diagnostics.

## 8. Validate completed runs

```bash
bash scripts/run_validation.sh plans/smoke.jsonl results/raw/smoke.jsonl results/checked/smoke.exhaustive.jsonl
```

Uniformity sanity check for a sample TSV produced by a runner:

```bash
bash scripts/run_uniformity_sanity.sh data/toy.anchorbox results/debug/toy_samples.tsv results/checked/toy_uniformity.json 64
```

This check is a small hash-bucket sanity test, not a replacement for the exact IID proofs. It is useful for catching implementation mistakes that membership validation alone cannot catch.

## 9. Full synthetic driver

```bash
bash scripts/run_synthetic_g1_g5.sh
```

Useful overrides:

```bash
SEEDS=0 LIMIT=10 bash scripts/run_synthetic_g1_g5.sh
INCLUDE_SWEEPRT=0 bash scripts/run_synthetic_g1_g5.sh
VALIDATE_SAMPLES=1 bash scripts/run_synthetic_g1_g5.sh
REPORT_SAMPLES=250000 REPORT_SAMPLES_MAX=1000000 bash scripts/run_synthetic_g1_g5.sh
ALLOW_UNRESOLVED_DEBUG_OUTPUT=1 ALLOW_UNCERTIFIED_DEBUG_PLAN=1 ALLOW_UNCERTIFIED_DEBUG_AGG=1 bash scripts/run_synthetic_g1_g5.sh  # diagnostic only
SKIP_BUILD=1 bash scripts/run_synthetic_g1_g5.sh
```


## 10. Real workload builders

CMAB:

```bash
python -m sjs_exp.data.real_cmab --input /path/to/cmab --out-dir data/real_workloads --crs-id EPSG_OR_PROJ --projection-unit meter
```

GeoLife:

```bash
python -m sjs_exp.data.real_geolife --input /path/to/geolife --out-dir data/real_workloads --dims 3,4 --levels 1,2,3
```

COCO:

```bash
python -m sjs_exp.data.real_coco --source-root /path/to/coco-spatial-1b --out-dir data/real_workloads --shards 0,1,2 --images-per-shard 100
```

The builders write `.anchorbox` files plus `.meta.json` manifests documenting the deterministic split or shard protocol. Official real-data plans require these sidecars by default; use `--allow-missing-real-metadata` only for dry-run plan inspection. The planner propagates sidecar checksums, CRS/projection metadata, split/shard metadata, source fingerprints, and interval-semantics fields into raw rows so aggregation can audit provenance.


## CMAB workload-size guard

The CMAB builder refuses to silently truncate an input table that contains more rows than `target_R + target_S`. This protects the Setup definition of CMAB-1M. Use `--allow-prefilter` only for an explicitly different dry-run fixture; metadata then records `prefiltered_dry_run_not_setup_cmab_1m`.
