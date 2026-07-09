# ANCHOR Experiments

This repository contains the C++ implementations and Python experiment harness for exact uniform sampling from cross-color box-intersection joins.

Implemented algorithms:

| Name | Role |
|---|---|
| `AS` | ANCHOR-Streaming. Rebuilds recursive ANCHOR decomposition on demand. |
| `AC` | ANCHOR-Compiled. Materializes terminal atoms and samples through a global weighted index. |
| `LiftedRT` | Lifted static range-tree IQS baseline. |
| `SweepRT` | Two-pass sweep / range-tree baseline. |

All algorithms target half-open boxes and strict overlap in every dimension. The sample output is an ordered sequence of i.i.d. uniform samples with replacement from the join result.

The ANCHOR code in this deliverable is the correctness-first `unified-simple-correctness-first`
implementation.  It implements the same ANCHOR decomposition and exact sampling
semantics as the manuscript, but it does not implement the RouteTree batched
local-view construction used for the strongest asymptotic preprocessing/work
bounds.  Runner JSON makes this explicit via `anchor_impl_profile`.

## Repository layout

```text
cpp/                  C++ algorithms, runners, validators, and shared utilities
python/sjs_exp/       Python dataset generation, planning, execution, analysis, validation
configs/              Example experiment configs
scripts/              Build, smoke-test, planning, run, aggregation, and validation scripts
tests/                Python and C++ tests
docs/                 Current algorithm and experiment documentation
tools/                Small helper utilities
```

Historical optimization notes, old round reports, raw benchmark CSVs, generated datasets, build outputs, and caches have been removed from this deliverable. Generated artifacts should be recreated locally under `build/`, `data/`, `plans/`, and `results/`.

## Requirements

- CMake 3.20+
- A C++20 compiler, for example `g++-11+` or recent Clang
- Python 3.10+
- Python packages from `requirements.txt`

Optional setup:

```bash
# Full development/real-data environment, including pyarrow and pytest.
python -m pip install -r requirements.txt
python -m pip install -e .

# Minimal synthetic-only development install.
python -m pip install -e .

# Real-data builders additionally need the optional real-data extra.
python -m pip install -e '.[real]'
```

## Build

Build runners for the main experiment dimensions 2--5. Dimension 1 is also supported for ANCHOR/SweepRT validation paths. The helper script accepts either an explicit dimension list or the named profiles `fast` and `full`:

```bash
bash scripts/build_all.sh fast
bash scripts/build_all.sh full -DANCHOR_EXPERIMENTS_OPT_FLAG=-O3
bash scripts/build_all.sh '2;3;4;5' -DCMAKE_BUILD_TYPE=Release -DANCHOR_EXPERIMENTS_OPT_FLAG=-O3
```

Equivalent CMake presets are available as `fast-release` (`d=1,2,3`) and `full-release` (`d=1..5`). For low-resource CI or a quick correctness-only build, use a small job count and low optimization:

```bash
JOBS=2 bash scripts/build_all.sh fast -DANCHOR_EXPERIMENTS_OPT_FLAG=-O0
```

Equivalent raw CMake commands:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DANCHOR_EXPERIMENTS_DIMS='2;3;4;5' \
  -DANCHOR_EXPERIMENTS_OPT_FLAG=-O3
cmake --build build -j
```

Runner binaries are written to `build/bin/`:

- `anchor_runner_d1` when dimension 1 is requested, plus `anchor_runner_d2`, `anchor_runner_d3`, `anchor_runner_d4`, `anchor_runner_d5`
- `liftedrt_runner`
- `sweeprt_runner`
- `brute_force_join`

## Tests and preflight gates

Python tests:

```bash
PYTHONPATH=python BUILD_DIR=build python -m pytest -q
```

C++ tests:

```bash
ctest --test-dir build --output-on-failure
```

Fast local gate: build low-dimensional runners, run the hardening regression subset, and execute the semantic/uniformity fixture matrix for d=1,2:

```bash
bash scripts/smoke_fast.sh
```

Strict and full preflight gates:

```bash
bash scripts/smoke_strict.sh
bash scripts/preflight_full.sh
```

The semantic matrix materializes hand-built `.anchorbox` fixtures for half-open boundaries, equal lower endpoints, duplicates, degenerate filtering, empty/full joins, high tie density, and d=1/2/3/5.  Every LiftedRT/SweepRT/AS/AC runner must match `brute_force_join` on both exact `W` and `join_checksum`, produce no membership failures, and pass the official small-instance uniformity gate on statistically informative fixtures.  The standalone official uniformity wrapper is:

```bash
bash scripts/run_uniformity_validation.sh DATASET.anchorbox samples.tsv results/checked/uniformity.json
```

## Minimal example

Create a small `.anchorbox` dataset:

```bash
python tools/write_toy_anchorbox.py data/toy.anchorbox
```

Run AS and AC:

```bash
build/bin/anchor_runner_d2 --dataset data/toy.anchorbox --family streaming --samples 1000 --sample-seed 1 --validate-samples 1
build/bin/anchor_runner_d2 --dataset data/toy.anchorbox --family compiled  --samples 1000 --sample-seed 1 --validate-samples 1
```

Run the baselines:

```bash
build/bin/liftedrt_runner --dataset data/toy.anchorbox --samples 1000 --sample-seed 1 --validate-samples 1
build/bin/sweeprt_runner --dataset data/toy.anchorbox --samples 1000 --sample-seed 1 --validate-samples 1
```

Each runner prints one JSON object containing at least `W`, status, phase timings, and sample validation counters when validation is enabled.

## Synthetic experiment workflow

Generate data, build a plan, run it, and aggregate results:

```bash
SUITE=smoke SEEDS=0 REPORT_SAMPLES=200000 REPORT_SAMPLES_MAX=1000000 bash scripts/generate_synthetic.sh
bash scripts/make_plan.sh smoke plans/smoke.jsonl
python -m sjs_exp.execution.runner --plan plans/smoke.jsonl --out results/raw/smoke.jsonl --build-dir build --validate-samples
python -m sjs_exp.analysis.aggregate --raw results/raw/smoke.jsonl --out results/aggregated/smoke.csv
```

Aggregation hard-drops count/membership mismatches by default. Exact `W` consistency is checked with an immutable join-instance key: synthetic data seeds remain distinct, while real-data repeats, sample-count sweeps, timing/memory rows, and algorithms for the same workload must agree on `W`. Aggregation also rejects uncertified synthetic rows and ANCHOR rows missing the explicit correctness-first implementation profile. It writes `.count_mismatch.*`, `.anchor_profile.*`, and `.rejected.*` diagnostic files. Use `--allow-count-mismatch`, `--allow-uncertified-synthetic`, or `--allow-anchor-profile-mismatch` only for forensic inspection, not for main performance tables.

Full G1--G5 synthetic campaign driver:

```bash
bash scripts/run_synthetic_g1_g5.sh
```

Strict Alacarte generation writes only formally certified datasets by default. Sparse targets can require large represented-report budgets; use `REPORT_SAMPLES` / `REPORT_SAMPLES_MAX` to request stronger certificates. The planner refuses missing or non-certified synthetic `.meta.json` files by default, and the aggregator repeats this guard on raw result rows. The `ALLOW_UNRESOLVED_DEBUG_OUTPUT=1` switch is intended only for local smoke/debug runs and marks emitted datasets as non-certified in metadata; creating a plan from such data additionally requires `ALLOW_UNCERTIFIED_DEBUG_DATASETS=1` or `ALLOW_UNCERTIFIED_DEBUG_PLAN=1`, and official aggregation will still reject it unless explicitly overridden.

Useful overrides:

```bash
SEEDS=0 LIMIT=10 bash scripts/run_synthetic_g1_g5.sh
REPORT_SAMPLES=1000000 REPORT_SAMPLES_MAX=8000000 bash scripts/run_synthetic_g1_g5.sh
ALLOW_UNRESOLVED_DEBUG_OUTPUT=1 ALLOW_UNCERTIFIED_DEBUG_PLAN=1 ALLOW_UNCERTIFIED_DEBUG_AGG=1 SEEDS=0 LIMIT=10 bash scripts/run_synthetic_g1_g5.sh  # diagnostic only
INCLUDE_LIFTEDRT=0 bash scripts/run_synthetic_g1_g5.sh
INCLUDE_SWEEPRT=0 bash scripts/run_synthetic_g1_g5.sh
VALIDATE_SAMPLES=1 bash scripts/run_synthetic_g1_g5.sh
```


Additional hardening in this patched deliverable:

- Alacarte expected-density reports and optional realized-instance sampling validation now share a single global confidence ledger; the generator no longer spends a second full `delta` after the solver phase.
- Synthetic plans now ingest each `.anchorbox` sidecar `.meta.json` and propagate `alacarte_formal_density_certificate` into raw rows; uncertified synthetic datasets are refused by default both before execution and during aggregation.
- All four runners accept the same `--chunk-size` sampling policy and stream sample processing chunk-by-chunk, so memory-profile comparisons do not favor ANCHOR merely because it avoids materializing all `t` samples at once.
- ANCHOR sampler state owns its normalized dataset after `Build`, allowing runner input buffers to be released before profiled count/sample phases when membership validation is disabled.

## Documentation

- `docs/algorithms/anchor_implementation.md`: current AS/AC implementation notes
- `docs/algorithms/baselines.md`: LiftedRT and SweepRT summaries
- `docs/data_format.md`: `.anchorbox` binary format
- `docs/result_schema.md`: experiment output schema
- `docs/runbook.md`: operational runbook
- `docs/validation.md`: validation status for this cleaned deliverable

## License

No repository-wide open-source license is declared in this cleaned deliverable.

## Alignment notes in this version

This version tightens the implementation against the algorithm/data/setup documents:

- Synthetic generation now uses finite-coordinate `represented_expected` formal reports for finite dtypes, a dtype working universe, outward lower/upper projection, normalized clipped-normal volume multipliers, and endpoint-zero/full deterministic modes. Only formally certified `ok` outputs or deterministic endpoints are written by default; unresolved certificates return failure diagnostics unless explicit debug output is requested.
- Real-data builders follow the setup protocols: CMAB uses function-class × 10 km tile stratified hash splitting; GeoLife uses user-hash alternating split plus temporal-spatial stratified 500k selection; COCO emits three hash image shards and per-image hash-balanced 5000/5000 proposal splits. Real-data plan rows require `.meta.json` sidecars by default and propagate CRS/projection, split/shard, source-fingerprint, subset, and interval-semantics provenance into raw rows.
- Plans include stable `run_group_id` values, the G2 `t=10^7` setting, Setup's 900-second default timeout, and COCO `coco_hash_shard_0/1/2` workloads.
- `sjs_exp.execution.runner` supports `measurement_mode="time"` and `measurement_mode="memory"`; `scripts/run_dual_mode.sh` executes the Setup-style dual-run protocol, records RSS-sampling diagnostics plus OS max-RSS where available, and aggregates timing and memory separately. Use `--overwrite` or `OVERWRITE_RAW=1` when rerunning a plan into an existing raw JSONL file.
- Small-scale hash-bucket uniformity sanity checks are wired through `scripts/run_uniformity_sanity.sh` and the smoke/validation workflow. They supplement membership validation; they do not replace the exact IID correctness proofs.
