# Patch notes: repository-alignment implementation pass

This repository version applies the review fixes needed before full-scale experimental runs. The changes focus on aligning implementation behavior with the Alacarte, ANCHOR, data, and experiment Setup documents while keeping the codebase auditable.




## Version9 semantic-hardening updates

- Fixed the blocking official uniformity wrapper. `scripts/run_uniformity_validation.sh` now calls `sjs_exp.validation.uniformity` with the correct `--fail-pvalue-below`, `--max-invalid-pairs`, and `--min-samples` CLI, and the runbook/validation docs use the same official interface.
- Added regression tests for the uniformity shell wrapper, official single-bucket uniformity handling, semantic fixture coverage, ANCHOR chunk-seed provenance, and Alacarte boundary target clipping.
- Added `--validate-count-checksum` to LiftedRT, SweepRT, AS, and AC runners. The option computes an exact brute-force join checksum on small validation fixtures so the semantic matrix can verify both `W` and identity-level pair coverage against `brute_force_join`.
- Corrected ANCHOR runner provenance: chunked sampling now reports `single_continuous_anchor_rng_stream_across_chunks`, matching the actual continuous RNG stream used by AS/AC.
- Added the official semantic/uniformity matrix: hand-built fixtures cover half-open boundary touches, equal lower endpoints, duplicates, degenerate boxes, empty/full joins, d=1/2/3/5, and high tie density; every LiftedRT/SweepRT/AS/AC runner is checked against brute-force `W`, brute-force join checksum, sample membership, and small-instance uniformity where applicable.
- Promoted uniformity validation from optional debug tooling to a formal gate through `scripts/run_semantic_matrix.sh`, `scripts/run_uniformity_matrix.sh`, and the corrected `scripts/run_uniformity_validation.sh`.
- Hardened Alacarte coverage solving near density-domain boundaries by clipping target intervals to `[0, alpha_max]` and using one-sided boundary search modes when a certified lower or upper bracket side is mathematically unavailable.
- Split validation entrypoints into `smoke_fast`, `smoke_strict`, and `preflight_full`, so quick correctness checks, strict synthetic certificates, and full official preflight are no longer conflated.
- Updated provenance documentation from the older Version8 label to the uploaded Version9 semantic-hardening archive.

## Earlier Version8 correctness-hardening updates

- Fixed aggregation identity semantics for exact join-size consistency checks. Real-data repeats now share the same immutable join-instance key, while distinct synthetic data seeds remain distinct; mismatches across algorithms, sample counts, timing/memory modes, or real repeats are written to `.count_mismatch.*` and excluded by default.
- Added an explicit ANCHOR implementation-profile aggregation guard. Official aggregation rejects OK ANCHOR rows that do not carry `anchor_impl_profile="unified-simple-correctness-first"` and `complexity_claim_profile="correct_iid_uniform_not_routetree_optimized"`, preventing performance tables from silently mixing implementation profiles.
- Promoted real-workload sidecar provenance into planning and raw rows. The planner now requires `.meta.json` sidecars for official real-data plans by default and propagates CRS/projection, split, source-fingerprint, subset, interval-semantics, and coordinate-transform metadata into plan rows.
- Hardened `.anchorbox` readers in Python and C++ to reject trailing bytes, and switched pair checksums to mix both 64-bit object ids rather than packing ids into a 32-bit-pair surrogate.
- Hardened public runner/validator CLIs to reject unknown options, and made zero-range RNG calls fail fast instead of returning a dummy value.
- Added memory-only aggregation support, official small-scale uniformity validation wiring, and regression tests for real-repeat W consistency, synthetic seed separation, ANCHOR profile enforcement, strict binary readers, and CLI hardening.
- Documented low-resource build commands and optional real-data dependencies, and kept the RouteTree optimization boundary explicit throughout result/provenance documentation.

## Earlier Version7 hardening updates

- Fixed Alacarte confidence accounting for `realized_validation="sample"`: expected reports and realized-instance validation now share one global confidence ledger and spend the realized-validation pool through an anytime summable schedule.
- Added official synthetic-data gates at both planning and aggregation time. The planner reads each `.anchorbox` sidecar `.meta.json`, propagates `alacarte_formal_density_certificate`, and refuses non-certified datasets by default. The aggregator repeats this guard on raw rows unless `--allow-uncertified-synthetic` is supplied for diagnostics.
- Unified sample materialization across AS, AC, LiftedRT, and SweepRT. All runners accept `--chunk-size`, stream sample processing in chunks, and report `sample_chunk_size`, `sample_chunks`, and `sample_materialization_policy`.
- Hardened ANCHOR dataset ownership: sampler state owns its normalized dataset after `Build`, so runners can release input reader buffers before profiled count/sample phases when membership validation is disabled.
- Fixed `sjs_exp.execution.runner --help` by escaping the percent sign in the memory-cap help string.
- Made LiftedRT fixed-seed output independent of `unordered_map` iteration order by processing grouped query keys in sorted order.
- Cleaned stale/duplicated maintenance items: removed duplicate CMAB boundary diagnostics and duplicate test definitions, updated provenance/validation docs, and added regression tests for synthetic certification gates, runner chunk flags, aggregation rejection of uncertified synthetic rows, and Alacarte ledger spending.

## High-impact changes

- Alacarte now separates search proposals from formal semantic reports. Finite dtype outputs resolve to `represented_expected`; formal acceptance, direction decisions, represented-floor checks, and non-OK states come from represented reports rather than analytic tuning estimates.
- Alacarte no longer silently returns a certified-looking dataset when the expected-density certificate is unresolved. By default only `ok`, `endpoint_zero`, and `endpoint_full` return data; debug output must be explicitly enabled and is marked with `debug_generated_*` diagnostic status and `formal_density_certificate=false`.
- Alacarte now records confidence-ledger entries for expected reports and optional realized-instance sampling validation. It supports `realized_validation="sample"` and `realized_validation="exact"` paths.
- Synthetic data generation now fails fast and writes diagnostic metadata when Alacarte cannot produce a formally certified dataset, unless explicit debug unresolved output is requested.
- Common C++ `.anchorbox` reading now deterministically filters degenerate half-open boxes for all algorithms, aligning LiftedRT and SweepRT with ANCHOR's empty-box semantics.
- Exact integer alias construction now validates that caller-provided known totals match the exact sum of integer weights, preventing silent bias if future callers misuse the API.
- ANCHOR runner dispatch now supports dimension 1 in addition to the main experiment dimensions, and SweepRT runner dispatch now exposes the existing d=1 library support.
- Execution runner timeout/OOM reporting now overwrites empty runner errors with explicit status details and records an OS-level max-RSS diagnostic alongside RSS sampling where available.
- CMAB builder now rejects obviously non-metric CRS/unit metadata for meter-expansion workloads and records a boundary-touching diagnostic sample/exact estimate.
- GeoLife and COCO builders now expose upstream-preprocessing and optional score/image-size provenance more explicitly.
- The G1--G5 synthetic driver now reuses the package planner/generator entry points instead of maintaining a second hand-written experiment matrix.


## Earlier Version6 hardening updates

- Alacarte now records requested versus actual confidence methods, numeric guard metadata, and independent named R/S position streams for represented expected reports.
- The `real_expected` solver path now shrinks the numerical left endpoint when `C_min` is certified high, rather than converting that condition to a sample-budget failure.
- Endpoint handling supports explicit endpoint modes and an optional absolute tolerance while preserving exact default behavior.
- CMAB construction now refuses silent prefiltering by default; `--allow-prefilter` is reserved for explicit dry-run variants and is recorded in metadata.
- Aggregation now excludes `COUNT-MISMATCH` run groups by default and writes `.count_mismatch.*`, `.rejected.*`, and `.aggregation_rejected.*` diagnostic files.
- ANCHOR runner JSON now emits `anchor_impl_profile="unified-simple-correctness-first"` and `complexity_claim_profile="correct_iid_uniform_not_routetree_optimized"`.
- RSS-after-count is marked as the first observed sample-phase RSS after a count phase, and OS `ru_maxrss` is treated as diagnostic rather than a precise per-child peak.

## Earlier Version6.1 repository-hardening updates

- C++ ANCHOR library normalization now accepts raw finite boxes with degenerates, filters degenerate half-open boxes first, and validates the filtered dataset before building local references.
- `.anchorbox` writing supports an explicit `degenerate_policy="filter"` for builders that intentionally ingest raw upstream rows; the default remains strict rejection.
- Aggregation now distinguishes local time/memory `W` mismatches from cross-algorithm/repeat workload mismatches, excludes locally bad run groups before cross-workload checks, and writes `.count_mismatch.*`, `.rejected.*`, and `.aggregation_rejected.*` sidecars.
- Hash-bucket uniformity debugging now reports chi-square degrees of freedom and an optional p-value when SciPy is available.
- Build profiles are explicit: `fast` / `full` in `scripts/build_all.sh` and matching CMake presets. The fast preset builds ANCHOR runners and smoke tests through d=3; the full preset builds experiment dimensions d=1..5 and sets the ANCHOR smoke-test ceiling to d=5.

## Deliberate implementation boundary

The ANCHOR C++ implementation remains `unified-simple-correctness-first`. It preserves exact IID sampling semantics but is not yet the full RouteTree optimized AS/AC implementation from the algorithm manuscript. The docs and result rows keep this profile explicit through `anchor_impl_profile="unified-simple-correctness-first"`.

## Validation run in this patch pass

- Shell syntax check passed for `scripts/*.sh`.
- Python compile check passed for `python/` and `tests/`.
- Full Python test suite passed in this container after the patch: `52 passed, 1 skipped`. A targeted hardening subset was also run earlier and passed (`18 passed, 1 skipped`).
- Low-resource C++ runner/test build passed for `brute_force_join`, `liftedrt_runner`, `sweeprt_runner`, `anchor_runner_d1`, `anchor_runner_d2`, `anchor_runner_d3`, `test_sweeprt`, `test_liftedrt`, and `test_anchor_ac_as_smoke`.
- CTest passed in this container: `3/3` tests passed (`sweeprt_core`, `liftedrt_core`, `anchor_ac_as_smoke`).
- The fast semantic/uniformity matrix passed for d=1,2 with all four algorithms: 10 fixtures, 40 runner checks, zero failures, exact `W`/`join_checksum` agreement with brute force, zero membership failures, and official uniformity status OK on informative fixtures.
- `scripts/smoke_fast.sh` was started successfully and completed its build plus pytest subset; in this interactive container it reached the semantic-matrix phase after the allotted command timeout, so the semantic matrix was executed separately with the same build/profile parameters and passed as reported above.

The delivered ZIP excludes build products, caches, generated datasets, generated plans, and result files.
