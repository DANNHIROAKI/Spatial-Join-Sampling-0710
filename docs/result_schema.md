# Result schema

Raw runner output is newline-delimited JSON.  A row represents one planned algorithm/workload/sample-count/measurement-mode execution.  Timing and memory are intentionally produced by separate runs and joined only during aggregation.

## Required identity fields

Every raw row should contain:

- `experiment_id`, `dataset_type`, `dataset_id`
- `dataset_identity_key`: immutable identity of the exact join instance.  It must include the synthetic data seed for synthetic workloads and must exclude real-data repeat ids.
- `workload_identity_key`: human-readable workload identity used for diagnostics and tables.
- `repeat_identity_key`: process/sample repeat identity.  It must not be used to decide exact join-size equality.
- `run_group_id`, `measurement_mode`, `seed_or_repeat_id`
- `n_R`, `n_S`, `d`, `t`

The aggregator recomputes a `join_instance_key` from `dataset_identity_key` when present.  Successful rows with the same join-instance key must agree on the exact join size `W` across algorithms, requested sample counts, timing/memory rows, and real-data repeats.  Synthetic rows from different generated data seeds remain distinct join instances.

## Dataset metadata fields

Synthetic rows should include `N`, `alpha_target`, `shape_sigma`, `data_seed`, `synthetic_meta_path`, `synthetic_meta_sha256`, and Alacarte metadata copied from the dataset sidecar:

- `alacarte_status`
- `alacarte_output_mode`
- `alacarte_report_semantics`
- `alacarte_certificate_status`
- `alacarte_alpha_cert_interval`
- `alacarte_formal_density_certificate`

Real-data rows should include the real workload sidecar provenance whenever available:

- `real_meta_path`, `real_meta_present`, `real_meta_sha256`
- `real_dataset`, `level`, `subset_id`, `split_method`
- `crs_id`, `projection_unit`, `coordinate_transform_type`, `coordinate_transform_sha256`
- `source_fingerprint_sha256`, `selected_subset_hash_sha256`
- `stratification_id`, `image_shard_id`, `proposal_split_method`
- `real_interval_semantics`, `real_source`, `real_source_input`

Official real-data plans require a `.meta.json` sidecar by default.  Missing real metadata is a dry-run/debug condition and should not be used for final performance tables.

## Algorithm and implementation-profile fields

Rows should include `algorithm`, `method`, and `algorithm_family`.  ANCHOR rows must keep the implementation boundary explicit:

- `anchor_variant`: `streaming` or `compiled`
- `anchor_impl_profile`: currently `unified-simple-correctness-first`
- `complexity_claim_profile`: currently `correct_iid_uniform_not_routetree_optimized`

Aggregation rejects successful ANCHOR rows missing these expected profile values by default.  This prevents correctness-first AS/AC prototype results from being silently interpreted as RouteTree-optimized ANCHOR performance.

## Count, time, sample, and memory fields

Count fields:

- `W`, `alpha_realized`, `reports_exact_W`
- validation-only checksum fields when `--validate-count-checksum` is supplied: `count_checksum_checked`, `join_checksum`
- input-normalization diagnostics when available: `original_n_R`, `original_n_S`, `n_R_original`, `n_S_original`, `filtered_degenerate_R`, `filtered_degenerate_S`

`join_checksum` is intended for small semantic fixtures and exhaustive validation gates; it is not part of the main high-volume timing protocol because it requires enumerating the join.

Timing fields:

- `CountTime`, `SampleTime`, `E2ETime`

Sampling materialization fields:

- `sample_chunk_size`, `sample_chunks`, `sample_materialization_policy`
- official runners use `chunked_streaming_output_all_algorithms`

Memory-profile fields:

- `PeakRSS`, `CountPeakRSS`, `SamplePeakRSS`, `RSSAfterCount`
- `rss_sample_period_ms`, `rss_sample_count`, `memory_profile_quality`
- diagnostic operating-system peaks when available: `OSMaxRSS`, `ProcfsVmHWM`, `PeakRSS_source`, `RSSAfterCount_source`

## Status fields and aggregation sidecars

The canonical status values are `OK`, `EMPTY-JOIN`, `OOM`, `TO`, `COUNT-MISMATCH`, `MEMBERSHIP-MISMATCH`, `MEMORY-PROFILE-FAILED`, and `ERROR`.

Aggregation writes the main aggregate plus diagnostic sidecars:

- `.status.*`: counts by status and measurement mode
- `.count_mismatch.*`: exact-`W` disagreements
- `.anchor_profile.*`: ANCHOR implementation-profile audit
- `.rejected.*` and `.aggregation_rejected.*`: rows excluded from official aggregates

By default, aggregation hard-drops count/membership mismatches, uncertified synthetic rows, and ANCHOR rows with missing/unexpected implementation profile.  Override flags exist only for diagnostics: `--allow-count-mismatch`, `--allow-uncertified-synthetic`, and `--allow-anchor-profile-mismatch`.
