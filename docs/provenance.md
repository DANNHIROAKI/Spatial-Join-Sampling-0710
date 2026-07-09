# Provenance

This archive is the Version9 semantic-hardening implementation repository prepared from the uploaded `Version9.zip` artifact.

Important implementation profile:

- C++ samplers: correctness-first implementations of LiftedRT, SweepRT, AS, and AC with half-open strict-overlap semantics.
- ANCHOR profile: `unified-simple-correctness-first`; exact IID sampling semantics are preserved, but RouteTree optimization is not claimed.
- ANCHOR sampling metadata: AS/AC now report `single_continuous_anchor_rng_stream_across_chunks`; chunking changes buffering and sample-output flushing, not the RNG stream.
- Synthetic generator: Alacarte-compatible finite-dtype generator with represented-output reporting, endpoint modes, feasible-domain target clipping, and one-sided boundary search near zero or alpha_max.
- Confidence accounting: expected-density certificates and optional realized-instance sampling validation share one global `delta` ledger.
- Experiment protocol: plans and raw-result schema follow the Setup time/memory dual-run protocol; timing rows and memory-profile rows are aggregated separately.
- Synthetic result guard: official synthetic planning requires a certified `.meta.json` sidecar, and aggregation rejects synthetic raw rows without `alacarte_formal_density_certificate=true` unless explicitly overridden for diagnostics.
- Sampling materialization policy: all four runners accept `--chunk-size` and stream sample processing in chunks, giving a common output-buffer policy for memory profiling.
- Semantic audit policy: small hand-built fixtures cover half-open boundary touches, equal lower endpoints, duplicates, degenerate boxes, empty/full joins, d=1/2/3/5, and high tie density. The semantic matrix compares every runner to brute-force exact `W` and join checksum.
- Uniformity gate: official small-instance hash-bucket multinomial checks run for LiftedRT, SweepRT, AS, and AC on statistically informative semantic fixtures.
- Real-data builders: deterministic split/provenance metadata are emitted for CMAB, GeoLife, and COCO workloads.

Generated build folders, pytest caches, bytecode caches, temporary smoke data, raw results, generated plans, and validation scratch outputs are intentionally excluded from the delivered ZIP.

Hash and seed derivation are fixed to deterministic byte encodings: planning seeds use BLAKE2b-64 over length-prefixed canonical JSON payloads; real-data builders use deterministic BLAKE2b/SHA-256 helpers in `python/sjs_exp/data/real_common.py`, with namespace salts recorded in dataset metadata.
