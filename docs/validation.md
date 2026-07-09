# Validation status

This repository is arranged around three formal pre-experiment gates: fast semantic smoke, strict certified smoke, and full preflight. Temporary build folders, scratch fixtures, sample TSVs, and result JSONs are intentionally excluded from the delivered ZIP.

Core checks:

```bash
bash -n scripts/*.sh
PYTHONPATH=python python -m compileall -q python tests
PYTHONPATH=python python -m pytest -q
ctest --test-dir build --output-on-failure
```

The official small-instance uniformity wrapper now calls `sjs_exp.validation.uniformity` with the correct official CLI:

```bash
bash scripts/run_uniformity_validation.sh \
  data/toy.anchorbox \
  results/checked/toy_samples.tsv \
  results/checked/toy_uniformity.json
```

It uses `--fail-pvalue-below`, `--max-invalid-pairs`, and `--min-samples`. Environment overrides are `UNIFORMITY_FAIL_PVALUE_BELOW`, `UNIFORMITY_MAX_INVALID_PAIRS`, `UNIFORMITY_MIN_SAMPLES`, and `UNIFORMITY_BUCKETS`.

Formal semantic and uniformity gates:

```bash
bash scripts/run_semantic_matrix.sh build
bash scripts/run_uniformity_matrix.sh build
```

`run_semantic_matrix.sh` materializes hand-built `.anchorbox` fixtures under `results/checked/semantic_matrix_work`, runs `brute_force_join`, then requires every LiftedRT/SweepRT/AS/AC row to match brute-force `W` and `join_checksum`, report zero membership failures, and pass the official uniformity gate whenever the fixture has a nontrivial expected bucket distribution.

Recommended entrypoints:

```bash
bash scripts/smoke_fast.sh       # quick build + pytest subset + semantic/uniformity fixtures
bash scripts/smoke_strict.sh     # strict certified synthetic smoke in addition to fast gates
bash scripts/preflight_full.sh   # full build, pytest, ctest, semantic matrix, uniformity matrix, strict synthetic certificate, dual-mode aggregate, profile guards
```

Known validation boundary: the ANCHOR implementation remains `unified-simple-correctness-first`; it validates exact IID sampling semantics, but it is not the RouteTree-optimized implementation used for the strongest asymptotic AS/AC complexity claims. Future RouteTree-optimized AS/AC should use a distinct profile string and be cross-validated against this reference implementation.
