# Baseline algorithms

## LiftedRT

`LiftedRT` is a static lifted range-tree IQS baseline. It lifts every box on the indexed side into a `2d`-dimensional point `(L_1,...,L_d,U_1,...,U_d)`. A query-side box induces the strict orthogonal range

```text
L_j(index) < U_j(query) and U_j(index) > L_j(query),  j = 1..d.
```

The preprocessing phase builds the static range tree, computes every query-side degree exactly, sums `W`, and builds the outer exact integer prefix sampler. The query phase draws all query-side objects by degree, groups equal query objects, and invokes range-tree independent query sampling once per selected query object. Group keys are processed in sorted order so fixed-seed output is not dependent on `unordered_map` iteration order. The runner records the selected index side (`liftedrt_index_side`) and the number of distinct sampled query objects (`liftedrt_distinct_query_objects`).

## SweepRT

`SweepRT` is the two-pass sweep / dynamic range-tree sampler. The first sweep computes START-event block weights. The second sweep replays the same event order and samples only from event blocks that received quota. The half-open event order places END before START at the same coordinate so boundary touching is not counted as overlap.

Both baseline runners implement the same chunked sample-processing policy as the ANCHOR runners. The `--chunk-size` flag controls the largest materialized output block, while checksums, optional sample files, and membership validation are streamed across chunks. This keeps memory-profile comparisons from being dominated by one algorithm materializing all `t` output pairs while another streams them.
