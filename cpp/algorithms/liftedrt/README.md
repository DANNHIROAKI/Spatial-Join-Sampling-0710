# LiftedRT C++ Core Implementation

This package implements the Lifted Range-Tree IQS baseline for exact iid uniform sampling, with replacement, from the cross-collection intersection join of two sets of `d`-dimensional axis-aligned half-open boxes.

## What is included

- `include/liftedrt.hpp`: public API.
- `src/liftedrt.cpp`: static lifted range-tree IQS implementation.
- `tests/cpp/test_liftedrt.cpp` at repository root: self-contained tests against brute force on randomized small inputs and boundary cases.

## Algorithmic components

The implementation follows the LiftedRT structure:

1. Choose an index side (`S`, `R`, or `auto`). `auto` estimates the two symmetric orientation costs and chooses the lower-cost side.
2. Lift each indexed box into a `2d`-dimensional point `(L_1,...,L_d,U_1,...,U_d)`.
3. Build a static multi-level range tree that returns disjoint canonical blocks for strict ranges.
4. Count every query-side box degree exactly and sum `W`.
5. Batch sampling first draws all query-side boxes by degree, then groups equal query boxes and samples right/left partners from the range tree IQS cover.

For a query box `q` and indexed box `b`, the lifted range is

```text
L_j(b) < U_j(q) and U_j(b) > L_j(q),  for j = 1..d.
```

Strict inequalities are implemented directly with min/max subtree relations, so boundary touching under half-open semantics is not counted as overlap.

## Public runner

```bash
build/bin/liftedrt_runner \
  --dataset data/toy.anchorbox \
  --samples 1000 \
  --sample-seed 1 \
  --index-side auto \
  --validate-samples 1
```

The runner reports `liftedrt_index_side`, `liftedrt_index_size`, `liftedrt_query_size`, `liftedrt_nonzero_query_objects`, and `liftedrt_distinct_query_objects` in addition to the common result fields.
