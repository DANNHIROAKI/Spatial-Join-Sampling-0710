# SweepRT C++ Core Implementation

This package implements the pure two-pass SweepRT Count/Sample algorithm for iid uniform sampling, with replacement, from the cross-collection intersection join of two sets of `d`-dimensional axis-aligned half-open boxes.

## What is included

- `include/sweeprt.hpp`: public API.
- `src/sweeprt.cpp`: core implementation.
- `tests/cpp/test_sweeprt.cpp` at repository root: self-contained tests against brute force on small randomized inputs and boundary cases.

## Algorithmic components

The implementation follows the SweepRT structure:

1. Build START/END sweep events from `Rc ∪ Rbar`.
2. Sort events by sweep coordinate, then END-before-START, then object-id tie break. If raw ids are globally unique, the raw id is used; otherwise `(side, id)` is used as the total-order key, matching the note in the TeX draft.
3. Pass 1 is pure Count: replay the sweep, query the opposite-side active range tree at each START event, store the exact event-block weight, then insert the START box into its own tree.
4. Assign output positions independently according to event-block weights.
5. Pass 2 is pure Sample: replay the exact same event order, and call range-tree sampling only for events with assigned output positions.

The range-tree backend is a fixed-universe dynamic orthogonal range tree: all possible lifted points for one side are prebuilt, while active counts are updated by insert/delete during the sweep. The lifted point for a box `s` is

```text
p(s) = (L_2(s), ..., L_d(s), R_2(s), ..., R_d(s)).
```

A START box `q` queries the strict orthogonal range

```text
L_j(s) < R_j(q) and R_j(s) > L_j(q),  for j = 2..d.
```

For `d = 1`, the projected query is zero-dimensional, so the backend uses the entire opposite-side active set, as described in the draft.

## Public API

```cpp
#include "sweeprt.hpp"

std::vector<sweeprt::Box> c = {
    {1, {0.0, 0.0}, {2.0, 2.0}}
};
std::vector<sweeprt::Box> b = {
    {10, {1.0, 1.0}, {3.0, 3.0}}
};

sweeprt::SweepRT alg(c, b);
auto result = alg.sample(/*t=*/100, /*master_seed=*/12345);

// result.samples contains 100 iid samples when result.total_weight > 0.
// result.event_weights contains exact START-event weights.
// result.total_weight equals the exact join cardinality.
```

## Build and test

```bash
bash scripts/build_all.sh '2;3;4;5'
ctest --test-dir build --output-on-failure
```

The tests cover:

- simple positive joins,
- half-open boundary exclusion in both sweep and projected dimensions,
- equal START-coordinate tie-breaking,
- the `d = 1` degenerate case,
- empty joins and `t = 0`,
- reproducibility under the same seed,
- a loose uniformity smoke test,
- randomized comparisons against brute-force join enumeration.

## Notes

- Input boxes must satisfy `low[k] < high[k]` for every dimension.
- Ids must be unique within each side. Cross-side duplicate ids are accepted; the implementation uses `(side, id)` for event tie-breaking in that case.
- Coordinates may be infinite but not NaN.
- Counts use `uint64_t`; overflow while summing event weights is detected and reported.
