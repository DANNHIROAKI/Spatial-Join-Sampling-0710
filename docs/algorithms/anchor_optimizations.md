# ANCHOR implementation notes

This file is kept as a compatibility pointer for older documentation links.
The active implementation is described in `docs/algorithms/anchor_implementation.md`.

The current main-experiment code is the unified-simple-correctness-first implementation: AS and
AC share the same normalization, key cache, lower-key sort, canonical child
decomposition, terminal atom/count logic, and exact integer sampling primitives.
