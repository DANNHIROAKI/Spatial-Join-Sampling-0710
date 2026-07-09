# ANCHOR implementations

This directory contains the two ANCHOR implementations used by the experiment
repository:

| Family | Public algorithm | Dimensions |
|---|---|---:|
| ANCHOR-Streaming | `AS` | 2/3/4/5 |
| ANCHOR-Compiled | `AC` | 2/3/4/5 |

AS and AC are selected by `--family streaming` and `--family compiled`.

Both variants share the same implementation core: dataset normalization, endpoint
key cache, lower-key sorting, canonical child decomposition, terminal atom/count
logic, and exact integer sampling primitives. The variants differ only in what
is retained after decomposition:

- AS evaluates the decomposition on demand and does not persist a recursive tree
  or global terminal-atom cache.
- AC materializes all positive terminal atoms once and builds one global exact
  weighted index for sampling.

The main implementation intentionally omits the older AC-only micro-optimized
paths so that AS and AC remain simple, auditable, and easy to explain.
