# ANCHOR unified-simple-correctness-first implementation

This repository uses one shared ANCHOR core for both production variants:

- `AS` / ANCHOR-Streaming
- `AC` / ANCHOR-Compiled

The two variants intentionally share the same mechanics:

| Shared component | Role |
|---|---|
| dataset normalization | validates storage, owns a normalized copy after `Build`, and filters degenerate boxes when present |
| key cache | stores lower/upper endpoints by relation and dimension |
| lower-key sort | uses ordinary `std::sort` by `(lower endpoint, ref)` |
| canonical child decomposition | applies the same anchor ownership rule and dyadic canonical cover in AS and AC |
| terminal atom/count logic | uses the same one-dimensional terminal ownership rule in AS and AC |
| exact integer sampling | uses integer alias tables and integer bounded RNG, not floating-point probability tables |

The variants differ only in what they retain after evaluating the decomposition.

## AS

AS does not persist a recursive tree or a global terminal-atom cache. `Count`
recursively evaluates the shared decomposition and keeps only the scalar exact
count `W`. `Sample` recomputes node weights on demand, draws exact multinomial
quotas over positive-weight children, recursively samples positive-quota
children, and shuffles the local output block.

At terminal suffixes, AS builds a temporary local terminal-atom cache, draws the
requested local samples, and discards the cache.

## AC

AC evaluates the same shared decomposition once during `Count`, appends all
positive terminal atoms to a persistent cache, and builds one global exact
integer weighted index over those atoms. `Sample` then repeatedly draws an atom
and a terminal-local offset from this compiled cache.

## Deliberately removed from the main implementation

The unified-simple-correctness-first implementation does not contain the previous AC-specific
engineering paths: dimension-specialized 2D root scan, packed-float radix sort,
root/penultimate shard parallelism, delayed/compact terminal-pool materialization,
singleton/one-sided terminal fast paths, direct singleton opposite references,
blocked alias sampling, or manually hoisted sample hot loops.

These removals make AS and AC easier to audit and to describe in the paper:

> Both implementations use the same ANCHOR decomposition. AS evaluates the
decomposition on demand, whereas AC materializes the terminal atoms once and
reuses them for sampling.

## Complexity and paper-claim boundary

This codebase is intentionally a correctness-first *unified-simple-correctness-first* ANCHOR
implementation.  It matches the paper algorithm's ownership rule, canonical
child partition, recursive count, terminal-atom sampling, and AS/AC probability
semantics, but it does **not** implement the RouteTree batched local-view
construction used in the manuscript to prove the strongest preprocessing/work
bounds.

Concretely, each recursive block constructs the local child views it needs with
ordinary local sorting/materialization.  This is suitable for validation and for
an initial experimental harness, but any paper text or performance discussion
must not present this repository version as the asymptotically optimized
RouteTree implementation.  Result rows expose this explicitly through
`anchor_impl_profile="unified-simple-correctness-first"`.

## Current alignment additions

This patch also aligns the shared implementation with several manuscript-level contracts:

- Degenerate half-open boxes are deterministically filtered at input normalization, rather than being treated as valid objects.
- Dimension 1 is available for validation-oriented ANCHOR runner builds; the main experimental campaign still uses dimensions 2--5.
- Weighted integer alias construction checks that any caller-supplied known total exactly matches the sum of integer weights.
- Runner output keeps the implementation profile explicit, so downstream analysis cannot accidentally present `unified-simple-correctness-first` measurements as RouteTree-optimized AS/AC measurements.
- Runner sample processing is chunked through the same `--chunk-size` policy used by the baselines, so memory-profile rows share one output-materialization convention.
- The sampler owns its normalized dataset after `Build`; official runner memory profiles release the input reader buffer before count/sample phases when membership validation is disabled.

These changes improve semantic alignment and guardrails without changing the deliberate RouteTree boundary above.


Runner rows also include `complexity_claim_profile="correct_iid_uniform_not_routetree_optimized"`. Any script that aggregates asymptotic RouteTree claims should either filter for a future RouteTree-optimized profile or explicitly label the current rows as correctness-first ANCHOR prototype measurements.
