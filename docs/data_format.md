# Data format

All algorithms consume the same `.anchorbox` file.

The format is little-endian.  Python writers explicitly emit `<f4` payloads;
the current C++ readers assert a little-endian host at compile time.

| Field | Type | Meaning |
|---|---:|---|
| magic | 8 bytes | `ANCHOR1\0` |
| dim | uint32 | dimension `d` |
| nR | uint64 | number of R boxes |
| nS | uint64 | number of S boxes |
| payload | float32 | R then S, each row `[lo_0..lo_{d-1}, hi_0..hi_{d-1}]` |

All boxes are interpreted as half-open intervals, and intersection is strict overlap in every dimension.

The default Python writer rejects degenerate rows (`lo >= hi` in any dimension).  A builder that intentionally accepts raw upstream rows may call `write_anchorbox(..., degenerate_policy="filter")`; in that mode the header counts describe the filtered payload, and the builder must record original counts plus filtered counts in the sidecar metadata.  The C++ runner-side reader also filters degenerate half-open boxes before algorithm preprocessing and reports `filtered_degenerate_R/S`.

For real integer or large-coordinate data, preprocessors use endpoint rank compression by default. This preserves equality and strict ordering of endpoints, so it preserves the half-open strict-overlap predicate. Rank-compressed datasets should be described in the `.meta.json` as comparison-preserving coordinates rather than native physical coordinates.

Readers are strict about physical file length: after the header counts are interpreted, the file must contain exactly `nR+nS` rows of `2*d` little-endian float32 coordinates. Extra trailing bytes are treated as corruption rather than ignored.
