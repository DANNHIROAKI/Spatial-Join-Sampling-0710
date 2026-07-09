from __future__ import annotations

"""Algorithm registry for the AS/AC + baseline experiment repository.

The public experiment plan exposes LiftedRT, SweepRT, and the two ANCHOR
variants for every supported dimension d in {2,3,4,5}. AS and AC each have one
implementation selected solely by ``anchor_family``; there is no path registry,
path forcing, disabled-variant table, prefix-cache option, or adaptive selector.
"""


def _anchor_row(d: int, family: str) -> dict:
    if d not in {2, 3, 4, 5}:
        raise ValueError(f"unsupported ANCHOR dimension: d={d}")
    if family == "streaming":
        algorithm = "AS"
        implementation = "ANCHOR-Streaming"
    elif family == "compiled":
        algorithm = "AC"
        implementation = "ANCHOR-Compiled"
    else:
        raise ValueError(f"unsupported ANCHOR family: {family!r}")
    return {
        "method": "ANCHOR",
        "algorithm": algorithm,
        "algorithm_family": algorithm,
        "anchor_family": family,
        "anchor_implementation": implementation,
        "anchor_impl_profile": "unified-simple-correctness-first",
        "complexity_claim_profile": "correct_iid_uniform_not_routetree_optimized",
    }


def algorithms_for_dimension(
    d: int,
    *,
    include_liftedrt: bool = True,
    include_sweeprt: bool = True,
) -> list[dict]:
    """Return the main-experiment algorithm registry for dimension ``d``."""
    if d not in {2, 3, 4, 5}:
        raise ValueError("main experiments support dimensions 2, 3, 4, and 5")

    out: list[dict] = []
    if include_liftedrt:
        out.append({
            "method": "LiftedRT",
            "algorithm": "LiftedRT",
            "algorithm_family": "LiftedRT",
            "liftedrt_index_side": "auto",
        })
    if include_sweeprt:
        out.append({
            "method": "SweepRT",
            "algorithm": "SweepRT",
            "algorithm_family": "SweepRT",
        })

    out.append(_anchor_row(d, "streaming"))
    out.append(_anchor_row(d, "compiled"))
    return out
