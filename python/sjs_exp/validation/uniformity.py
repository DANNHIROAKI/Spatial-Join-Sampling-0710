from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .uniformity_debug import (
    chi_square_pvalue,
    chi_square_stat,
    materialized_join_bucket_counts,
    sampled_bucket_counts,
)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=(
            "Official small-instance hash-bucket sampling sanity check. It materializes the exact join, "
            "maps join pairs into deterministic buckets, and compares runner --sample-output rows with "
            "the induced multinomial bucket distribution. This is a CI guardrail, not a replacement for "
            "the mathematical IID proof."
        )
    )
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--samples-file", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None, help="optional JSON output path")
    p.add_argument("--buckets", type=int, default=64)
    p.add_argument("--fail-pvalue-below", type=float, default=1e-8)
    p.add_argument("--max-invalid-pairs", type=int, default=0)
    p.add_argument("--min-samples", type=int, default=100)
    args = p.parse_args(argv)
    if args.buckets <= 0:
        raise ValueError("--buckets must be positive")
    if args.fail_pvalue_below <= 0 or args.fail_pvalue_below >= 1:
        raise ValueError("--fail-pvalue-below must be in (0,1)")

    W, expected_join, valid_pairs = materialized_join_bucket_counts(args.dataset, args.buckets, keep_pairs=True)
    t, observed, invalid = sampled_bucket_counts(args.samples_file, args.buckets, valid_pairs=valid_pairs)
    expected_sample = (expected_join.astype(np.float64) * (float(t) / float(W))) if W else np.zeros_like(expected_join, dtype=np.float64)
    chi2 = chi_square_stat(observed.astype(np.float64), expected_sample)
    p_value, dfree = chi_square_pvalue(chi2, expected_sample)

    status = "OK"
    reasons: list[str] = []
    if W <= 0:
        status = "FAIL"
        reasons.append("empty_join")
    if t < args.min_samples:
        status = "FAIL"
        reasons.append("too_few_samples")
    if invalid > args.max_invalid_pairs:
        status = "FAIL"
        reasons.append("invalid_sample_pairs")
    nonempty_expected = int((expected_join > 0).sum())
    if p_value is None:
        if nonempty_expected <= 1 and invalid <= args.max_invalid_pairs and t >= args.min_samples and W > 0:
            reasons.append("degenerate_single_bucket_distribution")
        else:
            status = "FAIL"
            reasons.append("pvalue_unavailable_install_scipy")
    elif p_value < args.fail_pvalue_below:
        status = "FAIL"
        reasons.append("chi_square_low_pvalue")

    out = {
        "status": status,
        "reasons": reasons,
        "dataset": str(args.dataset),
        "samples_file": str(args.samples_file),
        "W": int(W),
        "samples_observed": int(t),
        "buckets": int(args.buckets),
        "invalid_sample_pairs": int(invalid),
        "chi_square_stat": float(chi2),
        "chi_square_df": int(dfree),
        "chi_square_pvalue": p_value,
        "fail_pvalue_below": float(args.fail_pvalue_below),
        "nonempty_expected_buckets": nonempty_expected,
        "expected_join_bucket_min": int(expected_join.min()) if expected_join.size else 0,
        "expected_join_bucket_max": int(expected_join.max()) if expected_join.size else 0,
        "observed_bucket_min": int(observed.min()) if observed.size else 0,
        "observed_bucket_max": int(observed.max()) if observed.size else 0,
        "note": "small-instance CI sanity check only; exact proofs/count validation remain authoritative",
    }
    payload = json.dumps(out, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload + "\n", encoding="utf-8")
    print(payload)
    return 0 if status == "OK" else 2


if __name__ == "__main__":
    raise SystemExit(main())
