from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import numpy as np
try:
    from scipy.stats import chi2 as chi2_dist  # type: ignore
except Exception:  # pragma: no cover - scipy is optional for this debug tool
    chi2_dist = None

from sjs_exp.data.box_binary import read_anchorbox

MASK64 = (1 << 64) - 1


def _mix64(x: int) -> int:
    x &= MASK64
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & MASK64
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & MASK64
    x ^= x >> 31
    return x & MASK64


def pair_bucket(i: int, j: int, buckets: int) -> int:
    # Stable across Python processes; do not use Python's salted hash().
    # Mix both full integer ids, matching the C++ diagnostic checksum policy.
    a = _mix64(int(i) ^ 0x243F6A8885A308D3)
    b = _mix64(int(j) ^ 0x13198A2E03707344)
    return int(_mix64(a ^ (b + 0x9E3779B97F4A7C15 + ((a << 6) & MASK64) + (a >> 2))) % buckets)


def materialized_join_bucket_counts(dataset: Path, buckets: int, *, keep_pairs: bool = False) -> tuple[int, np.ndarray, set[tuple[int, int]] | None]:
    ds = read_anchorbox(dataset)
    d = ds.d
    counts = np.zeros(buckets, dtype=np.int64)
    pairs: set[tuple[int, int]] | None = set() if keep_pairs else None
    W = 0
    slo, shi = ds.S[:, :d], ds.S[:, d:]
    for i, r in enumerate(ds.R):
        rlo, rhi = r[:d], r[d:]
        mask = np.all((rlo < shi) & (slo < rhi), axis=1)
        js = np.nonzero(mask)[0]
        for j in js:
            jj = int(j)
            counts[pair_bucket(i, jj, buckets)] += 1
            if pairs is not None:
                pairs.add((int(i), jj))
        W += int(js.size)
    return W, counts, pairs


def read_sample_pairs(path: Path) -> Iterable[tuple[int, int]]:
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            parts = line.replace(",", "\t").split()
            if len(parts) < 2:
                raise ValueError(f"bad sample pair line {line_no} in {path}: {line!r}")
            yield int(parts[0]), int(parts[1])


def sampled_bucket_counts(path: Path, buckets: int, *, valid_pairs: set[tuple[int, int]] | None = None) -> tuple[int, np.ndarray, int]:
    counts = np.zeros(buckets, dtype=np.int64)
    t = 0
    invalid = 0
    for i, j in read_sample_pairs(path):
        if valid_pairs is not None and (i, j) not in valid_pairs:
            invalid += 1
        counts[pair_bucket(i, j, buckets)] += 1
        t += 1
    return t, counts, invalid


def chi_square_stat(observed: np.ndarray, expected: np.ndarray) -> float:
    mask = expected > 0
    if not np.any(mask):
        return 0.0
    return float((((observed[mask] - expected[mask]) ** 2) / expected[mask]).sum())


def chi_square_pvalue(stat: float, expected: np.ndarray) -> tuple[float | None, int]:
    df = int(np.count_nonzero(expected > 0) - 1)
    if df <= 0 or chi2_dist is None:
        return None, max(0, df)
    return float(chi2_dist.sf(float(stat), df)), df


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=(
            "Small-instance hash-bucket uniformity sanity check. Materializes the join, "
            "then compares a runner --sample-output TSV against the expected bucket "
            "distribution induced by uniform sampling over join pairs. This is a regression "
            "guard for implementation bias; the mathematical IID proofs remain authoritative."
        )
    )
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--samples-file", type=Path, default=None, help="TSV emitted by runner --sample-output")
    p.add_argument("--buckets", type=int, default=1024)
    p.add_argument("--pvalue-threshold", type=float, default=1e-8)
    p.add_argument("--fail-on-warning", action="store_true", help="exit non-zero on invalid pairs or low p-value")
    p.add_argument("--out", type=Path, default=None, help="optional JSON output path")
    args = p.parse_args(argv)
    if args.buckets <= 0:
        raise ValueError("--buckets must be positive")

    W, expected_join, valid_pairs = materialized_join_bucket_counts(args.dataset, args.buckets, keep_pairs=args.samples_file is not None)
    out: dict[str, object] = {
        "dataset": str(args.dataset),
        "W": int(W),
        "buckets": int(args.buckets),
        "expected_join_bucket_min": int(expected_join.min()) if expected_join.size else 0,
        "expected_join_bucket_max": int(expected_join.max()) if expected_join.size else 0,
    }

    if args.samples_file is not None:
        t, observed, invalid = sampled_bucket_counts(args.samples_file, args.buckets, valid_pairs=valid_pairs)
        expected_sample = (expected_join.astype(np.float64) * (float(t) / float(W))) if W else np.zeros_like(expected_join, dtype=np.float64)
        chi2 = chi_square_stat(observed.astype(np.float64), expected_sample)
        p_value, dfree = chi_square_pvalue(chi2, expected_sample)
        if invalid:
            status = "invalid_pairs"
        elif p_value is not None and p_value < float(args.pvalue_threshold):
            status = "low_pvalue_warning"
        elif p_value is None:
            status = "ok_without_scipy_pvalue"
        else:
            status = "ok_sanity"
        out.update({
            "samples_file": str(args.samples_file),
            "samples_observed": int(t),
            "observed_bucket_min": int(observed.min()) if observed.size else 0,
            "observed_bucket_max": int(observed.max()) if observed.size else 0,
            "invalid_sample_pairs": int(invalid),
            "chi_square_stat": chi2,
            "chi_square_df": int(dfree),
            "chi_square_pvalue": p_value,
            "pvalue_threshold": float(args.pvalue_threshold),
            "uniformity_status": status,
            "uniformity_debug_status": status,  # backward-compatible field name
            "nonempty_expected_buckets": int((expected_join > 0).sum()),
            "note": "small-instance regression sanity only; proofs/count validation remain authoritative correctness evidence",
        })
    else:
        out["uniformity_status"] = "materialized_join_only"
        out["note"] = "no --samples-file supplied; reported only materialized join bucket distribution"

    text = json.dumps(out, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    if args.fail_on_warning and out.get("uniformity_status") in {"invalid_pairs", "low_pvalue_warning"}:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
