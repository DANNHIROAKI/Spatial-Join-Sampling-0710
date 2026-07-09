from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def dataset_identity_key(row: dict[str, Any]) -> tuple:
    """Materialized dataset identity for exact-W consistency checks.

    W is independent of algorithm, sample count t, measurement mode, process
    repeat, and sample seed.  Prefer dataset_path so real-data repeats and
    t-sweeps are checked together while distinct synthetic data seeds remain
    separate through their distinct artifact paths.
    """
    if row.get("dataset_path"):
        return ("dataset_path", row.get("dataset_path"))
    return (
        row.get("dataset_type"),
        row.get("dataset_id"),
        row.get("d"),
        row.get("n_R"),
        row.get("n_S"),
        row.get("N"),
        row.get("alpha_target"),
        row.get("shape_sigma"),
        row.get("data_seed"),
        row.get("real_dataset"),
        row.get("level"),
        row.get("subset_id"),
        row.get("real_meta_sha256"),
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Mark COUNT-MISMATCH groups without materializing joins.")
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)
    rows = [json.loads(line) for line in args.raw.read_text(encoding="utf-8").splitlines() if line.strip()]
    groups = defaultdict(list)
    for r in rows:
        groups[dataset_identity_key(r)].append(r)
    checked = []
    for _, rs in groups.items():
        ok = [r for r in rs if r.get("status") in {"OK", "EMPTY-JOIN"} and r.get("W") is not None]
        counts = {int(r["W"]) for r in ok}
        mismatch = len(counts) > 1
        for r in rs:
            rr = dict(r)
            rr["status_final"] = "COUNT-MISMATCH" if mismatch and r.get("status") in {"OK", "EMPTY-JOIN"} else r.get("status")
            rr["scalable_validation_key_policy"] = "dataset_path_if_available_else_dataset_descriptors_excluding_t_repeat_and_sample_seed"
            checked.append(rr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for r in checked:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    print(f"wrote {len(checked)} checked rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
