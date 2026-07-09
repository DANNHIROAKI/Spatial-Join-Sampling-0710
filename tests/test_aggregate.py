from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from sjs_exp.analysis.aggregate import main as aggregate_main


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_aggregate_excludes_count_mismatch_groups_by_default(tmp_path: Path):
    raw = tmp_path / "raw.jsonl"
    rows = [
        {"experiment_id": "x", "dataset_id": "d", "dataset_type": "synthetic", "alacarte_formal_density_certificate": True, "algorithm": "A", "run_group_id": "bad", "measurement_mode": "time", "status": "OK", "W": 10, "E2ETime": 1.0, "CountTime": 0.6, "SampleTime": 0.4, "alpha_realized": 1.0, "d": 2, "t": 5},
        {"experiment_id": "x", "dataset_id": "d", "dataset_type": "synthetic", "alacarte_formal_density_certificate": True, "algorithm": "A", "run_group_id": "bad", "measurement_mode": "memory", "status": "OK", "W": 11, "PeakRSS": 100, "d": 2, "t": 5},
        {"experiment_id": "x", "dataset_id": "d", "dataset_type": "synthetic", "alacarte_formal_density_certificate": True, "algorithm": "B", "run_group_id": "good", "measurement_mode": "time", "status": "OK", "W": 10, "E2ETime": 2.0, "CountTime": 1.0, "SampleTime": 1.0, "alpha_realized": 1.0, "d": 2, "t": 5},
        {"experiment_id": "x", "dataset_id": "d", "dataset_type": "synthetic", "alacarte_formal_density_certificate": True, "algorithm": "B", "run_group_id": "good", "measurement_mode": "memory", "status": "OK", "W": 10, "PeakRSS": 200, "d": 2, "t": 5},
    ]
    _write_jsonl(raw, rows)
    out = tmp_path / "agg.csv"
    assert aggregate_main(["--raw", str(raw), "--out", str(out)]) == 0
    agg = pd.read_csv(out)
    assert set(agg["algorithm"]) == {"B"}
    mismatch = pd.read_csv(tmp_path / "agg.count_mismatch.csv")
    assert mismatch.loc[0, "run_group_id"] == "bad"
    assert bool(mismatch.loc[0, "excluded_from_aggregation"]) is True
