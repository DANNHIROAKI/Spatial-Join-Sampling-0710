from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from sjs_exp.analysis.aggregate import main as aggregate_main


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")


def test_aggregate_hard_drops_time_memory_count_mismatch(tmp_path: Path):
    raw = tmp_path / "raw.jsonl"
    out = tmp_path / "agg.csv"
    base = {
        "experiment_id": "smoke", "dataset_type": "synthetic", "dataset_id": "D", "N": 10,
        "alacarte_formal_density_certificate": True,
        "d": 2, "t": 5, "alpha_target": 1.0, "shape_sigma": 0.0,
        "algorithm": "LiftedRT", "run_group_id": "rg_bad", "status": "OK",
        "E2ETime": 1.0, "CountTime": 0.7, "SampleTime": 0.3, "alpha_realized": 1.0,
    }
    rows = [
        {**base, "measurement_mode": "time", "W": 10},
        {**base, "measurement_mode": "memory", "W": 11, "PeakRSS": 100},
    ]
    _write_jsonl(raw, rows)
    aggregate_main(["--raw", str(raw), "--out", str(out)])
    agg = pd.read_csv(out)
    mismatch = pd.read_csv(out.with_suffix(".count_mismatch.csv"))
    rejected = pd.read_csv(out.with_suffix(".rejected.csv"))
    assert agg.empty
    assert not mismatch.empty
    assert set(rejected["run_group_id"]) == {"rg_bad"}


def test_aggregate_hard_drops_cross_algorithm_count_mismatch(tmp_path: Path):
    raw = tmp_path / "raw.jsonl"
    out = tmp_path / "agg.csv"
    common = {
        "experiment_id": "smoke", "dataset_type": "synthetic", "dataset_id": "D", "N": 10,
        "alacarte_formal_density_certificate": True,
        "d": 2, "t": 5, "alpha_target": 1.0, "shape_sigma": 0.0,
        "measurement_mode": "time", "status": "OK", "E2ETime": 1.0,
        "CountTime": 0.7, "SampleTime": 0.3, "alpha_realized": 1.0, "data_seed": 0,
        "seed_or_repeat_id": 0,
    }
    rows = [
        {**common, "algorithm": "LiftedRT", "run_group_id": "rg_l", "W": 10},
        {**common, "algorithm": "SweepRT", "run_group_id": "rg_s", "W": 12},
    ]
    _write_jsonl(raw, rows)
    aggregate_main(["--raw", str(raw), "--out", str(out)])
    agg = pd.read_csv(out)
    mismatch = pd.read_csv(out.with_suffix(".count_mismatch.csv"))
    assert agg.empty
    assert "join_instance_cross_algorithm_t_or_repeat" in set(mismatch["scope"])


def test_aggregate_excludes_uncertified_synthetic_by_default(tmp_path: Path):
    raw = tmp_path / "raw.jsonl"
    out = tmp_path / "agg.csv"
    rows = [
        {
            "experiment_id": "smoke", "dataset_type": "synthetic", "dataset_id": "D", "N": 10,
            "d": 2, "t": 5, "alpha_target": 1.0, "shape_sigma": 0.0,
            "algorithm": "AS", "run_group_id": "rg_uncert", "measurement_mode": "time",
            "status": "OK", "W": 10, "E2ETime": 1.0, "CountTime": 0.7,
            "SampleTime": 0.3, "alpha_realized": 1.0,
            "alacarte_formal_density_certificate": False,
        }
    ]
    _write_jsonl(raw, rows)
    aggregate_main(["--raw", str(raw), "--out", str(out)])
    agg = pd.read_csv(out)
    rejected = pd.read_csv(out.with_suffix(".rejected.csv"))
    assert agg.empty
    assert set(rejected["aggregation_excluded_reason"]) == {"uncertified_synthetic_alacarte_dataset"}


def test_real_repeats_share_exact_count_workload_key(tmp_path: Path):
    raw = tmp_path / "raw.jsonl"
    out = tmp_path / "agg.csv"
    common = {
        "experiment_id": "CMAB-R2", "dataset_type": "real", "dataset_id": "CMAB_1M_level2",
        "dataset_path": "/data/real/CMAB_1M_level2.anchorbox", "d": 2, "t": 100_000,
        "real_dataset": "CMAB-1M", "level": 2, "measurement_mode": "time", "status": "OK",
        "E2ETime": 1.0, "CountTime": 0.5, "SampleTime": 0.5, "alpha_realized": 1.0,
    }
    rows = [
        {**common, "algorithm": "AS", "run_group_id": "rg_r0", "repeat_id": 0, "seed_or_repeat_id": 0, "W": 100},
        {**common, "algorithm": "AC", "run_group_id": "rg_r1", "repeat_id": 1, "seed_or_repeat_id": 1, "W": 101},
    ]
    _write_jsonl(raw, rows)
    aggregate_main(["--raw", str(raw), "--out", str(out)])
    agg = pd.read_csv(out)
    mismatch = pd.read_csv(out.with_suffix(".count_mismatch.csv"))
    rejected = pd.read_csv(out.with_suffix(".rejected.csv"))
    assert agg.empty
    assert set(mismatch["scope"]) == {"join_instance_cross_algorithm_t_or_repeat"}
    assert set(rejected["run_group_id"]) == {"rg_r0", "rg_r1"}


def test_synthetic_different_data_seeds_are_distinct_count_workloads(tmp_path: Path):
    raw = tmp_path / "raw.jsonl"
    out = tmp_path / "agg.csv"
    common = {
        "experiment_id": "G1", "dataset_type": "synthetic", "d": 2, "t": 100_000,
        "N": 1000, "alpha_target": 10.0, "shape_sigma": 0.0,
        "measurement_mode": "time", "status": "OK", "algorithm": "AS", "method": "ANCHOR",
        "anchor_impl_profile": "unified-simple-correctness-first",
        "complexity_claim_profile": "correct_iid_uniform_not_routetree_optimized",
        "E2ETime": 1.0, "CountTime": 0.5, "SampleTime": 0.5, "alpha_realized": 1.0,
        "alacarte_formal_density_certificate": True,
    }
    rows = [
        {**common, "dataset_id": "D_seed0", "dataset_path": "/tmp/D0.anchorbox", "run_group_id": "rg_s0", "data_seed": 0, "seed_or_repeat_id": 0, "W": 100},
        {**common, "dataset_id": "D_seed1", "dataset_path": "/tmp/D1.anchorbox", "run_group_id": "rg_s1", "data_seed": 1, "seed_or_repeat_id": 1, "W": 101},
    ]
    _write_jsonl(raw, rows)
    aggregate_main(["--raw", str(raw), "--out", str(out)])
    agg = pd.read_csv(out)
    mismatch = pd.read_csv(out.with_suffix(".count_mismatch.csv"))
    assert set(agg["dataset_id"]) == {"D_seed0", "D_seed1"}
    assert int(agg["num_time_OK"].sum()) == 2
    assert mismatch.empty


def test_aggregate_keeps_memory_only_profiles(tmp_path: Path):
    raw = tmp_path / "raw.jsonl"
    out = tmp_path / "agg.csv"
    rows = [
        {
            "experiment_id": "m", "dataset_type": "real", "dataset_id": "D", "dataset_path": "/tmp/D.anchorbox",
            "d": 2, "t": 5, "algorithm": "SweepRT", "run_group_id": "rg_mem", "measurement_mode": "memory",
            "status": "OK", "W": 7, "PeakRSS": 1234, "CountPeakRSS": 1000, "SamplePeakRSS": 1200,
        }
    ]
    _write_jsonl(raw, rows)
    aggregate_main(["--raw", str(raw), "--out", str(out)])
    agg = pd.read_csv(out)
    assert not agg.empty
    assert int(agg["num_memory_OK"].iloc[0]) == 1
    assert int(agg["median_PeakRSS"].iloc[0]) == 1234



def test_aggregate_checks_real_repeat_w_by_dataset_not_repeat_id(tmp_path: Path):
    raw = tmp_path / "raw.jsonl"
    out = tmp_path / "agg.csv"
    common = {
        "experiment_id": "CMAB-R2", "dataset_type": "real", "dataset_id": "CMAB_1M_level2",
        "dataset_path": "/data/CMAB_1M_level2.anchorbox", "d": 2, "t": 100_000,
        "real_dataset": "CMAB-1M", "level": 2, "measurement_mode": "time", "status": "OK",
        "E2ETime": 1.0, "CountTime": 0.7, "SampleTime": 0.3, "alpha_realized": 1.0,
    }
    rows = [
        {**common, "algorithm": "LiftedRT", "run_group_id": "rg0", "repeat_id": 0, "seed_or_repeat_id": 0, "W": 10},
        {**common, "algorithm": "LiftedRT", "run_group_id": "rg1", "repeat_id": 1, "seed_or_repeat_id": 1, "W": 12},
    ]
    _write_jsonl(raw, rows)
    aggregate_main(["--raw", str(raw), "--out", str(out)])
    agg = pd.read_csv(out)
    mismatch = pd.read_csv(out.with_suffix(".count_mismatch.csv"))
    assert agg.empty
    assert set(mismatch["scope"]) == {"join_instance_cross_algorithm_t_or_repeat"}


def test_aggregate_checks_same_synthetic_dataset_across_t_but_not_other_seed(tmp_path: Path):
    raw = tmp_path / "raw.jsonl"
    out = tmp_path / "agg.csv"
    common = {
        "experiment_id": "G2", "dataset_type": "synthetic", "dataset_id": "G2_N100_d2_alpha10_shape0_seed0",
        "dataset_path": "/data/G2_N100_d2_alpha10_shape0_seed0.anchorbox", "N": 100, "d": 2,
        "alpha_target": 10.0, "shape_sigma": 0.0, "data_seed": 0,
        "alacarte_formal_density_certificate": True,
        "measurement_mode": "time", "status": "OK", "E2ETime": 1.0,
        "CountTime": 0.7, "SampleTime": 0.3, "alpha_realized": 1.0,
    }
    rows = [
        {**common, "algorithm": "LiftedRT", "run_group_id": "rg_a", "t": 1_000, "W": 10},
        {**common, "algorithm": "SweepRT", "run_group_id": "rg_b", "t": 10_000, "W": 12},
        {**common, "dataset_id": "G2_N100_d2_alpha10_shape0_seed1", "dataset_path": "/data/G2_N100_d2_alpha10_shape0_seed1.anchorbox", "data_seed": 1, "algorithm": "LiftedRT", "run_group_id": "rg_c", "t": 1_000, "W": 99},
    ]
    _write_jsonl(raw, rows)
    aggregate_main(["--raw", str(raw), "--out", str(out)])
    rejected = pd.read_csv(out.with_suffix(".rejected.csv"))
    assert set(rejected["run_group_id"]) == {"rg_a", "rg_b"}


def test_aggregate_rejects_anchor_rows_without_profile(tmp_path: Path):
    raw = tmp_path / "raw.jsonl"
    out = tmp_path / "agg.csv"
    rows = [
        {
            "experiment_id": "smoke", "dataset_type": "synthetic", "dataset_id": "D", "N": 10,
            "alacarte_formal_density_certificate": True, "d": 2, "t": 5,
            "alpha_target": 1.0, "shape_sigma": 0.0, "algorithm": "AS",
            "run_group_id": "rg_anchor", "measurement_mode": "time", "status": "OK", "W": 10,
            "E2ETime": 1.0, "CountTime": 0.7, "SampleTime": 0.3, "alpha_realized": 1.0,
        }
    ]
    _write_jsonl(raw, rows)
    aggregate_main(["--raw", str(raw), "--out", str(out)])
    rejected = pd.read_csv(out.with_suffix(".rejected.csv"))
    assert set(rejected["aggregation_excluded_reason"]) == {"missing_or_unexpected_anchor_implementation_profile"}


def test_aggregate_detects_real_repeat_w_mismatch_even_when_repeat_ids_differ(tmp_path: Path):
    raw = tmp_path / "raw.jsonl"
    out = tmp_path / "agg.csv"
    common = {
        "experiment_id": "CMAB-R2", "dataset_type": "real", "dataset_id": "CMAB_1M_level2",
        "dataset_path": "/data/real/CMAB_1M_level2.anchorbox", "real_dataset": "CMAB-1M",
        "level": 2, "d": 2, "t": 1000, "measurement_mode": "time", "status": "OK",
        "E2ETime": 1.0, "CountTime": 0.7, "SampleTime": 0.3, "alpha_realized": 1.0,
    }
    rows = [
        {**common, "algorithm": "LiftedRT", "run_group_id": "rg_r0", "repeat_id": 0, "seed_or_repeat_id": 0, "W": 10},
        {**common, "algorithm": "SweepRT", "run_group_id": "rg_r1", "repeat_id": 1, "seed_or_repeat_id": 1, "W": 12},
    ]
    _write_jsonl(raw, rows)
    aggregate_main(["--raw", str(raw), "--out", str(out)])
    agg = pd.read_csv(out)
    mismatch = pd.read_csv(out.with_suffix(".count_mismatch.csv"))
    assert agg.empty
    assert "join_instance_cross_algorithm_t_or_repeat" in set(mismatch["scope"])
    assert "W_MISMATCH_FOR_SAME_JOIN_INSTANCE" in set(mismatch["reason"])


def test_aggregate_requires_anchor_profile_for_official_anchor_rows(tmp_path: Path):
    raw = tmp_path / "raw.jsonl"
    out = tmp_path / "agg.csv"
    rows = [
        {
            "experiment_id": "smoke", "dataset_type": "synthetic", "dataset_id": "D", "N": 10,
            "d": 2, "t": 5, "alpha_target": 1.0, "shape_sigma": 0.0,
            "algorithm": "AS", "method": "ANCHOR", "run_group_id": "rg_as", "measurement_mode": "time",
            "status": "OK", "W": 10, "E2ETime": 1.0, "CountTime": 0.7,
            "SampleTime": 0.3, "alpha_realized": 1.0,
            "alacarte_formal_density_certificate": True,
        }
    ]
    _write_jsonl(raw, rows)
    aggregate_main(["--raw", str(raw), "--out", str(out)])
    agg = pd.read_csv(out)
    profile = pd.read_csv(out.with_suffix(".anchor_profile.csv"))
    rejected = pd.read_csv(out.with_suffix(".rejected.csv"))
    assert agg.empty
    assert not profile.empty
    assert set(rejected["aggregation_excluded_reason"]) == {"missing_or_unexpected_anchor_implementation_profile"}
