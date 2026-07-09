from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sjs_exp.analysis import aggregate
from sjs_exp.data.box_binary import write_anchorbox
from sjs_exp.data.real_cmab import _stratified_hash_split
from sjs_exp.generators.alacarte_rectgen import certify_alpha_samples


def test_aggregate_hard_drops_count_mismatch_run_group(tmp_path: Path):
    raw = tmp_path / "raw.jsonl"
    rows = [
        {"experiment_id": "e", "dataset_id": "d", "algorithm": "A", "run_group_id": "rg_bad", "measurement_mode": "time", "status": "OK", "W": 10, "E2ETime": 1.0, "CountTime": 0.5, "SampleTime": 0.5, "alpha_realized": 1.0},
        {"experiment_id": "e", "dataset_id": "d", "algorithm": "A", "run_group_id": "rg_bad", "measurement_mode": "memory", "status": "OK", "W": 11, "PeakRSS": 100},
        {"experiment_id": "e", "dataset_id": "d_good", "algorithm": "A", "run_group_id": "rg_good", "measurement_mode": "time", "status": "OK", "W": 20, "E2ETime": 2.0, "CountTime": 1.0, "SampleTime": 1.0, "alpha_realized": 2.0},
    ]
    raw.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out = tmp_path / "agg.csv"
    aggregate.main(["--raw", str(raw), "--out", str(out)])
    df = pd.read_csv(out)
    assert float(df["mean_W"].iloc[0]) == 20.0
    mismatch = pd.read_csv(tmp_path / "agg.count_mismatch.csv")
    assert set(mismatch["run_group_id"]) == {"rg_bad"}
    assert "W_MISMATCH" in mismatch["reason"].iloc[0]


def test_cmab_split_refuses_silent_prefilter_by_default():
    df = pd.DataFrame({
        "building_uid": [f"b{i}" for i in range(6)],
        "function_class": ["Residential"] * 6,
        "xmin": np.arange(6, dtype=float) * 1000,
        "ymin": np.zeros(6),
        "xmax": np.arange(6, dtype=float) * 1000 + 10,
        "ymax": np.ones(6) * 10,
    })
    with pytest.raises(ValueError, match="Refusing to silently prefilter"):
        _stratified_hash_split(
            df,
            uid_col="building_uid",
            class_col="function_class",
            base_cols=("xmin", "ymin", "xmax", "ymax"),
            target_R=2,
            target_S=2,
        )
    R, S, meta = _stratified_hash_split(
        df,
        uid_col="building_uid",
        class_col="function_class",
        base_cols=("xmin", "ymin", "xmax", "ymax"),
        target_R=2,
        target_S=2,
        allow_prefilter=True,
    )
    assert len(R) == 2 and len(S) == 2
    assert meta["prefilter_applied"] is True
    assert meta["workload_definition_warning"] == "prefiltered_dry_run_not_setup_cmab_1m"


def test_bounded_binomial_request_records_certificate_method_change():
    cert = certify_alpha_samples(np.array([0.1, 0.2, 0.3]), 10, 10, 1e-3, "binomial", "bounded")
    assert cert["requested_method"] == "binomial"
    assert cert["actual_method"] == "empirical_bernstein"
    assert cert["method_changed"] is True
    assert cert["method_change_reason"]


def test_uniformity_sanity_detects_invalid_sample_pair(tmp_path: Path):
    from sjs_exp.validation.uniformity_debug import main as uniformity_main
    R = np.array([[0, 0, 1, 1]], dtype=np.float32)
    S = np.array([[0.5, 0.5, 1.5, 1.5]], dtype=np.float32)
    data = tmp_path / "u.anchorbox"
    write_anchorbox(data, R, S)
    samples = tmp_path / "samples.tsv"
    samples.write_text("0\t0\n0\t1\n", encoding="utf-8")
    out = tmp_path / "u.json"
    rc = uniformity_main(["--dataset", str(data), "--samples-file", str(samples), "--buckets", "8", "--fail-on-warning", "--out", str(out)])
    payload = json.loads(out.read_text())
    assert rc == 2
    assert payload["uniformity_status"] == "invalid_pairs"
    assert payload["invalid_sample_pairs"] == 1


def test_official_uniformity_validation_accepts_balanced_valid_samples(tmp_path: Path):
    from sjs_exp.validation.uniformity import main as uniformity_main
    from sjs_exp.validation.uniformity_debug import chi2_dist
    if chi2_dist is None:
        pytest.skip("SciPy is required for official p-value based uniformity validation")
    R = np.array([[0, 0, 1, 1], [2, 0, 3, 1]], dtype=np.float32)
    S = np.array([[0.5, 0, 1.5, 1], [2.5, 0, 3.5, 1]], dtype=np.float32)
    data = tmp_path / "u_ok.anchorbox"
    write_anchorbox(data, R, S)
    samples = tmp_path / "samples_ok.tsv"
    samples.write_text(("0\t0\n" * 100) + ("1\t1\n" * 100), encoding="utf-8")
    out = tmp_path / "u_ok.json"
    rc = uniformity_main([
        "--dataset", str(data),
        "--samples-file", str(samples),
        "--buckets", "64",
        "--min-samples", "100",
        "--fail-pvalue-below", "1e-12",
        "--out", str(out),
    ])
    payload = json.loads(out.read_text())
    assert rc == 0
    assert payload["status"] == "OK"
    assert payload["invalid_sample_pairs"] == 0
    assert payload["samples_observed"] == 200


def test_uniformity_validation_shell_wrapper_uses_official_cli(tmp_path: Path):
    import os
    import subprocess
    from sjs_exp.validation.uniformity_debug import chi2_dist
    if chi2_dist is None:
        pytest.skip("SciPy is required for official p-value based uniformity validation")
    R = np.array([[0, 0, 1, 1], [2, 0, 3, 1]], dtype=np.float32)
    S = np.array([[0.5, 0, 1.5, 1], [2.5, 0, 3.5, 1]], dtype=np.float32)
    data = tmp_path / "shell_u.anchorbox"
    write_anchorbox(data, R, S)
    samples = tmp_path / "samples.tsv"
    samples.write_text(("0\t0\n" * 80) + ("1\t1\n" * 80), encoding="utf-8")
    out = tmp_path / "uniformity.json"
    root = Path(__file__).resolve().parents[1]
    proc = subprocess.run([str(root / "scripts" / "run_uniformity_validation.sh"), str(data), str(samples), str(out)], text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env={**os.environ, "PYTHONPATH": f"{root / 'python'}:{os.environ.get('PYTHONPATH','')}", "UNIFORMITY_FAIL_PVALUE_BELOW": "1e-12"})
    assert proc.returncode == 0, proc.stderr + proc.stdout
    payload = json.loads(out.read_text())
    assert payload["status"] == "OK"
    assert payload["fail_pvalue_below"] == pytest.approx(1e-12)


def test_official_uniformity_accepts_single_bucket_degenerate_distribution(tmp_path: Path):
    from sjs_exp.validation.uniformity import main as uniformity_main
    R = np.array([[0, 0, 1, 1]], dtype=np.float32)
    S = np.array([[0.25, 0.25, 0.75, 0.75]], dtype=np.float32)
    data = tmp_path / "single.anchorbox"
    write_anchorbox(data, R, S)
    samples = tmp_path / "single.samples.tsv"
    samples.write_text("0\t0\n" * 128, encoding="utf-8")
    out = tmp_path / "single.json"
    rc = uniformity_main(["--dataset", str(data), "--samples-file", str(samples), "--out", str(out), "--buckets", "64", "--min-samples", "100"])
    payload = json.loads(out.read_text())
    assert rc == 0
    assert payload["status"] == "OK"
    assert "degenerate_single_bucket_distribution" in payload["reasons"]


def test_semantic_matrix_fixture_catalog_covers_required_edge_cases():
    from sjs_exp.validation.semantic_matrix import python_brute_join, semantic_fixtures
    fixtures = semantic_fixtures()
    dims = {fx.d for fx in fixtures}
    tags = {tag for fx in fixtures for tag in fx.tags}
    assert {1, 2, 3, 5}.issubset(dims)
    for required in {"half_open_boundary", "equal_lower_endpoints", "duplicates", "degenerate_boxes", "empty_join", "full_join", "high_tie_density"}:
        assert required in tags
    deg = next(fx for fx in fixtures if fx.name == "d2_raw_degenerate_rows_are_filtered")
    brute = python_brute_join(deg.R, deg.S, deg.d)
    assert brute["filtered_degenerate_R"] == 2
    assert brute["filtered_degenerate_S"] == 1
    assert brute["W"] == 2


def test_anchor_runner_chunk_seed_metadata_is_continuous_stream():
    text = (Path(__file__).resolve().parents[1] / "cpp" / "runners" / "anchor_runner.cpp").read_text(encoding="utf-8")
    assert "single_continuous_anchor_rng_stream_across_chunks" in text
    assert "chunk0_master_seed_then_splitmix64_derived" not in text


def test_alacarte_solver_clips_feasible_boundary_targets():
    from sjs_exp.generators.alacarte_rectgen import solve_coverage_for_alpha_semantic, ensure_universe
    nR = nS = 8
    alpha_max = float(nR * nS) / float(nR + nS)
    hi = solve_coverage_for_alpha_semantic(nR=nR, nS=nS, alpha_target=0.99*alpha_max, d=2, universe=ensure_universe(None, 2), volume_dist="fixed", volume_cv=0.0, shape_sigma=0.0, tune_samples=32, report_samples=32, report_samples_max=128, seed=123, tau=0.05, max_iter=2, C_min=1e-9, delta=1e-4, search_estimator="analytic", report_semantics="real_expected", dtype=np.float32, bracket_max_expand=3)
    assert hi["target_interval_clipped_to_feasible_density"] is True
    assert hi["target_interval"][1] == pytest.approx(alpha_max)
    assert hi["bracket_mode"] == "one_sided_upper_feasible_boundary"
    assert hi["status"] != "bracket_failed"
    lo = solve_coverage_for_alpha_semantic(nR=nR, nS=nS, alpha_target=0.01, d=2, universe=ensure_universe(None, 2), volume_dist="fixed", volume_cv=0.0, shape_sigma=0.0, tune_samples=32, report_samples=32, report_samples_max=128, seed=321, tau=1.5, max_iter=2, C_min=1e-9, delta=1e-4, search_estimator="analytic", report_semantics="real_expected", dtype=np.float32, bracket_max_expand=3)
    assert lo["target_interval_clipped_to_feasible_density"] is True
    assert lo["target_interval"][0] == 0.0
    assert lo["bracket_mode"] == "one_sided_lower_feasible_boundary"
    assert lo["status"] != "bracket_failed"
