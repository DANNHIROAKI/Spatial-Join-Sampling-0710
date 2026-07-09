from __future__ import annotations

import numpy as np

from sjs_exp.generators.alacarte_rectgen import (
    ConfidenceLedger,
    interval_overlap_prob,
    make_rectangles_R_S,
)


def _brute_count(R, S) -> int:
    d = R.d
    W = 0
    for rlo, rhi in zip(R.lower, R.upper):
        hits = np.all((rlo < S.upper) & (S.lower < rhi), axis=1)
        W += int(hits.sum())
    return W


def test_interval_overlap_prob_zero_length_is_zero():
    p = interval_overlap_prob(np.array([0.0, 0.2, 0.0]), np.array([0.4, 0.0, 0.0]), 1.0)
    assert np.allclose(p, [0.0, 0.0, 0.0])


def test_alpha_zero_generates_non_degenerate_guaranteed_empty_join():
    R, S, info = make_rectangles_R_S(nR=64, nS=64, alpha_out=0.0, d=3, seed=7)
    assert info["guaranteed_empty_join"] is True
    assert np.all(R.lower < R.upper)
    assert np.all(S.lower < S.upper)
    assert _brute_count(R, S) == 0


def test_internal_target_without_enough_report_budget_returns_no_dataset():
    R, S, info = make_rectangles_R_S(
        nR=64,
        nS=64,
        alpha_out=1.0,
        d=2,
        seed=11,
        tune_samples=100,
        tune_tol_rel=0.02,
        report_samples=10,
        report_samples_max=10,
        delta=1e-6,
    )
    assert R is None and S is None
    assert info["status"] in {"sample_budget_insufficient", "bracket_failed", "coverage_resolution_insufficient"}
    assert info["confidence_ledger"]
    assert info["certificate_status"] in {"failed_or_unresolved", "not_accepted"}


def test_debug_unresolved_output_is_explicitly_marked():
    R, S, info = make_rectangles_R_S(
        nR=32,
        nS=32,
        alpha_out=1.0,
        d=2,
        seed=12,
        tune_samples=50,
        tune_tol_rel=0.02,
        report_samples=5,
        report_samples_max=5,
        delta=1e-6,
        allow_unresolved_output=True,
    )
    assert R is not None and S is not None
    assert info["status"] == "ok" or info["status"].startswith("debug_generated_")
    if info["status"] != "ok":
        assert info["certificate_status"] == "not_accepted_debug_output"


def test_positive_target_strict_mode_does_not_return_uncertified_boxes():
    R, S, info = make_rectangles_R_S(
        nR=32,
        nS=32,
        alpha_out=1.0,
        d=2,
        seed=11,
        tune_samples=100,
        report_samples=2,
        report_samples_max=2,
    )
    assert R is None and S is None
    assert info["status"] in {"sample_budget_insufficient", "coverage_resolution_insufficient", "bracket_failed", "infeasible_represented_floor"}
    assert info["formal_density_certificate"] is False


def test_positive_target_debug_mode_marks_uncertified_output_explicitly():
    R, S, info = make_rectangles_R_S(
        nR=32,
        nS=32,
        alpha_out=1.0,
        d=2,
        seed=12,
        tune_samples=100,
        report_samples=2,
        report_samples_max=2,
        allow_unresolved_output=True,
    )
    assert R is not None and S is not None
    assert info["formal_density_certificate"] is False
    assert info["status"].startswith("debug_generated_")
    assert np.all(R.lower < R.upper)
    assert np.all(S.lower < S.upper)


def test_confidence_ledger_realized_validation_uses_single_anytime_budget():
    ledger = ConfidenceLedger(1e-3, "represented_expected", realized_validation="sample", realized_trials=2)
    ledger.commit({"name": "floor", "eta": ledger.floor_eta()})
    ledger.commit({"name": "expected", "eta": ledger.next_expected_eta()})
    for i in range(50):
        ledger.commit({"name": f"realized_{i}", "eta": ledger.realized_eta()})
    spent = sum(float(e.get("eta", 0.0)) for e in ledger.as_list())
    assert spent <= ledger.delta * (1.0 + 1e-12)
