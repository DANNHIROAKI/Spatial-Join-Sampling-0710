import json
from pathlib import Path

import pytest

from sjs_exp.planning.suites import build_geolife_r2_plan, build_synthetic_plan


EXPECTED = {"LiftedRT", "SweepRT", "AS", "AC"}


def test_smoke_plan_defaults_to_main_setup_algorithms(tmp_path: Path):
    rows = build_synthetic_plan(["smoke"], [0], tmp_path, require_certified_synthetic=False)
    algs = {r["algorithm"] for r in rows}
    assert algs == EXPECTED

    by_alg = {r["algorithm"]: r for r in rows}
    assert by_alg["AS"]["anchor_family"] == "streaming"
    assert by_alg["AC"]["anchor_family"] == "compiled"
    assert by_alg["AS"]["anchor_implementation"] == "ANCHOR-Streaming"
    assert by_alg["AC"]["anchor_implementation"] == "ANCHOR-Compiled"


def test_smoke_plan_can_skip_sweeprt_for_fast_development(tmp_path: Path):
    rows = build_synthetic_plan(["smoke"], [0], tmp_path, include_sweeprt=False, require_certified_synthetic=False)
    algs = {r["algorithm"] for r in rows}
    assert algs == {"LiftedRT", "AS", "AC"}
    assert "LiftedRT" in algs
    assert not any(a.startswith("AP(") or a.startswith("PC(") for a in algs)


def test_geolife_r2_plan_defaults_to_main_setup_algorithms(tmp_path: Path):
    rows = build_geolife_r2_plan([0, 1, 2], tmp_path, require_real_metadata=False)
    assert len(rows) == 2 * 4 * 3 * 4
    assert {r["algorithm"] for r in rows} == EXPECTED
    assert {r["real_dataset"] for r in rows} == {"GeoLife-3D-1M", "GeoLife-4D-1M"}
    assert {r["anchor_implementation"] for r in rows if r["algorithm"] == "AS"} == {"ANCHOR-Streaming"}
    assert {r["anchor_implementation"] for r in rows if r["algorithm"] == "AC"} == {"ANCHOR-Compiled"}


def test_g5_dimensions_emit_single_as_ac_implementations_with_baseline(tmp_path: Path):
    rows = build_synthetic_plan(["G5"], [0], tmp_path, require_certified_synthetic=False)
    by_d: dict[int, set[str]] = {}
    for row in rows:
        by_d.setdefault(int(row["d"]), set()).add(row["algorithm"])
    for d in [2, 3, 4, 5]:
        assert by_d[d] == EXPECTED


def test_synthetic_plan_requires_formal_alacarte_certificate_by_default(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        build_synthetic_plan(["smoke"], [0], tmp_path)


def test_synthetic_plan_reads_certificate_metadata(tmp_path: Path):
    did = "smoke_N256_d2_alpha2_shape0_seed0"
    (tmp_path / f"{did}.anchorbox").write_bytes(b"dummy")
    (tmp_path / f"{did}.meta.json").write_text(json.dumps({
        "alacarte_formal_density_certificate": True,
        "alacarte_certificate_status": "accepted",
        "alacarte_output_mode": "strict_certified",
        "alacarte_report_semantics": "represented_expected",
        "alacarte_status": "ok",
    }), encoding="utf-8")
    rows = build_synthetic_plan(["smoke"], [0], tmp_path)
    assert rows
    assert all(r["alacarte_formal_density_certificate"] is True for r in rows)
    assert all(r["chunk_size"] == 2_000_000 for r in rows)


def test_synthetic_plan_rejects_uncertified_alacarte_metadata(tmp_path: Path):
    did = "smoke_N256_d2_alpha2_shape0_seed0"
    (tmp_path / f"{did}.anchorbox").write_bytes(b"dummy")
    (tmp_path / f"{did}.meta.json").write_text(json.dumps({
        "alacarte_formal_density_certificate": False,
        "alacarte_status": "debug_generated_sample_budget_insufficient",
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="not formally certified"):
        build_synthetic_plan(["smoke"], [0], tmp_path)
