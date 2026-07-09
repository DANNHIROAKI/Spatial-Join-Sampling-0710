from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from sjs_exp.validation import semantic_matrix


def test_semantic_matrix_fixture_list_covers_required_edge_classes():
    specs = semantic_matrix.fixture_specs("full")
    assert {1, 2, 3, 5} <= {s.d for s in specs}
    assert any(s.uniformity for s in specs)
    assert {"half_open_boundary", "equal_lower_endpoints", "duplicates", "degenerate_filter", "empty_join", "full_join", "high_tie_density"} <= {s.name for s in specs}


def test_semantic_matrix_fast_runs_when_binaries_are_available(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    build = Path(os.environ.get("BUILD_DIR", root / "build"))
    required = [build / "bin" / x for x in ["brute_force_join", "liftedrt_runner", "sweeprt_runner", "anchor_runner_d1", "anchor_runner_d2"]]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        pytest.skip("compiled semantic-matrix binaries are unavailable: " + ", ".join(missing))
    out = tmp_path / "semantic.json"
    payload = semantic_matrix.run_matrix(build_dir=build, work_dir=tmp_path / "work", out=out, preset="fast", dims=[1, 2], cases=["half_open_boundary", "equal_lower_endpoints", "degenerate_filter", "empty_join", "full_join"], sample_count=512, chunk_size=37, seed=123, uniformity="official", buckets=8, fail_pvalue_below=1e-8, min_samples=100, uniformity_only=False)
    assert payload["status"] == "OK", json.dumps(payload.get("failures"), indent=2)
