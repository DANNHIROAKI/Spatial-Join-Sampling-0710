from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest

from sjs_exp.data.real_cmab import _stratified_hash_split
from sjs_exp.planning.suites import build_synthetic_plan, build_real_plan


def test_synthetic_g2_includes_setup_ten_million_t(tmp_path):
    rows = build_synthetic_plan(["G2"], [0], tmp_path, require_certified_synthetic=False)
    assert {r["t"] for r in rows} == {1_000, 10_000, 100_000, 1_000_000, 10_000_000}
    assert all(r["timeout_sec"] == 900 for r in rows)
    assert all("run_group_id" in r for r in rows)


def test_real_plan_uses_coco_three_hash_shards(tmp_path):
    rows = [r for r in build_real_plan([0], tmp_path, require_real_metadata=False) if r["experiment_id"] == "COCO-R2"]
    assert {r["subset_id"] for r in rows} == {"coco_hash_shard_0", "coco_hash_shard_1", "coco_hash_shard_2"}
    assert {r["proposal_split_method"] for r in rows} == {"coco_per_image_hash_balanced_5000_5000"}


def test_cmab_stratified_hash_split_balances_strata():
    df = pd.DataFrame({
        "building_uid": [f"b{i}" for i in range(9)],
        "function_class": ["Residential"] * 5 + ["Commercial"] * 4,
        "xmin": np.arange(9, dtype=float) * 1000,
        "ymin": np.zeros(9),
        "xmax": np.arange(9, dtype=float) * 1000 + 10,
        "ymax": np.ones(9) * 10,
    })
    R_df, S_df, meta = _stratified_hash_split(
        df,
        uid_col="building_uid",
        class_col="function_class",
        base_cols=("xmin", "ymin", "xmax", "ymax"),
        target_R=5,
        target_S=4,
    )
    assert len(R_df) == 5
    assert len(S_df) == 4
    assert meta["method"] == "cmab_stratified_hash_tile_10km"



def test_geolife_user_hash_and_stratified_selection_are_deterministic():
    if importlib.util.find_spec("pyarrow") is None:
        pytest.skip("pyarrow is required for importing the GeoLife builder")
    from sjs_exp.data.real_geolife import _user_hash_split, _select_side, DIM_COLUMNS
    users = pd.Series(list(range(8)))
    r1, s1, meta1 = _user_hash_split(users)
    r2, s2, meta2 = _user_hash_split(users)
    assert r1 == r2 and s1 == s2
    assert meta1["user_split_method"] == meta2["user_split_method"] == "geolife_user_hash_alternating"

    rows = []
    for i in range(20):
        rows.append({
            "user_id": str(i % 4),
            "traj_id": i // 5,
            "point_idx": i,
            "x_min_cm": i * 100,
            "y_min_cm": i * 100,
            "t_min_ms": 1_600_000_000_000 + i * 86_400_000,
            "x_max_cm": i * 100 + 10,
            "y_max_cm": i * 100 + 10,
            "t_max_ms": 1_600_000_000_000 + i * 86_400_000 + 1000,
        })
    df = pd.DataFrame(rows)
    selected1, smeta1 = _select_side(df, side="R", K=10, dim=3)
    selected2, smeta2 = _select_side(df, side="R", K=10, dim=3)
    assert selected1[DIM_COLUMNS[3]["lo"]].equals(selected2[DIM_COLUMNS[3]["lo"]])
    assert len(selected1) == 10
    assert smeta1["point_selection_method"] == "geolife_temporal_spatial_stratified_hash_K"


def test_cmab_split_refuses_silent_prefilter_by_default():
    df = pd.DataFrame({
        "building_uid": [f"b{i}" for i in range(10)],
        "function_class": ["Residential"] * 10,
        "xmin": np.arange(10, dtype=float) * 1000,
        "ymin": np.zeros(10),
        "xmax": np.arange(10, dtype=float) * 1000 + 10,
        "ymax": np.ones(10) * 10,
    })
    with pytest.raises(ValueError, match="Refusing to silently prefilter"):
        _stratified_hash_split(
            df,
            uid_col="building_uid",
            class_col="function_class",
            base_cols=("xmin", "ymin", "xmax", "ymax"),
            target_R=5,
            target_S=4,
        )
    R_df, S_df, meta = _stratified_hash_split(
        df,
        uid_col="building_uid",
        class_col="function_class",
        base_cols=("xmin", "ymin", "xmax", "ymax"),
        target_R=5,
        target_S=4,
        allow_prefilter=True,
    )
    assert len(R_df) == 5 and len(S_df) == 4
    assert meta["prefilter_applied"] is True
    assert meta["workload_definition_warning"] == "prefiltered_dry_run_not_setup_cmab_1m"



def test_real_plan_requires_metadata_by_default(tmp_path):
    with pytest.raises(FileNotFoundError):
        build_real_plan([0], tmp_path)
