from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
try:
    import pyarrow.dataset as ds  # type: ignore
except Exception:  # pragma: no cover - optional runtime dependency
    ds = None

from .box_binary import rank_compress, write_anchorbox, write_meta
from .real_common import dataframe_key_hash, manifest_with_hash, numeric_summary, source_fingerprint, stable_hash_hex, value_count_dict

LEVELS = {1: (20, 60), 2: (50, 300), 3: (200, 1200)}
DIM_COLUMNS = {
    3: {"dims": ["x", "y", "t"], "lo": ["x_min_cm", "y_min_cm", "t_min_ms"], "hi": ["x_max_cm", "y_max_cm", "t_max_ms"]},
    4: {"dims": ["x", "y", "z", "t"], "lo": ["x_min_cm", "y_min_cm", "z_min_cm", "t_min_ms"], "hi": ["x_max_cm", "y_max_cm", "z_max_cm", "t_max_ms"]},
}
ORDER_COLUMNS = ["user_id", "traj_id", "point_idx"]


def _parse_ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def _dataset_root(input_root: Path, dim: int, level: int) -> Path:
    candidates = [input_root / f"dims={dim}" / f"level={level}", input_root / f"dim={dim}" / f"level={level}", input_root]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"missing GeoLife parquet partition for dim={dim}, level={level} under {input_root}")


def _manifest(input_root: Path) -> dict[str, Any]:
    path = input_root / "manifest.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _read_partition(input_root: Path, dim: int, level: int) -> pd.DataFrame:
    if ds is None:
        raise ImportError("pyarrow is required to read GeoLife parquet partitions")
    cols = list(dict.fromkeys(ORDER_COLUMNS + DIM_COLUMNS[dim]["lo"] + DIM_COLUMNS[dim]["hi"]))
    root = _dataset_root(input_root, dim, level)
    table = ds.dataset(root, format="parquet").to_table(columns=cols)
    df = table.to_pandas(split_blocks=True, self_destruct=True)
    if df.empty:
        raise ValueError(f"empty GeoLife partition dim={dim}, level={level}")
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"GeoLife partition missing columns: {missing}")
    return df


def _user_hash_split(users: pd.Series) -> tuple[set[Any], set[Any], dict[str, Any]]:
    u = pd.Series(users.dropna().unique())
    keyed = pd.DataFrame({"user_id": u.astype(str)})
    keyed["hash"] = [stable_hash_hex("geolife-user-split", x) for x in keyed["user_id"]]
    keyed = keyed.sort_values(["hash", "user_id"], kind="mergesort").reset_index(drop=True)
    keyed["side"] = np.where(np.arange(len(keyed)) % 2 == 0, "R", "S")
    R_users = set(keyed.loc[keyed["side"] == "R", "user_id"].tolist())
    S_users = set(keyed.loc[keyed["side"] == "S", "user_id"].tolist())
    return R_users, S_users, {
        "user_split_method": "geolife_user_hash_alternating",
        "num_users": int(len(keyed)),
        "selected_users_R_total": int(len(R_users)),
        "selected_users_S_total": int(len(S_users)),
        "user_order_hash": stable_hash_hex("geolife-user-order", keyed["user_id"].tolist()[:10000]),
    }


def _point_key_series(df: pd.DataFrame) -> pd.Series:
    return df.loc[:, ORDER_COLUMNS].astype(str).agg("|".join, axis=1)


def _strata_columns(df: pd.DataFrame, dim: int) -> pd.DataFrame:
    lo_cols = DIM_COLUMNS[dim]["lo"]
    hi_cols = DIM_COLUMNS[dim]["hi"]
    x_center = (df[lo_cols[0]].astype(np.int64) + df[hi_cols[0]].astype(np.int64)) // 2
    y_center = (df[lo_cols[1]].astype(np.int64) + df[hi_cols[1]].astype(np.int64)) // 2
    t_lo = df[lo_cols[-1]].astype(np.int64)
    t_hi = df[hi_cols[-1]].astype(np.int64)
    t_center = ((t_lo + t_hi) // 2).to_numpy(dtype=np.int64)
    # month in UTC; works for epoch milliseconds and remains deterministic.
    month = pd.to_datetime(t_center, unit="ms", utc=True, errors="coerce").strftime("%Y-%m")
    out = pd.DataFrame(index=df.index)
    out["__month"] = month.astype(str)
    out["__tile_x_1km"] = np.floor_divide(x_center.to_numpy(dtype=np.int64), 100000)
    out["__tile_y_1km"] = np.floor_divide(y_center.to_numpy(dtype=np.int64), 100000)
    return out


def _largest_remainder_quotas(counts: pd.DataFrame, K: int, salt: str, side: str) -> dict[tuple[Any, ...], int]:
    strata_cols = ["__month", "__tile_x_1km", "__tile_y_1km"]
    n_total = int(counts["n"].sum())
    if n_total < K:
        raise ValueError(f"GeoLife side {side} has only {n_total} candidate points, need {K}")
    counts = counts.copy()
    raw = K * counts["n"] / n_total
    counts["q0"] = np.floor(raw).astype(int)
    counts["remainder"] = raw - counts["q0"]
    need = int(K - counts["q0"].sum())
    counts["h"] = [stable_hash_hex(salt, side, tuple(row)) for row in counts[strata_cols].itertuples(index=False, name=None)]
    counts = counts.sort_values(["remainder", "h"], ascending=[False, True], kind="mergesort").reset_index(drop=True)
    counts["q"] = counts["q0"]
    if need:
        counts.loc[: need - 1, "q"] += 1
    quotas = {tuple(row[c] for c in strata_cols): int(row["q"]) for _, row in counts.iterrows()}
    if sum(quotas.values()) != K:
        raise AssertionError("GeoLife quota sum mismatch")
    return quotas


def _select_side(df: pd.DataFrame, side: str, K: int, dim: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    work = df.copy()
    strata = _strata_columns(work, dim)
    for c in strata.columns:
        work[c] = strata[c]
    strata_cols = ["__month", "__tile_x_1km", "__tile_y_1km"]
    counts = work.groupby(strata_cols, dropna=False).size().rename("n").reset_index()
    quotas = _largest_remainder_quotas(counts, K, "geolife-stratum", side)
    work["__point_key"] = _point_key_series(work)
    work["__point_hash"] = [stable_hash_hex("geolife-point-select", x) for x in work["__point_key"]]
    selected_idx: list[int] = []
    for key, g in work.groupby(strata_cols, sort=False, dropna=False):
        key_t = key if isinstance(key, tuple) else (key,)
        q = quotas[key_t]
        if q:
            selected_idx.extend([int(i) for i in g.sort_values("__point_hash", kind="mergesort").index[:q]])
    selected = work.loc[selected_idx].copy().reset_index(drop=True)
    if len(selected) != K:
        raise AssertionError(f"GeoLife selected {len(selected)} rows for side {side}, expected {K}")
    meta = {
        "side": side,
        "candidate_points": int(len(work)),
        "selected_points": int(len(selected)),
        "strata_count": int(len(counts)),
        "point_selection_method": "geolife_temporal_spatial_stratified_hash_500k" if K == 500_000 else "geolife_temporal_spatial_stratified_hash_K",
        "month_histogram": value_count_dict(selected["__month"]),
        "spatial_tile_histogram_summary": numeric_summary(selected.groupby(["__tile_x_1km", "__tile_y_1km"]).size().to_numpy()),
        "time_span": [int(selected[DIM_COLUMNS[dim]["lo"][-1]].min()), int(selected[DIM_COLUMNS[dim]["hi"][-1]].max())],
        "selected_users": int(selected["user_id"].nunique()),
        "selected_trajectories": int(selected[["user_id", "traj_id"]].drop_duplicates().shape[0]),
    }
    return selected, meta


def _boxes_from_rows(df: pd.DataFrame, dim: int) -> np.ndarray:
    lo = df.loc[:, DIM_COLUMNS[dim]["lo"]].to_numpy(dtype=np.float64, copy=True)
    hi = df.loc[:, DIM_COLUMNS[dim]["hi"]].to_numpy(dtype=np.float64, copy=True) + 1.0
    arr = np.hstack([lo, hi])
    if not np.all(np.isfinite(arr)):
        raise ValueError("GeoLife boxes contain non-finite coordinates")
    if not np.all(arr[:, :dim] < arr[:, dim:]):
        bad = int(np.where(~np.all(arr[:, :dim] < arr[:, dim:], axis=1))[0][0])
        raise ValueError(f"GeoLife selected boxes contain a degenerate box at row {bad}")
    return arr


def build_workload(input_root: Path, out_dir: Path, dim: int, level: int, max_per_side: int, *, no_rank_compress: bool = False) -> dict[str, Any]:
    df = _read_partition(input_root, dim, level)
    R_users, S_users, split_meta = _user_hash_split(df["user_id"])
    user_str = df["user_id"].astype(str)
    R_candidates = df[user_str.isin(R_users)].copy()
    S_candidates = df[user_str.isin(S_users)].copy()
    R_df, r_meta = _select_side(R_candidates, "R", max_per_side, dim)
    S_df, s_meta = _select_side(S_candidates, "S", max_per_side, dim)
    # Enforce user disjointness at the selected workload level.
    if set(R_df["user_id"].astype(str)).intersection(set(S_df["user_id"].astype(str))):
        raise AssertionError("GeoLife selected users are not disjoint")
    R = _boxes_from_rows(R_df, dim)
    S = _boxes_from_rows(S_df, dim)
    if no_rank_compress:
        R_out = R.astype(np.float32, copy=False)
        S_out = S.astype(np.float32, copy=False)
        cmeta = {"type": "float32_direct", "preserves": "float32_endpoint_values_after_closed_to_half_open_conversion"}
    else:
        R_out, S_out, cmeta = rank_compress(R, S)
    did = f"GeoLife_{dim}D_1M_level{level}"
    out_dir.mkdir(parents=True, exist_ok=True)
    anchor_path = out_dir / f"{did}.anchorbox"
    meta_path = out_dir / f"{did}.meta.json"
    write_anchorbox(anchor_path, R_out, S_out)
    root = _dataset_root(input_root, dim, level)
    meta = {
        "dataset_id": did,
        "dataset_type": "real",
        "source": "GeoLife",
        "real_dataset": f"GeoLife-{dim}D-1M",
        "workload": "GeoLife-R1",
        "level": int(level),
        "n_R": int(R_out.shape[0]),
        "n_S": int(S_out.shape[0]),
        "d": int(dim),
        "dims": DIM_COLUMNS[dim]["dims"],
        "subset_id": None,
        "split_method": split_meta["user_split_method"],
        "stratification_id": "month_tile_1km",
        "projection_unit": "integer_rank_after_cm_ms_source" if not no_rank_compress else "source_integer_units",
        "coordinate_units_source": {"x": "centimeter", "y": "centimeter", "z": "centimeter", "t": "millisecond"} if dim == 4 else {"x": "centimeter", "y": "centimeter", "t": "millisecond"},
        "level_half_width_units": {"spatial": "centimeter", "time": "millisecond", "altitude": "centimeter" if dim == 4 else None},
        "level_width_semantics": "LEVELS entries are full source closed-interval widths before [L,U+1) conversion",
        "t_default": 100000,
        "interval_semantics": "half_open_strict",
        "source_interval_semantics": "closed_integer",
        "interval_conversion": "[L,U] -> [L,U+1) before rank compression",
        "upstream_preprocessing_contract": {"expects_level_box_partitions": True, "levels": LEVELS, "raw_points_to_boxes_not_performed_by_this_builder": True},
        "upstream_preprocessing": {
            "required": True,
            "expected_input": "parquet partitions containing level-specific closed integer interval columns",
            "builder_scope": "deterministic user split, stratified 500k selection, half-open conversion, optional rank compression",
            "level_definitions": LEVELS,
        },
        "level_window_contract": {
            "level": int(level),
            "delta_d_full_width_m": int(LEVELS[level][0]),
            "spatial_half_width_cm": int(LEVELS[level][0] * 100 // 2),
            "delta_t_full_width_s": int(LEVELS[level][1]),
            "temporal_half_width_ms": int(LEVELS[level][1] * 1000 // 2),
            "altitude_unit": "centimeter_integer_z_columns" if dim == 4 else None,
            "box_columns_are_closed_integer_before_conversion": True,
        },
        "user_split_method": split_meta["user_split_method"],
        "point_selection_method": r_meta["point_selection_method"],
        "split": split_meta,
        "selection": {"R": r_meta, "S": s_meta, "max_per_side": int(max_per_side)},
        "candidate_points_R/S": {"R": int(len(R_candidates)), "S": int(len(S_candidates))},
        "selected_users_R/S": {"R": int(R_df["user_id"].nunique()), "S": int(S_df["user_id"].nunique())},
        "selected_trajectories_R/S": {"R": r_meta["selected_trajectories"], "S": s_meta["selected_trajectories"]},
        "time_span_R/S": {"R": r_meta["time_span"], "S": s_meta["time_span"]},
        "month_histogram_R/S": {"R": r_meta["month_histogram"], "S": s_meta["month_histogram"]},
        "spatial_tile_histogram_summary_R/S": {"R": r_meta["spatial_tile_histogram_summary"], "S": s_meta["spatial_tile_histogram_summary"]},
        "altitude_valid_count": int(len(df)) if dim == 4 else None,
        "source_input": str(root),
        "source_rows_dim_level": int(len(df)),
        "source_fingerprint": source_fingerprint(root),
        "root_manifest": manifest_with_hash(_manifest(input_root)),
        "selected_subset_hash": {"R": dataframe_key_hash(R_df, ORDER_COLUMNS), "S": dataframe_key_hash(S_df, ORDER_COLUMNS)},
        "columns": {"lower": DIM_COLUMNS[dim]["lo"], "upper_closed_source": DIM_COLUMNS[dim]["hi"]},
        "coordinate_transform": cmeta,
        "generation": {"created_at": datetime.now(timezone.utc).isoformat(), "script": "sjs_exp.data.real_geolife"},
    }
    write_meta(meta_path, meta)
    return {"dataset_id": did, "anchorbox": str(anchor_path), "meta": str(meta_path), "n_R": int(R_out.shape[0]), "n_S": int(S_out.shape[0]), "d": dim, "level": level}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build Setup-aligned GeoLife-1M workloads using user-hash alternating split and temporal-spatial stratified point selection.")
    p.add_argument("--input", required=True, help="GeoLife dataset root containing dims=*/level=* partitions")
    p.add_argument("--out-dir", type=Path, default=Path("data/real_workloads"))
    p.add_argument("--dims", default="3,4")
    p.add_argument("--levels", default="1,2,3")
    p.add_argument("--max-per-side", type=int, default=500_000)
    p.add_argument("--no-rank-compress", action="store_true")
    args = p.parse_args(argv)
    input_root = Path(args.input)
    if not input_root.exists():
        raise FileNotFoundError(input_root)
    dims = _parse_ints(args.dims)
    levels = _parse_ints(args.levels)
    for dim in dims:
        if dim not in DIM_COLUMNS:
            raise ValueError("GeoLife dims must be 3 or 4")
    for level in levels:
        if level not in LEVELS:
            raise ValueError(f"unsupported GeoLife level {level}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    generated = []
    for dim in dims:
        for level in levels:
            item = build_workload(input_root, args.out_dir, dim, level, args.max_per_side, no_rank_compress=args.no_rank_compress)
            generated.append(item)
            print(f"wrote {item['dataset_id']}: n_R={item['n_R']} n_S={item['n_S']} -> {item['anchorbox']}")
    print(json.dumps({"generated": generated}, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
