from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .box_binary import rank_compress, write_anchorbox, write_meta
from .real_common import dataframe_key_hash, numeric_summary, source_fingerprint, stable_hash_hex, value_count_dict

DEFAULT_EXPANSION_METERS: dict[str, dict[int, float]] = {
    "Residential": {1: 500, 2: 800, 3: 1000, 4: 1500},
    "Commercial": {1: 800, 2: 1000, 3: 1500, 4: 2500},
    "Public service": {1: 1000, 2: 2000, 3: 3000, 4: 5000},
    "Office": {1: 1000, 2: 2000, 3: 3000, 4: 5000},
    "Industry": {1: 2000, 2: 5000, 3: 8000, 4: 10000},
}
CANONICAL_CLASS = {
    "residential": "Residential", "commercial": "Commercial",
    "public service": "Public service", "public_service": "Public service", "public-service": "Public service",
    "office": "Office", "industry": "Industry", "industrial": "Industry",
}




def _validate_metric_crs(crs_id: str, projection_unit: str) -> dict[str, Any]:
    unit = str(projection_unit).strip().lower()
    crs = str(crs_id).strip()
    crs_l = crs.lower()
    if unit not in {"m", "meter", "meters", "metre", "metres"}:
        raise ValueError(f"CMAB builder requires a projected metric CRS; projection_unit={projection_unit!r}")
    suspicious = ["epsg:4326", "wgs84", "wgs 84", "degree", "degrees", "lonlat", "longlat", "latlon"]
    if any(x in crs_l for x in suspicious):
        raise ValueError(f"CMAB crs_id appears geographic rather than metric-projected: {crs_id!r}")
    return {"crs_id": crs, "projection_unit": projection_unit, "metric_crs_checked": True}


def _boundary_touching_diagnostic(R: np.ndarray, S: np.ndarray, *, max_pairs: int = 200_000) -> dict[str, Any]:
    """Estimate half-open-excluded boundary touches by deterministic pair sampling."""
    nR, nS = int(R.shape[0]), int(S.shape[0])
    total = nR * nS
    if total == 0:
        return {"method": "deterministic_sample", "sampled_pairs": 0, "touch_count": 0, "touch_rate": 0.0}
    P = min(int(max_pairs), total)
    rng = np.random.default_rng(int(stable_hash_hex("cmab-boundary-diagnostic", nR, nS)[:16], 16))
    if P == total and total <= max_pairs:
        idxR = np.repeat(np.arange(nR), nS)
        idxS = np.tile(np.arange(nS), nR)
        method = "exact_full_enumeration"
    else:
        idxR = rng.integers(0, nR, size=P)
        idxS = rng.integers(0, nS, size=P)
        method = "deterministic_pair_sample"
    r = R[idxR]
    s = S[idxS]
    # Boundary touch means at least one dimension has an exact upper/lower
    # equality and all other dimensions have closed-like overlap.
    rlo, rhi = r[:, :2], r[:, 2:]
    slo, shi = s[:, :2], s[:, 2:]
    closed_overlap = np.all(np.maximum(rlo, slo) <= np.minimum(rhi, shi), axis=1)
    strict_overlap = np.all(np.maximum(rlo, slo) < np.minimum(rhi, shi), axis=1)
    touch = closed_overlap & ~strict_overlap
    c = int(np.count_nonzero(touch))
    return {"method": method, "sampled_pairs": int(P), "touch_count": c, "touch_rate": float(c / max(1, P)), "max_pairs": int(max_pairs)}

def _parse_ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def _parse_names(text: str) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def _read_table(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if path.is_dir() or path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path, columns=columns)
    if path.suffix.lower() in {".csv", ".csv.gz"}:
        return pd.read_csv(path, usecols=columns)
    raise ValueError(f"unsupported CMAB input format: {path}")


def _looks_like_missing_column_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    needles = ["not in columns", "no match for field", "field named", "columns expected", "usecols"]
    return any(n in text for n in needles)


def _level_input_path(root: Path, level: int, province: str) -> Path:
    if root.is_file():
        return root
    for c in [root / f"level_{level}" / f"province={province}", root / f"level={level}" / f"province={province}", root / f"level_{level}", root / f"level={level}", root]:
        if c.exists():
            return c
    return root


def _canonical_class(value: Any) -> str:
    raw = str(value).strip()
    key = raw.lower().replace("_", " ").replace("-", " ")
    return CANONICAL_CLASS.get(key, raw)


def _stable_uid(df: pd.DataFrame, uid_col: str, base_cols: tuple[str, str, str, str], class_col: str) -> pd.Series:
    if uid_col in df.columns:
        return df[uid_col].astype(str)
    key_cols = [c for c in [class_col, *base_cols] if c in df.columns]
    return pd.Series([stable_hash_hex("cmab-generated-building-uid", tuple(row)) for row in df.loc[:, key_cols].itertuples(index=False, name=None)], index=df.index)


def _boxes_from_columns(df: pd.DataFrame, cols: tuple[str, str, str, str], name: str) -> np.ndarray:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"missing {name} columns: {missing}")
    arr = df.loc[:, list(cols)].to_numpy(dtype=np.float64, copy=True)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite coordinates")
    ok = (arr[:, 0] < arr[:, 2]) & (arr[:, 1] < arr[:, 3])
    if not np.all(ok):
        raise ValueError(f"{name} contains degenerate boxes")
    return arr


def _expanded_from_base(df: pd.DataFrame, base_cols: tuple[str, str, str, str], class_col: str, level: int) -> tuple[np.ndarray, pd.Series]:
    base = _boxes_from_columns(df, base_cols, "base AABB")
    classes = df[class_col].map(_canonical_class)
    missing = sorted(set(classes) - set(DEFAULT_EXPANSION_METERS))
    if missing:
        raise ValueError(f"unknown CMAB function classes: {missing}")
    dist = classes.map(lambda c: DEFAULT_EXPANSION_METERS[c][level]).astype(float).to_numpy(dtype=np.float64)
    exp = base.copy()
    exp[:, 0] -= dist; exp[:, 1] -= dist; exp[:, 2] += dist; exp[:, 3] += dist
    return exp, classes


def _stratified_hash_split(df: pd.DataFrame, *, uid_col: str, class_col: str, base_cols: tuple[str, str, str, str], target_R: int, target_S: int, allow_prefilter: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    if len(df) < target_R + target_S:
        raise ValueError(f"CMAB input has {len(df)} rows, need {target_R + target_S}")
    work = df.copy()
    target_total = int(target_R + target_S)
    prefilter_applied = False
    if len(work) > target_total:
        if not allow_prefilter:
            raise ValueError(
                f"CMAB input has {len(work)} rows, but Setup-aligned CMAB expects exactly "
                f"target_R+target_S={target_total}. Refusing to silently prefilter; pass "
                "allow_prefilter=True / --allow-prefilter only for an explicitly different dry-run workload."
            )
        work["__prefilter_hash"] = [stable_hash_hex("cmab-guangdong-target-prefix", x) for x in work[uid_col].astype(str)]
        work = work.sort_values("__prefilter_hash", kind="mergesort").head(target_total).copy()
        prefilter_applied = True
    base = _boxes_from_columns(work, base_cols, "base AABB")
    work["__function_class_canonical"] = work[class_col].map(_canonical_class)
    work["__tile_x_10km"] = np.floor(((base[:, 0] + base[:, 2]) * 0.5) / 10000.0).astype(np.int64)
    work["__tile_y_10km"] = np.floor(((base[:, 1] + base[:, 3]) * 0.5) / 10000.0).astype(np.int64)
    strata_cols = ["__function_class_canonical", "__tile_x_10km", "__tile_y_10km"]
    counts = work.groupby(strata_cols, dropna=False).size().rename("n").reset_index()
    counts["q0"] = counts["n"] // 2
    deficit = int(target_R - counts["q0"].sum())
    odd = counts[counts["n"] % 2 == 1].copy()
    if deficit < 0 or deficit > len(odd):
        raise ValueError("largest-remainder CMAB split cannot meet requested target_R")
    odd["h"] = [stable_hash_hex("cmab-stratum", tuple(row)) for row in odd[strata_cols].itertuples(index=False, name=None)]
    add_keys = set(tuple(row) for row in odd.sort_values("h", kind="mergesort").head(deficit)[strata_cols].itertuples(index=False, name=None))
    quotas = {}
    for _, row in counts.iterrows():
        key = tuple(row[c] for c in strata_cols)
        quotas[key] = int(row["n"] // 2 + (1 if key in add_keys else 0))
    work["__building_hash"] = [stable_hash_hex("cmab-building-split", x) for x in work[uid_col].astype(str)]
    R_idx: list[int] = []
    S_idx: list[int] = []
    for key, g in work.groupby(strata_cols, sort=False, dropna=False):
        key_t = key if isinstance(key, tuple) else (key,)
        sorted_g = g.sort_values("__building_hash", kind="mergesort")
        q = quotas[key_t]
        R_idx.extend([int(i) for i in sorted_g.index[:q]])
        S_idx.extend([int(i) for i in sorted_g.index[q:]])
    R_df = work.loc[R_idx].copy().reset_index(drop=True)
    S_df = work.loc[S_idx].copy().reset_index(drop=True)
    if len(R_df) != target_R or len(S_df) != target_S:
        raise AssertionError(f"bad CMAB split sizes R={len(R_df)} S={len(S_df)}")
    r_set = set(R_idx)
    per_tile = []
    for _, g in work.groupby(["__tile_x_10km", "__tile_y_10km"], sort=False):
        r = int(sum(i in r_set for i in g.index))
        per_tile.append(r - (len(g) - r))
    meta = {
        "method": "cmab_stratified_hash_tile_10km",
        "target_R": int(target_R), "target_S": int(target_S),
        "strata_count": int(len(counts)), "odd_strata_count": int(len(odd)),
        "largest_remainder_extra_R_strata": int(deficit),
        "function_class_counts_R": value_count_dict(R_df["__function_class_canonical"]),
        "function_class_counts_S": value_count_dict(S_df["__function_class_canonical"]),
        "tile_count_balance": numeric_summary(per_tile),
        "selected_subset_hash": {"R": dataframe_key_hash(R_df, [uid_col]), "S": dataframe_key_hash(S_df, [uid_col])},
        "hash_salts": (["cmab-guangdong-target-prefix"] if prefilter_applied else []) + ["cmab-stratum", "cmab-building-split"],
        "source_rows_before_prefilter": int(len(df)),
        "source_rows_used_for_split": int(len(work)),
        "prefilter_applied": bool(prefilter_applied),
        "prefilter_allowed": bool(allow_prefilter),
        "prefilter_method": "stable_hash_prefix_to_target_total_explicit_allow_prefilter" if prefilter_applied else None,
        "workload_definition_warning": "prefiltered_dry_run_not_setup_cmab_1m" if prefilter_applied else None,
    }
    return R_df, S_df, meta




def build_cmab_level(input_root: Path, out_dir: Path, *, level: int, province: str, dataset_prefix: str, uid_col: str, class_col: str, base_cols: tuple[str, str, str, str], expanded_cols: tuple[str, str, str, str] | None, target_R: int, target_S: int, crs_id: str, projection_unit: str, no_rank_compress: bool, allow_unknown_crs: bool = False, allow_prefilter: bool = False) -> dict[str, Any]:
    crs_meta = _validate_metric_crs(crs_id, projection_unit)
    if not allow_unknown_crs and str(crs_id).upper().startswith("UNKNOWN"):
        raise ValueError("CMAB builder requires a CRS id/proj string; pass --allow-unknown-crs only for dry-run fixtures")
    source_path = _level_input_path(input_root, level, province)
    needed = set(base_cols) | {class_col, uid_col, "province", "level"}
    if expanded_cols is not None:
        needed |= set(expanded_cols)
    fallback_reason = None
    try:
        df = _read_table(source_path, sorted(needed))
    except Exception as ex:
        # If the upstream file lacks a stable uid column, read all columns so
        # _stable_uid can synthesize deterministic ids from geometry/class
        # fields.  Other missing required columns are caught immediately after
        # the fallback read, so schema errors are not silently swallowed.
        if not _looks_like_missing_column_error(ex):
            raise
        fallback_reason = f"column_projection_failed:{type(ex).__name__}"
        df = _read_table(source_path, None)
    if "province" in df.columns:
        df = df[df["province"].astype(str).str.lower() == province.lower()].copy()
    if "level" in df.columns:
        vals = set(int(x) for x in df["level"].dropna().unique())
        if vals and vals != {level}:
            df = df[df["level"] == level].copy()
    required_after_fallback = set(base_cols) | {class_col}
    missing_after_fallback = sorted(c for c in required_after_fallback if c not in df.columns)
    if missing_after_fallback:
        raise ValueError(f"CMAB input missing required columns after fallback read: {missing_after_fallback}")
    if df.empty:
        raise ValueError(f"no CMAB rows found for level={level}, province={province}")
    df = df.copy(); df[uid_col] = _stable_uid(df, uid_col, base_cols, class_col)
    R_df, S_df, split_meta = _stratified_hash_split(df, uid_col=uid_col, class_col=class_col, base_cols=base_cols, target_R=target_R, target_S=target_S, allow_prefilter=allow_prefilter)
    if expanded_cols is not None and all(c in R_df.columns for c in expanded_cols):
        R = _boxes_from_columns(R_df, expanded_cols, "R expanded AABB")
        expansion_source = {"type": "input_expanded_columns", "columns": list(expanded_cols)}
    else:
        R, _ = _expanded_from_base(R_df, base_cols, class_col, level)
        expansion_source = {"type": "computed_from_function_class_level", "table_meters": DEFAULT_EXPANSION_METERS}
    S = _boxes_from_columns(S_df, base_cols, "S base AABB")
    R_out, S_out, cmeta = (R.astype(np.float32), S.astype(np.float32), {"type": "float32_direct"}) if no_rank_compress else rank_compress(R, S)
    did = f"{dataset_prefix}_level{level}"
    out_dir.mkdir(parents=True, exist_ok=True)
    anchor_path = out_dir / f"{did}.anchorbox"; meta_path = out_dir / f"{did}.meta.json"
    write_anchorbox(anchor_path, R_out, S_out)
    base_R = _boxes_from_columns(R_df, base_cols, "R base AABB"); base_S = _boxes_from_columns(S_df, base_cols, "S base AABB")
    meta = {
        "dataset_id": did, "dataset_type": "real", "source": "CMAB", "real_dataset": "CMAB-1M", "workload": "CMAB-R1",
        "province": province, "level": int(level), "n_R": int(R_out.shape[0]), "n_S": int(S_out.shape[0]), "d": 2,
        "subset_id": None, "stratification_id": "function_class_tile_10km",
        "t_default": 100000, "interval_semantics": "half_open_strict",
        "relation_semantics": {"R": "level expanded AABBs for hash-stratified B_R buildings", "S": "base AABBs for hash-stratified B_S buildings"},
        "split_method": split_meta["method"], "split": split_meta,
        "function_class_counts_R/S": {"R": split_meta["function_class_counts_R"], "S": split_meta["function_class_counts_S"]},
        "tile_count_balance": split_meta["tile_count_balance"],
        "aabb_area_summary_R/S": {"R_base": numeric_summary((base_R[:,2]-base_R[:,0])*(base_R[:,3]-base_R[:,1])), "S_base": numeric_summary((base_S[:,2]-base_S[:,0])*(base_S[:,3]-base_S[:,1])), "R_expanded": numeric_summary((R[:,2]-R[:,0])*(R[:,3]-R[:,1]))},
        "boundary_touching_diagnostic": _boundary_touching_diagnostic(R, S),
        "expansion_distance": expansion_source, "cmab_crs": crs_id, "crs_id": crs_id, "projection_unit": projection_unit, "crs_validation": crs_meta | {"requires_metric_crs": True, "crs_id_is_placeholder": crs_id.upper().startswith("UNKNOWN")},
        "source_input": str(source_path), "source_fingerprint": source_fingerprint(source_path), "source_rows_after_filters": int(len(df)),
        "column_projection_fallback_reason": fallback_reason,
        "coordinate_transform": cmeta, "columns": {"base": list(base_cols), "function_class": class_col, "uid": uid_col},
        "coordinate_semantics": {"input_columns_unit": projection_unit, "requires_metric_projected_crs": True, "aabb_interpretation": "axis_aligned_metric_boxes"},
        "generation": {"created_at": datetime.now(timezone.utc).isoformat(), "script": "sjs_exp.data.real_cmab"},
    }
    write_meta(meta_path, meta)
    return {"dataset_id": did, "anchorbox": str(anchor_path), "meta": str(meta_path), "n_R": int(R_out.shape[0]), "n_S": int(S_out.shape[0])}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build Setup-aligned CMAB-1M workloads.")
    p.add_argument("--input", required=True); p.add_argument("--out-dir", type=Path, default=Path("data/real_workloads"))
    p.add_argument("--dataset-prefix", default="CMAB_1M"); p.add_argument("--province", default="guangdong"); p.add_argument("--levels", default="1,2,3,4")
    p.add_argument("--uid-col", default="building_uid"); p.add_argument("--function-class-col", default="function_class")
    p.add_argument("--base-cols", default="xmin,ymin,xmax,ymax"); p.add_argument("--expanded-cols", default="")
    p.add_argument("--target-R", type=int, default=471_643); p.add_argument("--target-S", type=int, default=471_642)
    p.add_argument("--crs-id", default="UNKNOWN_METRIC_CRS"); p.add_argument("--projection-unit", default="meter"); p.add_argument("--no-rank-compress", action="store_true"); p.add_argument("--allow-unknown-crs", action="store_true", help="allow UNKNOWN CRS only for synthetic fixtures/dry runs"); p.add_argument("--allow-prefilter", action="store_true", help="permit stable hash prefiltering when input exceeds target size; marks workload as a dry-run variant, not Setup CMAB-1M")
    args = p.parse_args(argv)
    base_cols = tuple(_parse_names(args.base_cols)); expanded_names = _parse_names(args.expanded_cols); expanded_cols = tuple(expanded_names) if expanded_names else None
    if len(base_cols) != 4 or (expanded_cols is not None and len(expanded_cols) != 4):
        raise ValueError("base/expanded column lists must contain four names")
    generated = []
    for lev in _parse_ints(args.levels):
        item = build_cmab_level(Path(args.input), args.out_dir, level=lev, province=args.province, dataset_prefix=args.dataset_prefix, uid_col=args.uid_col, class_col=args.function_class_col, base_cols=base_cols, expanded_cols=expanded_cols, target_R=args.target_R, target_S=args.target_S, crs_id=args.crs_id, projection_unit=args.projection_unit, no_rank_compress=args.no_rank_compress, allow_unknown_crs=args.allow_unknown_crs, allow_prefilter=args.allow_prefilter)
        generated.append(item); print(f"wrote {item['dataset_id']}: n_R={item['n_R']} n_S={item['n_S']} -> {item['anchorbox']}")
    print({"generated": generated})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
