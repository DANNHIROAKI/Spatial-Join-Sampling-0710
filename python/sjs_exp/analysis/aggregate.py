from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


OK_STATUSES = {"OK", "EMPTY-JOIN"}
INVALID_STATUSES = {"COUNT-MISMATCH", "MEMBERSHIP-MISMATCH"}
ANCHOR_ALGORITHMS = {"AS", "AC", "ANCHOR-Streaming", "ANCHOR-Compiled"}
EXPECTED_ANCHOR_IMPL_PROFILE = "unified-simple-correctness-first"
EXPECTED_ANCHOR_COMPLEXITY_PROFILE = "correct_iid_uniform_not_routetree_optimized"


def _jsonable(value: Any) -> Any:
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    try:
        item = value.item()  # type: ignore[attr-defined]
        if item is not value:
            return _jsonable(item)
    except Exception:
        pass
    return value


def _present(value: Any) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except Exception:
        pass
    return str(value) != ""


def join_instance_key(row: dict[str, Any]) -> str:
    """Stable key for the immutable join instance whose exact W is fixed.

    The exact join size does not depend on algorithm, timing-vs-memory mode,
    requested sample count ``t``, sample seed, process repeat id, or run_group_id.
    Synthetic data seeds remain distinct because the planner includes the seed in
    ``dataset_identity_key``/``dataset_id``.
    """
    if _present(row.get("dataset_identity_key")):
        return f"planner:{row['dataset_identity_key']}"

    dataset_type = str(row.get("dataset_type") or "").lower()
    if dataset_type == "synthetic":
        fields = [
            "dataset_type", "dataset_id", "dataset_path", "d", "N", "n_R", "n_S",
            "alpha_target", "shape_sigma", "data_seed", "synthetic_meta_path", "synthetic_meta_sha256",
            "synthetic_generation_config_sha256", "synthetic_artifact_config_hash",
            "synthetic_anchorbox_sha256", "anchorbox_sha256",
        ]
    elif dataset_type == "real":
        fields = [
            "dataset_type", "dataset_id", "dataset_path", "d", "real_dataset", "level", "subset_id",
            "real_meta_path", "real_meta_sha256", "real_meta_present",
            "real_source_fingerprint_sha256", "source_fingerprint_sha256",
            "real_coordinate_transform_type", "coordinate_transform_type",
            "real_interval_semantics", "real_workload_meta_key",
            "selected_subset_hash_sha256", "coordinate_transform_sha256",
        ]
    else:
        fields = ["dataset_type", "dataset_id", "dataset_path", "d", "N", "n_R", "n_S", "data_seed"]
    obj = {k: _jsonable(row.get(k)) for k in fields if k in row}
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _read_jsonl(path: Path) -> pd.DataFrame:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit("no rows")
    df = pd.DataFrame(rows)
    if "measurement_mode" not in df.columns:
        df["measurement_mode"] = "time"
    df["measurement_mode"] = df["measurement_mode"].replace({"timing": "time"}).fillna("time")
    return df


def _status_col(df: pd.DataFrame) -> str:
    return "status_final" if "status_final" in df.columns else "status"


def _group_cols(df: pd.DataFrame) -> list[str]:
    wanted = [
        "experiment_id", "dataset_type", "dataset_id", "dataset_identity_key", "workload_identity_key",
        "N", "d", "t", "alpha_target", "shape_sigma",
        "real_dataset", "level", "subset_id", "algorithm", "method",
        "anchor_impl_profile", "complexity_claim_profile",
        "real_meta_path", "real_meta_sha256", "real_meta_present", "real_source", "real_source_input",
        "real_source_fingerprint_sha256", "source_fingerprint_sha256",
        "real_coordinate_transform_type", "coordinate_transform_type", "coordinate_transform_sha256",
        "real_interval_semantics", "real_workload_definition_warning", "real_workload_meta_key",
        "selected_subset_hash_sha256", "crs_id", "projection_unit", "split_method", "stratification_id",
        "image_shard_id", "proposal_split_method",
    ]
    return [c for c in wanted if c in df.columns]


def _with_join_instance_key(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["join_instance_key"] = [join_instance_key(r) for r in out.to_dict(orient="records")]
    return out


def _write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)


def _append_rows(base: pd.DataFrame, addition: pd.DataFrame) -> pd.DataFrame:
    """Append rejection diagnostics without pandas' all-empty concat ambiguity."""
    if addition.empty:
        return base
    if base.empty:
        # Keep the union of columns but avoid the FutureWarning from concatenating
        # an all-NA/empty frame with real rows.
        cols = list(dict.fromkeys([*base.columns.tolist(), *addition.columns.tolist()]))
        return addition.reindex(columns=cols).copy()
    return pd.concat([base, addition], ignore_index=True, sort=False)


def _sidecar(path: Path, stem_suffix: str) -> Path:
    suffix = ".parquet" if path.suffix.lower() == ".parquet" else ".csv"
    return path.with_suffix(stem_suffix + suffix)


def _safe_median(s: pd.Series):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return float(s.median()) if not s.empty else None


def _safe_max(s: pd.Series):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return float(s.max()) if not s.empty else None


def _sorted_w_values(g: pd.DataFrame, status_col: str) -> list[int]:
    good = g[g[status_col].isin(OK_STATUSES)]
    if "W" not in good.columns:
        return []
    return sorted(set(int(x) for x in pd.to_numeric(good["W"], errors="coerce").dropna().tolist()))


COUNT_MISMATCH_COLUMNS = [
    "scope", "run_group_id", "run_group_ids", "W_values", "num_rows", "reason",
    "excluded_from_aggregation", "join_instance_key", "dataset_type", "dataset_id",
    "dataset_path", "dataset_identity_key", "d", "real_dataset", "level", "subset_id",
    "data_seed",
]


def _detect_count_mismatches(df: pd.DataFrame, status_col: str) -> pd.DataFrame:
    if "W" not in df.columns:
        return pd.DataFrame(columns=COUNT_MISMATCH_COLUMNS)
    rows: list[dict[str, Any]] = []
    internally_bad_run_groups: set[str] = set()

    if "run_group_id" in df.columns:
        for rg, g in df.groupby("run_group_id", dropna=False):
            w_values = _sorted_w_values(g, status_col)
            if len(w_values) > 1:
                internally_bad_run_groups.add(str(rg))
                rows.append({
                    "scope": "run_group_time_memory",
                    "run_group_id": rg,
                    "W_values": w_values,
                    "num_rows": int(len(g)),
                    "reason": "W_MISMATCH_WITHIN_RUN_GROUP",
                    "excluded_from_aggregation": True,
                })

    cross_df = df
    if internally_bad_run_groups and "run_group_id" in df.columns:
        cross_df = df[~df["run_group_id"].astype(str).isin(internally_bad_run_groups)].copy()
    if not cross_df.empty:
        cross_df = _with_join_instance_key(cross_df)
        for key, g in cross_df.groupby("join_instance_key", dropna=False):
            w_values = _sorted_w_values(g, status_col)
            if len(w_values) <= 1:
                continue
            run_groups = sorted(set(str(x) for x in g.get("run_group_id", pd.Series(dtype=object)).dropna().tolist()))
            first = g.iloc[0].to_dict()
            row = {
                "dataset_type": first.get("dataset_type"),
                "dataset_id": first.get("dataset_id"),
                "dataset_path": first.get("dataset_path"),
                "dataset_identity_key": first.get("dataset_identity_key"),
                "d": first.get("d"),
                "real_dataset": first.get("real_dataset"),
                "level": first.get("level"),
                "subset_id": first.get("subset_id"),
                "data_seed": first.get("data_seed"),
                "join_instance_key": key,
                "scope": "join_instance_cross_algorithm_t_or_repeat",
                "run_group_id": ",".join(run_groups) if run_groups else None,
                "run_group_ids": run_groups,
                "W_values": w_values,
                "num_rows": int(len(g)),
                "reason": "W_MISMATCH_FOR_SAME_JOIN_INSTANCE",
                "excluded_from_aggregation": True,
            }
            rows.append(row)
    if not rows:
        return pd.DataFrame(columns=[
            "scope", "run_group_id", "run_group_ids", "W_values", "num_rows",
            "reason", "excluded_from_aggregation", "join_instance_key",
        ])
    return pd.DataFrame(rows, columns=COUNT_MISMATCH_COLUMNS)


def _invalid_run_groups(df: pd.DataFrame, status_col: str, mismatch: pd.DataFrame) -> set[str]:
    if "run_group_id" not in df.columns:
        return set()
    invalid: set[str] = set(str(x) for x in df.loc[df[status_col].isin(INVALID_STATUSES), "run_group_id"].dropna().tolist())
    if not mismatch.empty:
        if "run_group_ids" in mismatch.columns:
            for value in mismatch["run_group_ids"].dropna().tolist():
                if isinstance(value, list):
                    invalid.update(str(x) for x in value)
        if "run_group_id" in mismatch.columns:
            for value in mismatch["run_group_id"].dropna().tolist():
                for part in str(value).split(","):
                    if part:
                        invalid.add(part)
    return invalid


def _uncertified_synthetic_rows(df: pd.DataFrame) -> pd.DataFrame:
    if "dataset_type" not in df.columns:
        return pd.DataFrame(columns=df.columns)
    syn_mask = df["dataset_type"].astype(str).str.lower().eq("synthetic")
    if not syn_mask.any():
        return pd.DataFrame(columns=df.columns)
    if "alacarte_formal_density_certificate" not in df.columns:
        bad = df[syn_mask].copy()
    else:
        def _is_certified_value(x: object) -> bool:
            try:
                if pd.isna(x):
                    return False
            except Exception:
                pass
            if isinstance(x, bool):
                return x
            if isinstance(x, (int, float)):
                return float(x) == 1.0
            return str(x).strip().lower() in {"1", "1.0", "true", "yes"}

        cert_bool = df["alacarte_formal_density_certificate"].map(_is_certified_value)
        bad = df[syn_mask & ~cert_bool].copy()
    if not bad.empty:
        bad["aggregation_excluded_reason"] = "uncertified_synthetic_alacarte_dataset"
    return bad


def _anchor_mask(df: pd.DataFrame, status_col: str) -> pd.Series:
    method_col = df.get("method", pd.Series(index=df.index, dtype=object)).astype(str)
    alg_col = df.get("algorithm", pd.Series(index=df.index, dtype=object)).astype(str)
    anchor_impl_col = df.get("anchor_implementation", pd.Series(index=df.index, dtype=object)).astype(str)
    mask = method_col.eq("ANCHOR") | alg_col.isin(ANCHOR_ALGORITHMS) | anchor_impl_col.str.startswith("ANCHOR-")
    return mask & df[status_col].isin(OK_STATUSES)


def _anchor_profile_rows(df: pd.DataFrame, status_col: str) -> pd.DataFrame:
    mask = _anchor_mask(df, status_col)
    columns = list(df.columns) + [
        "anchor_profile_status", "expected_anchor_impl_profile", "expected_complexity_claim_profile",
    ]
    if not mask.any():
        return pd.DataFrame(columns=columns)
    out = df[mask].copy()
    impl = out.get("anchor_impl_profile", pd.Series(index=out.index, dtype=object)).astype(str)
    comp = out.get("complexity_claim_profile", pd.Series(index=out.index, dtype=object)).astype(str)
    ok = (impl == EXPECTED_ANCHOR_IMPL_PROFILE) & (comp == EXPECTED_ANCHOR_COMPLEXITY_PROFILE)
    out["anchor_profile_status"] = ["OK" if bool(x) else "MISMATCH_OR_MISSING" for x in ok.tolist()]
    out["expected_anchor_impl_profile"] = EXPECTED_ANCHOR_IMPL_PROFILE
    out["expected_complexity_claim_profile"] = EXPECTED_ANCHOR_COMPLEXITY_PROFILE
    return out.reindex(columns=columns)


def _bad_anchor_profile_rows(df: pd.DataFrame, status_col: str) -> pd.DataFrame:
    method_col = df.get("method", pd.Series(index=df.index, dtype=object)).astype(str)
    anchor_mask = _anchor_mask(df, status_col)
    if not anchor_mask.any():
        return pd.DataFrame(columns=df.columns)
    impl = df.get("anchor_impl_profile", pd.Series(index=df.index, dtype=object)).astype(str)
    comp = df.get("complexity_claim_profile", pd.Series(index=df.index, dtype=object)).astype(str)
    bad = df[anchor_mask & ((impl != EXPECTED_ANCHOR_IMPL_PROFILE) | (comp != EXPECTED_ANCHOR_COMPLEXITY_PROFILE))].copy()
    if not bad.empty:
        bad["aggregation_excluded_reason"] = "missing_or_unexpected_anchor_implementation_profile"
        bad["expected_anchor_impl_profile"] = EXPECTED_ANCHOR_IMPL_PROFILE
        bad["expected_complexity_claim_profile"] = EXPECTED_ANCHOR_COMPLEXITY_PROFILE
    return bad


def _reject_by_run_group(df_for_agg: pd.DataFrame, bad_rows: pd.DataFrame, reason: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    if bad_rows.empty:
        return df_for_agg, pd.DataFrame(columns=df_for_agg.columns)
    reason_by_rg: dict[str, Any] = {}
    if "run_group_id" in bad_rows.columns and "run_group_id" in df_for_agg.columns:
        bad_rg = set(str(x) for x in bad_rows["run_group_id"].dropna().tolist())
        mask = df_for_agg["run_group_id"].astype(str).isin(bad_rg)
        if "aggregation_excluded_reason" in bad_rows.columns:
            reason_by_rg = (
                bad_rows.dropna(subset=["run_group_id"])
                .assign(run_group_id=lambda x: x["run_group_id"].astype(str))
                .groupby("run_group_id")["aggregation_excluded_reason"]
                .first()
                .to_dict()
            )
    else:
        mask = df_for_agg.index.isin(bad_rows.index)
    rejected = df_for_agg[mask].copy()
    if reason_by_rg and "run_group_id" in rejected.columns:
        rejected["aggregation_excluded_reason"] = rejected["run_group_id"].astype(str).map(reason_by_rg).fillna(reason)
    else:
        rejected["aggregation_excluded_reason"] = reason
    return df_for_agg[~mask].copy(), rejected


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Aggregate experiment rows with hard correctness/provenance exclusion gates.")
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--allow-count-mismatch", action="store_true", help="write mismatch diagnostics but do not exclude mismatched run groups")
    p.add_argument("--allow-uncertified-synthetic", action="store_true", help="include synthetic rows without an explicit Alacarte formal-density certificate; debug only")
    p.add_argument("--allow-anchor-profile-mismatch", action="store_true", help="debug only: include ANCHOR rows missing the explicit correctness-first implementation profile")
    p.add_argument("--allow-missing-anchor-profile", action="store_true", help=argparse.SUPPRESS)  # backward-compatible alias
    args = p.parse_args(argv)

    df = _read_jsonl(args.raw)
    status_col = _status_col(df)
    group_cols = _group_cols(df)

    mismatch = _detect_count_mismatches(df, status_col)
    anchor_profile = _anchor_profile_rows(df, status_col)
    anchor_profile_bad = _bad_anchor_profile_rows(df, status_col)
    invalid_run_groups = set() if args.allow_count_mismatch else _invalid_run_groups(df, status_col, mismatch)

    rejected = pd.DataFrame(columns=list(df.columns) + ["aggregation_excluded_reason"])
    df_for_agg = df.copy()

    if not args.allow_uncertified_synthetic:
        df_for_agg, rej = _reject_by_run_group(
            df_for_agg,
            _uncertified_synthetic_rows(df_for_agg),
            "uncertified_synthetic_alacarte_dataset",
        )
        rejected = _append_rows(rejected, rej)

    if not (args.allow_anchor_profile_mismatch or args.allow_missing_anchor_profile):
        df_for_agg, rej = _reject_by_run_group(
            df_for_agg,
            anchor_profile_bad,
            "missing_or_unexpected_anchor_implementation_profile",
        )
        rejected = _append_rows(rejected, rej)

    if invalid_run_groups and "run_group_id" in df_for_agg.columns:
        mask = df_for_agg["run_group_id"].astype(str).isin(invalid_run_groups)
        rejected = _append_rows(rejected, df_for_agg[mask].assign(aggregation_excluded_reason="count_or_membership_mismatch"))
        df_for_agg = df_for_agg[~mask].copy()

    time_df = df_for_agg[(df_for_agg["measurement_mode"] == "time") & (df_for_agg[status_col].isin(OK_STATUSES))].copy()
    mem_df = df_for_agg[(df_for_agg["measurement_mode"] == "memory") & (df_for_agg[status_col].isin(OK_STATUSES))].copy()

    time_group_cols = [c for c in group_cols if c != "run_group_id"]
    for col in ["E2ETime", "CountTime", "SampleTime", "W", "alpha_realized"]:
        if col in time_df.columns:
            time_df[col] = pd.to_numeric(time_df[col], errors="coerce")
    if time_df.empty:
        time_agg = pd.DataFrame(columns=time_group_cols)
    else:
        time_agg = time_df.groupby(time_group_cols, dropna=False).agg(
            mean_E2ETime=("E2ETime", "mean"),
            std_E2ETime=("E2ETime", "std"),
            median_E2ETime=("E2ETime", "median"),
            mean_CountTime=("CountTime", "mean"),
            mean_SampleTime=("SampleTime", "mean"),
            mean_W=("W", "mean"),
            mean_alpha_realized=("alpha_realized", "mean"),
            num_time_OK=(status_col, "size"),
        ).reset_index()

    mem_group_cols = [c for c in time_group_cols if c in mem_df.columns]
    for col in ["PeakRSS", "CountPeakRSS", "SamplePeakRSS", "RSSAfterCount", "OSMaxRSS", "ProcfsVmHWM"]:
        if col in mem_df.columns:
            mem_df[col] = pd.to_numeric(mem_df[col], errors="coerce")
    if mem_df.empty:
        mem_agg = pd.DataFrame(columns=mem_group_cols)
    else:
        mem_spec: dict[str, Any] = {"num_memory_OK": (status_col, "size")}
        if "PeakRSS" in mem_df.columns:
            mem_spec["median_PeakRSS"] = ("PeakRSS", _safe_median)
            mem_spec["max_PeakRSS"] = ("PeakRSS", _safe_max)
        for src, dst in [
            ("CountPeakRSS", "median_CountPeakRSS"),
            ("SamplePeakRSS", "median_SamplePeakRSS"),
            ("RSSAfterCount", "median_RSSAfterCount"),
            ("OSMaxRSS", "median_OSMaxRSS"),
            ("ProcfsVmHWM", "median_ProcfsVmHWM"),
        ]:
            if src in mem_df.columns:
                mem_spec[dst] = (src, _safe_median)
        mem_agg = mem_df.groupby(mem_group_cols, dropna=False).agg(**mem_spec).reset_index()

    if not time_agg.empty and not mem_agg.empty:
        merged = time_agg.merge(mem_agg, on=mem_group_cols, how="outer")
    elif not time_agg.empty:
        merged = time_agg
    else:
        merged = mem_agg

    status_group_cols = list(dict.fromkeys([c for c in time_group_cols if c in df.columns] + ["measurement_mode", status_col]))
    status = df.groupby(status_group_cols, dropna=False).size().rename("num_status").reset_index()
    _write(merged, args.out)
    _write(status, _sidecar(args.out, ".status"))
    _write(mismatch, _sidecar(args.out, ".count_mismatch"))
    _write(anchor_profile, _sidecar(args.out, ".anchor_profile"))
    _write(rejected, _sidecar(args.out, ".rejected"))
    _write(rejected, _sidecar(args.out, ".aggregation_rejected"))
    print(f"wrote {args.out}; excluded {len(rejected)} raw rows from {len(invalid_run_groups)} invalid run_group_id values")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
