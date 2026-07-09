from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from .algorithms import algorithms_for_dimension
from .seeds import stable_u64

DEFAULT_TIMEOUT_SEC = 15 * 60
DEFAULT_MEMORY_CAP_FRACTION = 0.8
DEFAULT_SAMPLE_CHUNK_SIZE = 2_000_000


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def fmt(x: float) -> str:
    return ("%g" % x).replace(".", "p").replace("-", "m")


def syn_dataset_id(group: str, N: int, d: int, alpha: float, shape_sigma: float, seed: int) -> str:
    return f"{group}_N{N}_d{d}_alpha{fmt(alpha)}_shape{fmt(shape_sigma)}_seed{seed}"


def run_group_id(*parts: object) -> str:
    return "rg_" + format(stable_u64(*parts), "016x")


def _stable_json_sha256(obj: Any) -> str:
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _file_sha256(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _compact_json(obj: Any) -> str | None:
    if obj is None:
        return None
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":"))


def _load_synthetic_meta(data_path: Path, *, require_certified: bool) -> dict[str, Any]:
    """Load Alacarte side metadata and enforce the formal-density gate."""
    meta_path = data_path.with_suffix(".meta.json")
    if require_certified and not data_path.exists():
        raise FileNotFoundError(
            f"missing synthetic dataset {data_path}; generate the Alacarte .anchorbox before planning, "
            "or pass --allow-uncertified-debug-datasets only for non-official dry-run plans"
        )
    if not meta_path.exists():
        if require_certified:
            raise FileNotFoundError(
                f"missing synthetic metadata for {data_path}; generate the Alacarte dataset before planning, "
                "or pass --allow-uncertified-debug-datasets only for non-official debug runs"
            )
        return {
            "synthetic_meta_path": str(meta_path),
            "synthetic_meta_sha256": None,
            "synthetic_generation_config_sha256": None,
            "synthetic_artifact_config_hash": None,
            "synthetic_anchorbox_sha256": None,
            "anchorbox_sha256": None,
            "alacarte_formal_density_certificate": None,
            "alacarte_certificate_status": None,
            "alacarte_output_mode": None,
            "alacarte_report_semantics": None,
            "alacarte_status": None,
        }
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    def _is_true(x: object) -> bool:
        if isinstance(x, bool):
            return x
        if isinstance(x, (int, float)):
            return float(x) == 1.0
        return str(x).strip().lower() in {"1", "1.0", "true", "yes"}

    certified = _is_true(meta.get("alacarte_formal_density_certificate", meta.get("formal_density_certificate", False)))
    if require_certified and not certified:
        raise ValueError(
            f"synthetic dataset {data_path} is not formally certified by Alacarte "
            f"(meta={meta_path}, status={meta.get('alacarte_status')!r}); refusing to include it in an official plan"
        )
    actual_anchorbox_sha256 = _file_sha256(data_path) if data_path.exists() else None
    meta_anchorbox_sha256 = meta.get("anchorbox_sha256") or actual_anchorbox_sha256
    artifact_config_hash = meta.get("artifact_config_hash") or meta.get("generation_config_sha256")
    return {
        "synthetic_meta_path": str(meta_path),
        "synthetic_meta_sha256": _file_sha256(meta_path),
        "synthetic_generation_config_sha256": meta.get("generation_config_sha256"),
        "synthetic_artifact_config_hash": artifact_config_hash,
        "synthetic_anchorbox_sha256": meta_anchorbox_sha256,
        "anchorbox_sha256": meta_anchorbox_sha256,
        "alacarte_formal_density_certificate": certified,
        "alacarte_certificate_status": meta.get("alacarte_certificate_status"),
        "alacarte_output_mode": meta.get("alacarte_output_mode"),
        "alacarte_report_semantics": meta.get("alacarte_report_semantics"),
        "alacarte_status": meta.get("alacarte_status"),
    }


def _load_real_meta(data_path: Path, *, require_metadata: bool = True) -> dict[str, Any]:
    """Load compact real-workload sidecar provenance for plan/raw rows.

    Missing sidecars are represented explicitly so plans can still be drafted
    before local real datasets are generated.  Present sidecars contribute stable
    hashes and Setup-level semantics without copying huge manifests into every raw
    row.
    """
    meta_path = data_path.with_suffix(".meta.json")
    if not meta_path.exists():
        if require_metadata:
            raise FileNotFoundError(
                f"missing real workload metadata {meta_path}; build the real .anchorbox/.meta.json pair before "
                "official planning, or pass --allow-missing-real-metadata only for non-official dry-run plans"
            )
        return {
            "real_meta_present": False,
            "real_meta_path": str(meta_path),
            "real_meta_sha256": None,
            "source_fingerprint_sha256": None,
            "real_source_fingerprint_sha256": None,
            "selected_subset_hash_sha256": None,
            "real_selected_subset_hash": None,
            "selected_subset_hash_R": None,
            "selected_subset_hash_S": None,
            "coordinate_transform_sha256": None,
            "coordinate_transform_type": None,
            "real_coordinate_transform_type": None,
            "real_source_input": None,
            "real_source_fingerprint_compact": None,
            "real_interval_semantics": None,
            "real_source_interval_semantics": None,
            "real_interval_conversion": None,
            "real_workload_from_meta": None,
            "real_relation_semantics": None,
        }
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    source_fp = meta.get("source_fingerprint")
    selected = meta.get("selected_subset_hash")
    coord = meta.get("coordinate_transform")
    compact_source = None
    if isinstance(source_fp, dict):
        compact_source = {
            k: source_fp.get(k)
            for k in ["path", "exists", "kind", "num_files_recorded", "truncated", "stat_manifest_sha256"]
            if k in source_fp
        }
    source_fingerprint_hash = _stable_json_sha256(source_fp) if source_fp is not None else None
    selected_subset_hash = _stable_json_sha256(selected) if selected is not None else None
    coord_hash = _stable_json_sha256(coord) if coord is not None else None
    coord_type = coord.get("type") if isinstance(coord, dict) else None
    out: dict[str, Any] = {
        "real_meta_present": True,
        "real_meta_path": str(meta_path),
        "real_meta_sha256": _file_sha256(meta_path),
        "real_meta_dataset_id": meta.get("dataset_id"),
        "real_source_input": meta.get("source_input") or meta.get("source_root"),
        "source_fingerprint_sha256": source_fingerprint_hash,
        "real_source_fingerprint_sha256": source_fingerprint_hash,
        "real_source_fingerprint_compact": _compact_json(compact_source),
        "selected_subset_hash_sha256": selected_subset_hash,
        "real_selected_subset_hash": selected_subset_hash,
        "selected_subset_hash_R": selected.get("R") if isinstance(selected, dict) else None,
        "selected_subset_hash_S": selected.get("S") if isinstance(selected, dict) else None,
        "coordinate_transform_sha256": coord_hash,
        "coordinate_transform_type": coord_type,
        "real_coordinate_transform_type": coord_type,
        "real_interval_semantics": meta.get("interval_semantics"),
        "real_source_interval_semantics": meta.get("source_interval_semantics"),
        "real_interval_conversion": meta.get("interval_conversion"),
        "real_workload_from_meta": meta.get("workload"),
        "real_relation_semantics": _compact_json(meta.get("relation_semantics")),
    }
    # Mirror canonical Setup fields from sidecar under real_meta_* names.  Static
    # spec values remain visible; aggregate keys can use the stable hashes above.
    for field in [
        "n_R", "n_S", "d", "real_dataset", "level", "subset_id", "split_method",
        "crs_id", "projection_unit", "stratification_id", "image_shard_id", "proposal_split_method",
    ]:
        if meta.get(field) is not None:
            out[f"real_meta_{field}"] = meta.get(field)
    return out


def _dataset_identity_key(row: dict[str, Any]) -> str:
    return "ds_" + format(stable_u64(
        row.get("dataset_type"), row.get("dataset_id"), row.get("dataset_path"), row.get("d"),
        row.get("data_seed"), row.get("synthetic_meta_sha256"),
        row.get("synthetic_artifact_config_hash"), row.get("synthetic_anchorbox_sha256"),
        row.get("anchorbox_sha256"), row.get("real_meta_sha256"),
        row.get("source_fingerprint_sha256"), row.get("selected_subset_hash_sha256"),
        row.get("coordinate_transform_sha256"),
    ), "016x")


def _workload_identity_key(row: dict[str, Any]) -> str:
    # Exact W is independent of algorithm, t, measurement mode and process repeat.
    return "wl_" + format(stable_u64(
        row.get("dataset_identity_key"), row.get("dataset_type"), row.get("real_dataset"),
        row.get("level"), row.get("subset_id"), row.get("data_seed"), row.get("alpha_target"),
        row.get("shape_sigma"),
    ), "016x")


def _with_common(row: dict[str, Any], alg: dict[str, Any], seed_or_repeat: int, timeout_sec: int) -> dict[str, Any]:
    row = dict(row)
    row.setdefault("dataset_identity_key", _dataset_identity_key(row))
    row.setdefault("workload_identity_key", _workload_identity_key(row))
    sample_seed = stable_u64(row["experiment_id"], row["dataset_id"], alg["algorithm"], row["t"], seed_or_repeat)
    return {
        **row,
        **alg,
        "sample_seed": sample_seed,
        "seed_or_repeat_id": int(seed_or_repeat),
        "run_group_id": run_group_id(row["experiment_id"], row["dataset_id"], alg["algorithm"], row["t"], seed_or_repeat),
        "timeout_sec": int(timeout_sec),
        "memory_cap_fraction": DEFAULT_MEMORY_CAP_FRACTION,
        "chunk_size": int(row.get("chunk_size", DEFAULT_SAMPLE_CHUNK_SIZE)),
    }


def synthetic_specs(groups: Iterable[str], seeds: list[int]) -> list[dict[str, Any]]:
    defaults = {"N": 100_000, "d": 2, "alpha": 10.0, "shape_sigma": 0.0, "t": 100_000}
    specs: list[dict[str, Any]] = []
    for group in groups:
        if group == "smoke":
            for seed in seeds:
                specs.append(defaults | {"experiment_id": "smoke", "group": "smoke", "N": 256, "alpha": 2.0, "t": 1000, "seed": seed})
        elif group == "G1":
            for N in [10_000, 50_000, 100_000, 500_000, 1_000_000]:
                for seed in seeds:
                    specs.append(defaults | {"experiment_id": "G1", "group": "G1", "N": N, "seed": seed})
        elif group == "G2":
            for t in [1_000, 10_000, 100_000, 1_000_000, 10_000_000]:
                for seed in seeds:
                    specs.append(defaults | {"experiment_id": "G2", "group": "G2", "t": t, "seed": seed})
        elif group == "G3":
            for alpha in [0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000]:
                for seed in seeds:
                    specs.append(defaults | {"experiment_id": "G3", "group": "G3", "alpha": alpha, "seed": seed})
        elif group == "G4":
            for shape_sigma in [0, 0.2, 0.4, 0.6, 0.8, 1.0]:
                for seed in seeds:
                    specs.append(defaults | {"experiment_id": "G4", "group": "G4", "shape_sigma": shape_sigma, "seed": seed})
        elif group == "G5":
            for d in [2, 3, 4, 5]:
                for seed in seeds:
                    specs.append(defaults | {"experiment_id": "G5", "group": "G5", "d": d, "seed": seed})
        else:
            raise ValueError(f"unknown synthetic group {group}")
    return specs


def build_synthetic_plan(groups: Iterable[str], seeds: list[int], data_dir: Path, *, include_liftedrt: bool = True, include_sweeprt: bool = True, timeout_sec: int = DEFAULT_TIMEOUT_SEC, require_certified_synthetic: bool = True) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in synthetic_specs(groups, seeds):
        did = syn_dataset_id(spec["group"], spec["N"], spec["d"], spec["alpha"], spec["shape_sigma"], spec["seed"])
        data_path = data_dir / f"{did}.anchorbox"
        cert_meta = _load_synthetic_meta(data_path, require_certified=require_certified_synthetic)
        base = {
            "experiment_id": spec["experiment_id"],
            "dataset_type": "synthetic",
            "dataset_id": did,
            "dataset_path": str(data_path),
            "n_R": spec["N"], "n_S": spec["N"], "N": spec["N"], "d": spec["d"], "t": spec["t"],
            "alpha_target": spec["alpha"], "shape_sigma": spec["shape_sigma"], "data_seed": spec["seed"],
            "real_dataset": None, "level": None, "subset_id": None, "repeat_id": None,
            "split_method": None, "crs_id": None, "projection_unit": None, "stratification_id": None,
            "image_shard_id": None, "proposal_split_method": None,
            **cert_meta,
        }
        base["dataset_identity_key"] = _dataset_identity_key(base)
        base["workload_identity_key"] = _workload_identity_key(base)
        for alg in algorithms_for_dimension(int(spec["d"]), include_liftedrt=include_liftedrt, include_sweeprt=include_sweeprt):
            rows.append(_with_common(base, alg, int(spec["seed"]), timeout_sec))
    return rows


def real_dataset_specs(real_dir: Path, *, require_real_metadata: bool = True) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lev in [1, 2, 3, 4]:
        did = f"CMAB_1M_level{lev}"
        rows.append({"experiment_id": "CMAB-R1", "dataset_type": "real", "dataset_id": did, "dataset_path": str(real_dir / f"{did}.anchorbox"), "d": 2, "t": 100_000, "real_dataset": "CMAB-1M", "level": lev, "subset_id": None, "split_method": "cmab_stratified_hash_tile_10km", "crs_id": None, "projection_unit": "meter", "stratification_id": "function_class_tile_10km", "image_shard_id": None, "proposal_split_method": None})
    for t in [1_000, 10_000, 100_000, 1_000_000]:
        did = "CMAB_1M_level2"
        rows.append({"experiment_id": "CMAB-R2", "dataset_type": "real", "dataset_id": did, "dataset_path": str(real_dir / f"{did}.anchorbox"), "d": 2, "t": t, "real_dataset": "CMAB-1M", "level": 2, "subset_id": None, "split_method": "cmab_stratified_hash_tile_10km", "crs_id": None, "projection_unit": "meter", "stratification_id": "function_class_tile_10km", "image_shard_id": None, "proposal_split_method": None})
    for label, d in [("GeoLife-3D-1M", 3), ("GeoLife-4D-1M", 4)]:
        prefix = label.replace("-", "_")
        for lev in [1, 2, 3]:
            rows.append({"experiment_id": "GeoLife-3D-R1" if d == 3 else "GeoLife-4D-R1", "dataset_type": "real", "dataset_id": f"{prefix}_level{lev}", "dataset_path": str(real_dir / f"{prefix}_level{lev}.anchorbox"), "d": d, "t": 100_000, "real_dataset": label, "level": lev, "subset_id": None, "split_method": "geolife_user_hash_alternating", "crs_id": None, "projection_unit": "integer", "stratification_id": "month_tile_1km", "image_shard_id": None, "proposal_split_method": None})
        for t in [1_000, 10_000, 100_000, 1_000_000]:
            did = f"{prefix}_level2"
            rows.append({"experiment_id": "GeoLife-3D-R2" if d == 3 else "GeoLife-4D-R2", "dataset_type": "real", "dataset_id": did, "dataset_path": str(real_dir / f"{did}.anchorbox"), "d": d, "t": t, "real_dataset": label, "level": 2, "subset_id": None, "split_method": "geolife_user_hash_alternating", "crs_id": None, "projection_unit": "integer", "stratification_id": "month_tile_1km", "image_shard_id": None, "proposal_split_method": None})
    for shard in [0, 1, 2]:
        subset = f"coco_hash_shard_{shard}"
        did = f"COCO_1M_{subset}"
        for t in [1_000, 10_000, 100_000, 1_000_000]:
            rows.append({"experiment_id": "COCO-R2", "dataset_type": "real", "dataset_id": did, "dataset_path": str(real_dir / f"{did}.anchorbox"), "d": 3, "t": t, "real_dataset": "COCO-1M", "level": None, "subset_id": subset, "split_method": None, "crs_id": None, "projection_unit": "image_pixels_rank_compressed", "stratification_id": None, "image_shard_id": subset, "proposal_split_method": "coco_per_image_hash_balanced_5000_5000"})
    for row in rows:
        row.update(_load_real_meta(Path(row["dataset_path"]), require_metadata=require_real_metadata))
        row["dataset_identity_key"] = _dataset_identity_key(row)
        row["workload_identity_key"] = _workload_identity_key(row)
    return rows


def geolife_r1_specs(real_dir: Path, *, require_real_metadata: bool = True) -> list[dict[str, Any]]:
    return [r for r in real_dataset_specs(real_dir, require_real_metadata=require_real_metadata) if r["experiment_id"] in {"GeoLife-3D-R1", "GeoLife-4D-R1"}]


def geolife_r2_specs(real_dir: Path, *, require_real_metadata: bool = True) -> list[dict[str, Any]]:
    return [r for r in real_dataset_specs(real_dir, require_real_metadata=require_real_metadata) if r["experiment_id"] in {"GeoLife-3D-R2", "GeoLife-4D-R2"}]


def _build_plan_from_specs(specs: list[dict[str, Any]], repeats: list[int], *, include_liftedrt: bool, include_sweeprt: bool, timeout_sec: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for spec in specs:
        for repeat in repeats:
            n_r = spec.get("real_meta_n_R", spec.get("n_R_meta", spec.get("n_R")))
            n_s = spec.get("real_meta_n_S", spec.get("n_S_meta", spec.get("n_S")))
            try:
                total_n = int(n_r) + int(n_s) if n_r is not None and n_s is not None else None
            except Exception:
                total_n = None
            base = {
                **spec,
                "n_R": n_r,
                "n_S": n_s,
                "N": total_n,
                "alpha_target": None,
                "shape_sigma": None,
                "data_seed": None,
                "repeat_id": repeat,
            }
            # Recompute identity keys after repeat-independent metadata has been flattened.
            base["dataset_identity_key"] = _dataset_identity_key(base)
            base["workload_identity_key"] = _workload_identity_key(base)
            for alg in algorithms_for_dimension(int(spec["d"]), include_liftedrt=include_liftedrt, include_sweeprt=include_sweeprt):
                rows.append(_with_common(base, alg, int(repeat), timeout_sec))
    return rows


def build_geolife_plan(specs: list[dict[str, Any]], repeats: list[int], *, include_liftedrt: bool = True, include_sweeprt: bool = True, timeout_sec: int = DEFAULT_TIMEOUT_SEC, require_real_metadata: bool = True) -> list[dict[str, Any]]:
    return _build_plan_from_specs(specs, repeats, include_liftedrt=include_liftedrt, include_sweeprt=include_sweeprt, timeout_sec=timeout_sec)


def build_geolife_r1_plan(repeats: list[int], real_dir: Path, *, include_liftedrt: bool = True, include_sweeprt: bool = True, timeout_sec: int = DEFAULT_TIMEOUT_SEC, require_real_metadata: bool = True) -> list[dict[str, Any]]:
    return build_geolife_plan(geolife_r1_specs(real_dir, require_real_metadata=require_real_metadata), repeats, include_liftedrt=include_liftedrt, include_sweeprt=include_sweeprt, timeout_sec=timeout_sec)


def build_geolife_r2_plan(repeats: list[int], real_dir: Path, *, include_liftedrt: bool = True, include_sweeprt: bool = True, timeout_sec: int = DEFAULT_TIMEOUT_SEC, require_real_metadata: bool = True) -> list[dict[str, Any]]:
    return build_geolife_plan(geolife_r2_specs(real_dir, require_real_metadata=require_real_metadata), repeats, include_liftedrt=include_liftedrt, include_sweeprt=include_sweeprt, timeout_sec=timeout_sec)


def build_real_plan(repeats: list[int], real_dir: Path, *, include_liftedrt: bool = True, include_sweeprt: bool = True, timeout_sec: int = DEFAULT_TIMEOUT_SEC, require_real_metadata: bool = True) -> list[dict[str, Any]]:
    return _build_plan_from_specs(real_dataset_specs(real_dir, require_real_metadata=require_real_metadata), repeats, include_liftedrt=include_liftedrt, include_sweeprt=include_sweeprt, timeout_sec=timeout_sec)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="smoke", help="smoke,synthetic_all,real_all,CMAB-R1,CMAB-R2,GeoLife-R1,GeoLife-R2,COCO-R2,G1,G2,G3,G4,G5")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--synthetic-data-dir", type=Path, default=repo_root() / "data" / "synthetic")
    p.add_argument("--real-data-dir", type=Path, default=repo_root() / "data" / "real_workloads")
    p.add_argument("--seeds", default="0,1,2,3,4")
    p.add_argument("--repeats", default="0,1,2")
    p.add_argument("--timeout-sec", type=int, default=DEFAULT_TIMEOUT_SEC)
    p.add_argument("--include-liftedrt", dest="include_liftedrt", action="store_true", default=True)
    p.add_argument("--exclude-liftedrt", dest="include_liftedrt", action="store_false")
    p.add_argument("--include-sweeprt", dest="include_sweeprt", action="store_true", default=True)
    p.add_argument("--exclude-sweeprt", dest="include_sweeprt", action="store_false")
    p.add_argument("--allow-uncertified-debug-datasets", action="store_true", help="allow synthetic .anchorbox files whose Alacarte metadata is missing or not formally certified; never use for official figures")
    p.add_argument("--allow-missing-real-metadata", action="store_true", help="debug/dry-run only: allow real-workload plans without .meta.json provenance sidecars")
    args = p.parse_args(argv)
    seeds = [int(x) for x in args.seeds.split(",") if x]
    repeats = [int(x) for x in args.repeats.split(",") if x]
    require_real_metadata = not args.allow_missing_real_metadata
    if args.suite == "smoke":
        rows = build_synthetic_plan(["smoke"], seeds[:1], args.synthetic_data_dir, include_liftedrt=args.include_liftedrt, include_sweeprt=args.include_sweeprt, timeout_sec=args.timeout_sec, require_certified_synthetic=not args.allow_uncertified_debug_datasets)
    elif args.suite == "synthetic_all":
        rows = build_synthetic_plan(["G1", "G2", "G3", "G4", "G5"], seeds, args.synthetic_data_dir, include_liftedrt=args.include_liftedrt, include_sweeprt=args.include_sweeprt, timeout_sec=args.timeout_sec, require_certified_synthetic=not args.allow_uncertified_debug_datasets)
    elif args.suite in {"G1", "G2", "G3", "G4", "G5"}:
        rows = build_synthetic_plan([args.suite], seeds, args.synthetic_data_dir, include_liftedrt=args.include_liftedrt, include_sweeprt=args.include_sweeprt, timeout_sec=args.timeout_sec, require_certified_synthetic=not args.allow_uncertified_debug_datasets)
    elif args.suite == "real_all":
        rows = build_real_plan(repeats, args.real_data_dir, include_liftedrt=args.include_liftedrt, include_sweeprt=args.include_sweeprt, timeout_sec=args.timeout_sec, require_real_metadata=not args.allow_missing_real_metadata)
    elif args.suite in {"CMAB-R1", "cmab-r1", "cmab_r1"}:
        rows = [r for r in build_real_plan(repeats, args.real_data_dir, include_liftedrt=args.include_liftedrt, include_sweeprt=args.include_sweeprt, timeout_sec=args.timeout_sec, require_real_metadata=not args.allow_missing_real_metadata) if r["experiment_id"] == "CMAB-R1"]
    elif args.suite in {"CMAB-R2", "cmab-r2", "cmab_r2"}:
        rows = [r for r in build_real_plan(repeats, args.real_data_dir, include_liftedrt=args.include_liftedrt, include_sweeprt=args.include_sweeprt, timeout_sec=args.timeout_sec, require_real_metadata=not args.allow_missing_real_metadata) if r["experiment_id"] == "CMAB-R2"]
    elif args.suite in {"GeoLife-R1", "geolife-r1", "geolife_r1"}:
        rows = build_geolife_r1_plan(repeats, args.real_data_dir, include_liftedrt=args.include_liftedrt, include_sweeprt=args.include_sweeprt, timeout_sec=args.timeout_sec, require_real_metadata=not args.allow_missing_real_metadata)
    elif args.suite in {"GeoLife-R2", "geolife-r2", "geolife_r2"}:
        rows = build_geolife_r2_plan(repeats, args.real_data_dir, include_liftedrt=args.include_liftedrt, include_sweeprt=args.include_sweeprt, timeout_sec=args.timeout_sec, require_real_metadata=not args.allow_missing_real_metadata)
    elif args.suite in {"COCO-R2", "coco-r2", "coco_r2"}:
        rows = [r for r in build_real_plan(repeats, args.real_data_dir, include_liftedrt=args.include_liftedrt, include_sweeprt=args.include_sweeprt, timeout_sec=args.timeout_sec, require_real_metadata=not args.allow_missing_real_metadata) if r["experiment_id"] == "COCO-R2"]
    else:
        raise ValueError(f"unknown suite {args.suite}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    print(f"wrote {len(rows)} rows to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
