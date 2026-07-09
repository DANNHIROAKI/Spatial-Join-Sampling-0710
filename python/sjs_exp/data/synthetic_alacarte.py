from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np

from .box_binary import read_header, write_anchorbox, write_meta
from sjs_exp.generators import alacarte_rectgen


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _stable_json_sha256(obj: Any) -> str:
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_alacarte_module():
    # Compatibility wrapper around the package-local Alacarte implementation.
    return alacarte_rectgen


def dataset_id(N: int, d: int, alpha: float, shape_sigma: float, seed: int, group: str = "syn") -> str:
    def fmt(x: float) -> str:
        return ("%g" % x).replace(".", "p").replace("-", "m")
    return f"{group}_N{N}_d{d}_alpha{fmt(alpha)}_shape{fmt(shape_sigma)}_seed{seed}"


def generation_config(
    *,
    N: int,
    d: int,
    alpha: float,
    shape_sigma: float,
    seed: int,
    group: str,
    volume_dist: str,
    volume_cv: float,
    tune_samples: int,
    tune_tol_rel: float,
    report_samples: int | None,
    report_samples_max: int | None,
) -> dict[str, Any]:
    return {
        "N": int(N),
        "n_R": int(N),
        "n_S": int(N),
        "d": int(d),
        "alpha_target": float(alpha),
        "shape_sigma": float(shape_sigma),
        "data_seed": int(seed),
        "group": str(group),
        "volume_dist": str(volume_dist),
        "volume_cv": float(volume_cv),
        "tune_samples": int(tune_samples),
        "tune_tol_rel": float(tune_tol_rel),
        "report_samples": None if report_samples is None else int(report_samples),
        "report_samples_max": None if report_samples_max is None else int(report_samples_max),
        "dtype": "float32",
        "interval_semantics": "half_open_strict",
        "generator": "sjs_exp.data.synthetic_alacarte",
    }


def _validate_existing_artifact(data_path: Path, meta_path: Path, expected_cfg: dict[str, Any]) -> dict[str, Any]:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    expected_hash = _stable_json_sha256(expected_cfg)
    actual_hash = meta.get("generation_config_sha256")
    if actual_hash is not None and actual_hash != expected_hash:
        raise ValueError(
            f"existing synthetic artifact {data_path} was generated with a different config "
            f"(meta generation_config_sha256={actual_hash}, expected={expected_hash}); rerun with --force to regenerate"
        )

    # Backward-compatible fallback for pre-hardening sidecars.  It refuses clear
    # parameter mismatches while allowing older certified metadata that lacks the
    # complete config fingerprint.
    params = meta.get("params") if isinstance(meta.get("params"), dict) else {}
    checks = {
        "N": (meta.get("n_R", params.get("N")), expected_cfg["N"]),
        "d": (meta.get("d"), expected_cfg["d"]),
        "alpha_target": (params.get("alpha_target"), expected_cfg["alpha_target"]),
        "shape_sigma": (params.get("shape_sigma"), expected_cfg["shape_sigma"]),
        "data_seed": (params.get("data_seed"), expected_cfg["data_seed"]),
        "volume_dist": (params.get("volume_dist"), expected_cfg["volume_dist"]),
        "volume_cv": (params.get("volume_cv"), expected_cfg["volume_cv"]),
    }
    mismatches = [f"{k}: meta={a!r}, expected={e!r}" for k, (a, e) in checks.items() if a is not None and str(a) != str(e)]
    if mismatches:
        raise ValueError(
            f"existing synthetic artifact {data_path} metadata does not match requested config: "
            + "; ".join(mismatches)
            + "; rerun with --force to regenerate"
        )
    return {
        "dataset_id": data_path.stem,
        "dataset_path": str(data_path),
        "meta_path": str(meta_path),
        "generated": False,
        "reuse_validation": "generation_config_sha256_match" if actual_hash is not None else "legacy_meta_parameter_check",
        "generation_config_sha256": actual_hash or expected_hash,
    }




def generate_one(
    out_dir: Path,
    *,
    N: int,
    d: int,
    alpha: float,
    shape_sigma: float,
    seed: int,
    group: str = "syn",
    volume_dist: str = "fixed",
    volume_cv: float = 0.25,
    tune_samples: int = 200_000,
    tune_tol_rel: float = 0.02,
    report_samples: int | None = None,
    report_samples_max: int | None = None,
    debug_allow_unresolved: bool = False,
    allow_unresolved_debug_output: bool | None = None,
    force: bool = False,
) -> Dict[str, Any]:
    if allow_unresolved_debug_output is not None:
        debug_allow_unresolved = bool(allow_unresolved_debug_output)
    out_dir.mkdir(parents=True, exist_ok=True)
    did = dataset_id(N, d, alpha, shape_sigma, seed, group)
    data_path = out_dir / f"{did}.anchorbox"
    meta_path = out_dir / f"{did}.meta.json"
    cfg = generation_config(
        N=N,
        d=d,
        alpha=alpha,
        shape_sigma=shape_sigma,
        seed=seed,
        group=group,
        volume_dist=volume_dist,
        volume_cv=volume_cv,
        tune_samples=tune_samples,
        tune_tol_rel=tune_tol_rel,
        report_samples=report_samples,
        report_samples_max=report_samples_max,
    )
    cfg_sha256 = _stable_json_sha256(cfg)
    if data_path.exists() and meta_path.exists() and not force:
        return _validate_existing_artifact(data_path, meta_path, cfg)

    alacarte = load_alacarte_module()
    R, S, info = alacarte.make_rectangles_R_S(
        nR=N,
        nS=N,
        alpha_out=float(alpha),
        d=int(d),
        universe=None,
        volume_dist=volume_dist,
        volume_cv=float(volume_cv),
        shape_sigma=float(shape_sigma),
        tune_samples=int(tune_samples),
        tune_tol_rel=float(tune_tol_rel),
        report_samples=report_samples,
        report_samples_max=report_samples_max,
        seed=int(seed),
        dtype=np.float32,
        allow_unresolved_output=bool(debug_allow_unresolved),
    )
    common_meta = {
        "dataset_id": did,
        "dataset_type": "synthetic",
        "source": "alacarte",
        "n_R": int(N),
        "n_S": int(N),
        "d": int(d),
        "dtype": "float32",
        "interval_semantics": "half_open_strict",
        "params": {
            "N": int(N),
            "alpha_target": float(alpha),
            "shape_sigma": float(shape_sigma),
            "volume_dist": volume_dist,
            "volume_cv": float(volume_cv),
            "data_seed": int(seed),
        },
        "generation_config": cfg,
        "generation_config_sha256": cfg_sha256,
    }
    if R is None or S is None:
        failure_meta = {
            **common_meta,
            "alacarte_status": info.get("status"),
            "formal_density_certificate": False,
            "alacarte_formal_density_certificate": False,
            "alacarte_info": info,
            "generation": {"created_at": datetime.now(timezone.utc).isoformat(), "script": "sjs_exp.data.synthetic_alacarte", "wrote_anchorbox": False},
        }
        write_meta(meta_path, failure_meta)
        raise RuntimeError(f"Alacarte did not return a certified dataset for {did}: status={info.get('status')} (metadata written to {meta_path})")
    R_arr = R.as_array().astype(np.float32, copy=False)
    S_arr = S.as_array().astype(np.float32, copy=False)
    write_anchorbox(data_path, R_arr, S_arr)
    meta = {
        **common_meta,
        "alacarte_status": info.get("status"),
        "alacarte_output_mode": "strict_certified" if bool(info.get("formal_density_certificate", False)) else "diagnostic_allow_unresolved",
        "alacarte_report_semantics": info.get("report_semantics"),
        "alacarte_certificate_status": info.get("certificate_status"),
        "alacarte_formal_density_certificate": bool(info.get("formal_density_certificate", False)),
        "debug_allow_unresolved": bool(debug_allow_unresolved),
        "alacarte_alpha_cert_interval": info.get("alpha_cert_interval"),
        "alacarte_info": info,
        "coordinate_transform": {"type": "alacarte_outward_projection", "dtype": "float32", "output_dtype_guard": "directed_outward_projection_before_persisting_float32"},
        "generation": {"created_at": datetime.now(timezone.utc).isoformat(), "script": "sjs_exp.data.synthetic_alacarte"},
    }
    write_meta(meta_path, meta)
    return {"dataset_id": did, "dataset_path": str(data_path), "meta_path": str(meta_path), "generated": True, "generation_config_sha256": cfg_sha256}


def suite_specs(suite: str, seeds: Iterable[int]) -> list[dict[str, Any]]:
    defaults = {"N": 100_000, "d": 2, "alpha": 10.0, "shape_sigma": 0.0}
    values: list[dict[str, Any]] = []
    if suite == "smoke":
        base = {"N": 256, "d": 2, "alpha": 2.0, "shape_sigma": 0.0}
        values = [base | {"seed": int(s), "group": "smoke"} for s in seeds]
    elif suite == "G1":
        for N in [10_000, 50_000, 100_000, 500_000, 1_000_000]:
            for s in seeds: values.append(defaults | {"N": N, "seed": int(s), "group": "G1"})
    elif suite == "G2":
        # t sweep reuses the same datasets as default N/d/alpha/shape.
        for s in seeds: values.append(defaults | {"seed": int(s), "group": "G2"})
    elif suite == "G3":
        for alpha in [0.1, 0.5, 1, 5, 10, 50, 100, 500, 1000]:
            for s in seeds: values.append(defaults | {"alpha": alpha, "seed": int(s), "group": "G3"})
    elif suite == "G4":
        for sig in [0, 0.2, 0.4, 0.6, 0.8, 1.0]:
            for s in seeds: values.append(defaults | {"shape_sigma": sig, "seed": int(s), "group": "G4"})
    elif suite == "G5":
        for d in [2, 3, 4, 5]:
            for s in seeds: values.append(defaults | {"d": d, "seed": int(s), "group": "G5"})
    else:
        raise ValueError(f"unknown synthetic suite {suite}")
    return values


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="smoke", choices=["smoke", "G1", "G2", "G3", "G4", "G5"])
    p.add_argument("--out-dir", type=Path, default=repo_root() / "data" / "synthetic")
    p.add_argument("--seeds", default="0", help="comma-separated seeds")
    p.add_argument("--force", action="store_true")
    p.add_argument("--tune-samples", type=int, default=200_000)
    p.add_argument("--report-samples", type=int, default=0, help="initial formal semantic report samples; default uses tune-samples")
    p.add_argument("--report-samples-max", type=int, default=0, help="adaptive formal report sample cap; default equals report-samples")
    p.add_argument(
        "--debug-allow-unresolved",
        "--allow-unresolved",
        "--allow-unresolved-debug",
        "--allow-unresolved-debug-output",
        action="store_true",
        help="debug/smoke only: write explicitly marked datasets even when the formal density certificate is unresolved",
    )
    args = p.parse_args(argv)
    seeds = [int(x) for x in args.seeds.split(",") if x != ""]
    rows = []
    for spec in suite_specs(args.suite, seeds):
        rows.append(generate_one(
            args.out_dir,
            tune_samples=args.tune_samples,
            report_samples=args.report_samples or None,
            report_samples_max=args.report_samples_max or None,
            allow_unresolved_debug_output=args.debug_allow_unresolved,
            force=args.force,
            **spec,
        ))
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
