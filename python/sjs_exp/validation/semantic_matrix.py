from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from sjs_exp.data.box_binary import MAGIC, write_anchorbox
from sjs_exp.validation.uniformity import main as uniformity_main


@dataclass(frozen=True)
class FixtureSpec:
    name: str
    d: int
    R: np.ndarray
    S: np.ndarray
    raw_with_degenerates: bool = False
    uniformity: bool = False
    description: str = ""
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class AlgorithmSpec:
    name: str
    binary: str
    extra: tuple[str, ...] = ()


def _box(lo: float, hi: float, d: int) -> list[float]:
    return [*([float(lo)] * d), *([float(hi)] * d)]


def _raw_write_anchorbox(path: Path, d: int, R: np.ndarray, S: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    R = np.asarray(R, dtype=np.dtype("<f4"), order="C")
    S = np.asarray(S, dtype=np.dtype("<f4"), order="C")
    with path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<IQQ", int(d), int(R.shape[0]), int(S.shape[0])))
        R.tofile(f); S.tofile(f)


def _make_fixture(case: str, d: int) -> FixtureSpec:
    if case == "half_open_boundary":
        R = np.array([_box(0, 1, d), _box(1, 2, d), _box(0, 2, d)], dtype=np.float32)
        S = np.array([_box(1, 1.5, d), _box(0.5, 1, d), _box(2, 3, d)], dtype=np.float32)
        return FixtureSpec(case, d, R, S, uniformity=True, description="boundary touches are non-overlaps", tags=("half-open", "half_open_boundary"))
    if case == "equal_lower_endpoints":
        R = np.array([_box(0, 2, d), _box(0, 1.25, d), _box(0, 3, d), _box(1, 2, d)], dtype=np.float32)
        S = np.array([_box(0, 0.5, d), _box(0, 2, d), _box(1, 3, d), _box(2, 4, d)], dtype=np.float32)
        return FixtureSpec(case, d, R, S, uniformity=True, description="equal lower endpoints stress ownership ties", tags=("equal-lower", "equal_lower_endpoints"))
    if case == "duplicates":
        R = np.array([_box(0, 2, d), _box(0, 2, d), _box(0, 2, d), _box(2, 3, d)], dtype=np.float32)
        S = np.array([_box(1, 1.5, d), _box(1, 1.5, d), _box(1, 1.5, d), _box(2.5, 2.75, d)], dtype=np.float32)
        return FixtureSpec(case, d, R, S, uniformity=True, description="duplicate coordinates count by identity", tags=("duplicates",))
    if case == "degenerate_filter":
        R = np.array([_box(0, 2, d), _box(1, 1, d), _box(3, 4, d), _box(5, 5, d)], dtype=np.float32)
        S = np.array([_box(1, 3, d), _box(2, 2, d), _box(3.5, 5, d)], dtype=np.float32)
        return FixtureSpec(case, d, R, S, raw_with_degenerates=True, uniformity=False, description="degenerate boxes are filtered consistently", tags=("degenerate-filter", "degenerate_boxes"))
    if case == "empty_join":
        R = np.array([_box(0, 1, d), _box(2, 3, d)], dtype=np.float32)
        S = np.array([_box(1, 2, d), _box(3, 4, d)], dtype=np.float32)
        return FixtureSpec(case, d, R, S, uniformity=False, description="empty half-open join", tags=("empty", "empty_join", "half-open"))
    if case == "full_join":
        R = np.array([_box(0, 1, d) for _ in range(4)], dtype=np.float32)
        S = np.array([_box(0, 1, d) for _ in range(3)], dtype=np.float32)
        return FixtureSpec(case, d, R, S, uniformity=True, description="full cross join", tags=("full", "full_join"))
    if case == "high_tie_density":
        R = np.array([_box(0, 1.0 + 0.05 * (i % 3), d) for i in range(6)], dtype=np.float32)
        S = np.array([_box(0, 0.9 + 0.03 * (j % 4), d) for j in range(6)], dtype=np.float32)
        return FixtureSpec(case, d, R, S, uniformity=True, description="many repeated lower endpoints", tags=("high-tie-density", "high_tie_density", "equal-lower"))
    raise ValueError(f"unknown case {case}")

ALL_CASES = ("half_open_boundary", "equal_lower_endpoints", "duplicates", "degenerate_filter", "empty_join", "full_join", "high_tie_density")


def fixture_specs(preset: str = "full", dims: list[int] | None = None, cases: list[str] | None = None, *, uniformity_only: bool = False) -> list[FixtureSpec]:
    dims = dims or ([1, 2] if preset == "fast" else [1, 2, 3, 5])
    cases = cases or (["half_open_boundary", "equal_lower_endpoints", "degenerate_filter", "empty_join", "full_join"] if preset == "fast" else list(ALL_CASES))
    specs = [_make_fixture(c, int(d)) for d in dims for c in cases]
    return [s for s in specs if s.uniformity] if uniformity_only else specs


def _nondegenerate_mask(arr: np.ndarray, d: int) -> np.ndarray:
    return np.all(arr[:, :d] < arr[:, d:], axis=1)


def python_brute_join(R: np.ndarray, S: np.ndarray, d: int) -> dict[str, object]:
    R = np.asarray(R, dtype=np.float32); S = np.asarray(S, dtype=np.float32)
    keep_R = _nondegenerate_mask(R, d); keep_S = _nondegenerate_mask(S, d)
    R_ids = [int(i) for i, k in enumerate(keep_R) if bool(k)]
    S_ids = [int(i) for i, k in enumerate(keep_S) if bool(k)]
    Rf = R[keep_R]; Sf = S[keep_S]
    pairs: list[tuple[int, int]] = []
    if Rf.size and Sf.size:
        slo, shi = Sf[:, :d], Sf[:, d:]
        for i, r in enumerate(Rf):
            hits = np.nonzero(np.all((r[:d] < shi) & (slo < r[d:]), axis=1))[0]
            pairs.extend((R_ids[i], S_ids[int(j)]) for j in hits)
    return {"W": len(pairs), "pairs": pairs, "filtered_degenerate_R": int((~keep_R).sum()), "filtered_degenerate_S": int((~keep_S).sum())}


def semantic_fixtures() -> list[FixtureSpec]:
    out = []
    for fx in fixture_specs("full"):
        out.append(replace(fx, name="d2_raw_degenerate_rows_are_filtered") if fx.name == "degenerate_filter" and fx.d == 2 else fx)
    return out


def _run_json(cmd: list[str]) -> dict[str, object]:
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    try:
        payload = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.stdout.strip() else {"status": "NO-JSON"}
    except Exception:
        payload = {"status": "BAD-JSON", "stdout": proc.stdout[-2000:], "stderr": proc.stderr[-2000:]}
    if proc.returncode != 0:
        payload["returncode"] = proc.returncode; payload["stderr"] = proc.stderr[-2000:]
    return payload


def _bin(build_dir: Path, name: str) -> Path:
    return build_dir / "bin" / name


def algorithm_specs(build_dir: Path, d: int) -> list[AlgorithmSpec]:
    return [AlgorithmSpec("LiftedRT", str(_bin(build_dir, "liftedrt_runner"))), AlgorithmSpec("SweepRT", str(_bin(build_dir, "sweeprt_runner"))), AlgorithmSpec("AS", str(_bin(build_dir, f"anchor_runner_d{d}")), ("--family", "streaming")), AlgorithmSpec("AC", str(_bin(build_dir, f"anchor_runner_d{d}")), ("--family", "compiled"))]


def _write_fixture(path: Path, fx: FixtureSpec) -> None:
    _raw_write_anchorbox(path, fx.d, fx.R, fx.S) if fx.raw_with_degenerates else write_anchorbox(path, fx.R, fx.S)


def run_matrix(*, build_dir: Path, work_dir: Path, out: Path, preset: str = "full", dims: list[int] | None = None, cases: list[str] | None = None, sample_count: int = 4096, chunk_size: int = 257, seed: int = 20260708, uniformity: str = "official", buckets: int = 16, fail_pvalue_below: float = 1e-8, min_samples: int = 100, uniformity_only: bool = False) -> dict[str, object]:
    specs = fixture_specs(preset, dims, cases, uniformity_only=uniformity_only)
    work_dir.mkdir(parents=True, exist_ok=True); out.parent.mkdir(parents=True, exist_ok=True)
    brute = _bin(build_dir, "brute_force_join")
    missing = [str(brute)] if not brute.exists() else []
    for fx in specs:
        for alg in algorithm_specs(build_dir, fx.d):
            if not Path(alg.binary).exists(): missing.append(alg.binary)
    if missing:
        payload = {"status": "FAIL", "reason": "missing_binaries", "missing_binaries": sorted(set(missing)), "rows": []}
        out.write_text(json.dumps(payload, indent=2, sort_keys=True)+"\n"); return payload
    rows=[]; failures=[]
    for fx in specs:
        data = work_dir / f"{fx.name}_d{fx.d}.anchorbox"; _write_fixture(data, fx)
        br = _run_json([str(brute), "--dataset", str(data)])
        W = int(br.get("W", -1)); jchk = str(br.get("join_checksum", ""))
        for alg in algorithm_specs(build_dir, fx.d):
            sample_file = work_dir / f"samples_{fx.name}_d{fx.d}_{alg.name}.tsv"
            cmd = [alg.binary, "--dataset", str(data), "--samples", str(sample_count if W > 0 else 8), "--sample-seed", str(seed), "--chunk-size", str(chunk_size), "--validate-samples", "1", "--validate-count-checksum", "1", *alg.extra]
            if uniformity != "none" and fx.uniformity and W > 1:
                cmd += ["--sample-output", str(sample_file)]
            got = _run_json(cmd)
            ok_status = got.get("status") == "OK" or (W == 0 and got.get("status") == "EMPTY-JOIN")
            w_ok = int(got.get("W", -2)) == W; checksum_ok = str(got.get("join_checksum", "")) == jchk; membership_ok = int(got.get("membership_failures", -1)) == 0
            row = {"fixture": fx.name, "d": fx.d, "algorithm": alg.name, "runner_status": got.get("status"), "brute_W": W, "runner_W": got.get("W"), "W_ok": w_ok, "brute_join_checksum": jchk, "runner_join_checksum": got.get("join_checksum"), "join_checksum_ok": checksum_ok, "membership_failures": got.get("membership_failures"), "membership_ok": membership_ok, "sample_chunk_seed_policy": got.get("sample_chunk_seed_policy")}
            if not (ok_status and w_ok and checksum_ok and membership_ok): failures.append(f"{fx.name}/d{fx.d}/{alg.name}")
            if uniformity != "none" and fx.uniformity and W > 1:
                uout = work_dir / f"uniformity_{fx.name}_d{fx.d}_{alg.name}.json"
                rc = uniformity_main(["--dataset", str(data), "--samples-file", str(sample_file), "--out", str(uout), "--buckets", str(buckets), "--fail-pvalue-below", str(fail_pvalue_below), "--min-samples", str(min_samples), "--max-invalid-pairs", "0"])
                up = json.loads(uout.read_text())
                row.update({"uniformity_status": up.get("status"), "uniformity_pvalue": up.get("chi_square_pvalue"), "uniformity_invalid_pairs": up.get("invalid_sample_pairs")})
                if rc != 0: failures.append(f"{fx.name}/d{fx.d}/{alg.name}/uniformity")
            rows.append(row)
    payload = {"status": "OK" if not failures else "FAIL", "preset": preset, "uniformity_mode": uniformity, "fixtures": len(specs), "runner_checks": len(rows), "failures": failures, "rows": rows}
    out.write_text(json.dumps(payload, indent=2, sort_keys=True)+"\n"); return payload


def _ints(s: str | None) -> list[int] | None:
    return None if not s else [int(x) for x in s.replace(';', ',').split(',') if x.strip()]

def _strs(s: str | None) -> list[str] | None:
    return None if not s else [x.strip() for x in s.replace(';', ',').split(',') if x.strip()]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Official semantic/uniformity matrix for all four samplers on hand-built edge fixtures.")
    p.add_argument("--build-dir", type=Path, default=Path(os.environ.get("BUILD_DIR", "build"))); p.add_argument("--work-dir", type=Path, default=Path("results/checked/semantic_matrix_work")); p.add_argument("--out", type=Path, default=Path("results/checked/semantic_matrix.json")); p.add_argument("--preset", choices=["fast", "full"], default="full"); p.add_argument("--dims"); p.add_argument("--cases"); p.add_argument("--sample-count", type=int, default=4096); p.add_argument("--chunk-size", type=int, default=257); p.add_argument("--seed", type=int, default=20260708); p.add_argument("--uniformity", choices=["none", "official"], default="official"); p.add_argument("--uniformity-only", action="store_true"); p.add_argument("--buckets", type=int, default=16); p.add_argument("--fail-pvalue-below", type=float, default=1e-8); p.add_argument("--min-samples", type=int, default=100)
    a = p.parse_args(argv)
    payload = run_matrix(build_dir=a.build_dir, work_dir=a.work_dir, out=a.out, preset=a.preset, dims=_ints(a.dims), cases=_strs(a.cases), sample_count=a.sample_count, chunk_size=a.chunk_size, seed=a.seed, uniformity=a.uniformity, buckets=a.buckets, fail_pvalue_below=a.fail_pvalue_below, min_samples=a.min_samples, uniformity_only=a.uniformity_only)
    print(json.dumps({k: v for k, v in payload.items() if k != "rows"}, sort_keys=True))
    return 0 if payload.get("status") == "OK" else 2

if __name__ == "__main__":
    raise SystemExit(main())
