from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from sjs_exp.data.box_binary import write_anchorbox


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _build_dir() -> Path:
    return Path(os.environ.get("BUILD_DIR", _repo_root() / "build"))


def _run_json(cmd: list[str]) -> dict:
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    assert proc.stdout.strip(), proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert proc.returncode == 0, payload.get("error") or proc.stderr
    return payload


def test_highd_empty_join_status_is_not_path_failure(tmp_path: Path):
    """Regression for fixed ANCHOR empty-join handling."""
    build = _build_dir()
    bins = {
        "LiftedRT": build / "bin" / "liftedrt_runner",
        "SweepRT": build / "bin" / "sweeprt_runner",
        "AS": build / "bin" / "anchor_runner_d3",
        "AC": build / "bin" / "anchor_runner_d3",
    }
    missing = [str(p) for p in bins.values() if not p.exists()]
    if missing:
        pytest.skip("compiled runners are not available: " + ", ".join(missing))

    R = np.array([[0, 0, 0, 1, 1, 1], [2, 2, 2, 3, 3, 3]], dtype=np.float32)
    S = np.array([[10, 10, 10, 11, 11, 11], [20, 20, 20, 21, 21, 21]], dtype=np.float32)
    data = tmp_path / "empty3d.anchorbox"
    write_anchorbox(data, R, S)

    common = ["--dataset", str(data), "--sample-seed", "123", "--validate-samples", "1"]
    runners = [
        ("LiftedRT", [str(bins["LiftedRT"]), *common, "--index-side", "auto"]),
        ("SweepRT", [str(bins["SweepRT"]), *common]),
        ("AS", [str(bins["AS"]), *common, "--family", "streaming"]),
        ("AC", [str(bins["AC"]), *common, "--family", "compiled"]),
    ]
    for name, base_cmd in runners:
        out = _run_json([*base_cmd, "--samples", "10", "--phase-file", str(tmp_path / f"{name}.phase")])
        assert out["W"] == 0
        assert out["status"] == "EMPTY-JOIN"
        assert out["samples_emitted"] == 0

        out0 = _run_json([*base_cmd, "--samples", "0", "--phase-file", str(tmp_path / f"{name}.t0.phase")])
        assert out0["W"] == 0
        assert out0["status"] == "OK"
        assert out0["samples_emitted"] == 0


def _write_raw_anchorbox(path: Path, d: int, R: np.ndarray, S: np.ndarray) -> None:
    import struct

    path.parent.mkdir(parents=True, exist_ok=True)
    R = np.asarray(R, dtype=np.dtype("<f4"), order="C")
    S = np.asarray(S, dtype=np.dtype("<f4"), order="C")
    with path.open("wb") as f:
        f.write(b"ANCHOR1\0")
        f.write(struct.pack("<IQQ", int(d), int(R.shape[0]), int(S.shape[0])))
        R.tofile(f)
        S.tofile(f)


def test_all_runners_filter_degenerate_boxes_consistently(tmp_path: Path):
    build = _build_dir()
    bins = {
        "LiftedRT": build / "bin" / "liftedrt_runner",
        "SweepRT": build / "bin" / "sweeprt_runner",
        "AS": build / "bin" / "anchor_runner_d2",
        "AC": build / "bin" / "anchor_runner_d2",
    }
    missing = [str(p) for p in bins.values() if not p.exists()]
    if missing:
        pytest.skip("compiled runners are not available: " + ", ".join(missing))

    # R row 1 and S row 1 are degenerate half-open boxes and must be ignored.
    R = np.array([[0, 0, 1, 1], [2, 2, 2, 3], [3, 3, 4, 4]], dtype=np.float32)
    S = np.array([[0.5, 0.5, 1.5, 1.5], [5, 5, 5, 6]], dtype=np.float32)
    data = tmp_path / "degenerate.anchorbox"
    _write_raw_anchorbox(data, 2, R, S)

    common = ["--dataset", str(data), "--samples", "8", "--sample-seed", "7", "--validate-samples", "1"]
    runners = [
        [str(bins["LiftedRT"]), *common],
        [str(bins["SweepRT"]), *common],
        [str(bins["AS"]), *common, "--family", "streaming"],
        [str(bins["AC"]), *common, "--family", "compiled"],
    ]
    for cmd in runners:
        out = _run_json([*cmd, "--phase-file", str(tmp_path / (Path(cmd[0]).name + ".phase"))])
        assert out["status"] == "OK"
        assert out["W"] == 1
        assert out["n_R_original"] == 3
        assert out["n_S_original"] == 2
        assert out["filtered_degenerate_R"] == 1
        assert out["filtered_degenerate_S"] == 1
        assert out["membership_failures"] == 0


def test_dimension_one_runners_are_available_for_validation(tmp_path: Path):
    build = _build_dir()
    bins = {
        "LiftedRT": build / "bin" / "liftedrt_runner",
        "SweepRT": build / "bin" / "sweeprt_runner",
        "AS": build / "bin" / "anchor_runner_d1",
        "AC": build / "bin" / "anchor_runner_d1",
    }
    missing = [str(p) for p in bins.values() if not p.exists()]
    if missing:
        pytest.skip("compiled d=1 runners are not available: " + ", ".join(missing))

    R = np.array([[0, 1], [1, 2], [3, 4]], dtype=np.float32)
    S = np.array([[0.5, 1.5], [2, 3], [3.5, 4.5]], dtype=np.float32)
    data = tmp_path / "toy1d.anchorbox"
    write_anchorbox(data, R, S)
    common = ["--dataset", str(data), "--samples", "12", "--sample-seed", "9", "--validate-samples", "1"]
    runners = [
        [str(bins["LiftedRT"]), *common],
        [str(bins["SweepRT"]), *common],
        [str(bins["AS"]), *common, "--family", "streaming"],
        [str(bins["AC"]), *common, "--family", "compiled"],
    ]
    for cmd in runners:
        out = _run_json([*cmd, "--phase-file", str(tmp_path / (Path(cmd[0]).name + ".phase"))])
        assert out["status"] == "OK"
        assert out["d"] == 1
        assert out["W"] == 3
        assert out["membership_failures"] == 0
