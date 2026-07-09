from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from sjs_exp.execution.runner import command_for


def _row(method: str) -> dict:
    row = {
        "method": method,
        "d": 2,
        "dataset_path": "data/toy.anchorbox",
        "t": 123,
        "sample_seed": 7,
        "chunk_size": 456,
    }
    if method == "ANCHOR":
        row.update({"anchor_family": "streaming", "algorithm": "AS"})
    if method == "LiftedRT":
        row.update({"liftedrt_index_side": "auto"})
    return row


def test_runner_help_does_not_crash():
    proc = subprocess.run(
        [sys.executable, "-m", "sjs_exp.execution.runner", "--help"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--memory-cap-fraction" in proc.stdout


def test_command_for_passes_chunk_size_to_all_methods(tmp_path: Path):
    phase = tmp_path / "phase.txt"
    build = tmp_path / "build"
    for method in ["ANCHOR", "LiftedRT", "SweepRT"]:
        cmd = command_for(_row(method), build, validate_samples=False, phase_file=phase)
        assert "--chunk-size" in cmd
        assert cmd[cmd.index("--chunk-size") + 1] == "456"
