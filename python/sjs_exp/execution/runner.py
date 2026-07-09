from __future__ import annotations

import argparse
import json
import os
import resource
import shlex
import socket
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sjs_exp.planning.seeds import stable_u64
from .monitor import MemoryMonitor


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def binary_for(row: dict[str, Any], build_dir: Path) -> Path:
    d = int(row["d"])
    method = row["method"]
    if method == "ANCHOR":
        return build_dir / "bin" / f"anchor_runner_d{d}"
    if method == "LiftedRT":
        return build_dir / "bin" / "liftedrt_runner"
    if method == "SweepRT":
        return build_dir / "bin" / "sweeprt_runner"
    raise ValueError(f"unknown method {method}")


def command_for(row: dict[str, Any], build_dir: Path, validate_samples: bool, phase_file: Path) -> list[str]:
    bin_path = binary_for(row, build_dir)
    cmd = [
        str(bin_path),
        "--dataset", str(row["dataset_path"]),
        "--samples", str(row["t"]),
        "--sample-seed", str(row["sample_seed"]),
        "--validate-samples", "1" if validate_samples else "0",
        "--phase-file", str(phase_file),
    ]
    if row["method"] == "ANCHOR":
        cmd += ["--family", row.get("anchor_family", "streaming")]
        if row.get("algorithm"):
            cmd += ["--algorithm-label", str(row.get("algorithm"))]
    cmd += ["--chunk-size", str(row.get("chunk_size", 2_000_000))]
    if row["method"] == "LiftedRT":
        cmd += ["--index-side", str(row.get("liftedrt_index_side", "auto"))]
    if row.get("sample_output"):
        cmd += ["--sample-output", str(row["sample_output"])]
    return cmd


def _physical_memory_bytes() -> int:
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except Exception:
        return 0


def _children_maxrss_bytes() -> int:
    try:
        # Linux reports ru_maxrss in KiB; macOS reports bytes.  The experiment
        # environment is Linux, but keep the value conservative if it already
        # looks like bytes.
        val = int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        return val * 1024 if val < (1 << 50) else val
    except Exception:
        return 0


def _normalized_mode(mode: str) -> str:
    return "time" if mode in {"time", "timing"} else "memory"


def _ensure_run_group_id(row: dict[str, Any]) -> str:
    if row.get("run_group_id"):
        return str(row["run_group_id"])
    dataset_key = row.get("dataset_identity_key") or row.get("dataset_id") or row.get("dataset_path")
    repeat_key = row.get("seed_or_repeat_id") if row.get("seed_or_repeat_id") is not None else (row.get("data_seed") if row.get("data_seed") is not None else row.get("repeat_id") or 0)
    return "rg_" + format(stable_u64(row.get("experiment_id"), dataset_key, row.get("algorithm"), row.get("t"), repeat_key), "016x")


def run_one(
    row: dict[str, Any],
    *,
    build_dir: Path,
    mode: str,
    validate_samples: bool,
    rss_interval: float,
    memory_cap_bytes: int,
    memory_cap_fraction: float,
    enforce_memory_cap_in_time: bool = False,
) -> dict[str, Any]:
    measurement_mode = _normalized_mode(mode)
    if memory_cap_bytes <= 0 and memory_cap_fraction > 0:
        phys = _physical_memory_bytes()
        if phys > 0:
            memory_cap_bytes = int(phys * memory_cap_fraction)
    # Timing runs should not perform periodic RSS sampling.  We only attach the
    # monitor in memory mode, unless explicitly asked to enforce caps in timing.
    monitor_enabled = measurement_mode == "memory" or (enforce_memory_cap_in_time and memory_cap_bytes > 0)
    phase_fd, phase_name = tempfile.mkstemp(prefix="anchor_exp_phase_", text=True)
    os.close(phase_fd)
    phase_tmp = Path(phase_name)
    cmd = command_for(row, build_dir, validate_samples, phase_tmp)
    timeout = int(row.get("timeout_sec") or 15 * 60)
    started = datetime.now(timezone.utc).isoformat()
    if not Path(cmd[0]).exists():
        try:
            phase_tmp.unlink(missing_ok=True)
        except Exception:
            pass
        out = dict(row)
        out.update({
            "status": "ERROR",
            "error": f"runner binary not found: {cmd[0]}",
            "run_group_id": _ensure_run_group_id(row),
            "measurement_mode": measurement_mode,
            "cmd": " ".join(shlex.quote(x) for x in cmd),
            "returncode": None,
            "stderr_tail": "",
            "hostname": socket.gethostname(),
            "started_at": started,
            "finished_at": datetime.now(timezone.utc).isoformat(),
            "timeout_sec_effective": timeout,
            "memory_cap_bytes_effective": int(memory_cap_bytes or 0),
        })
        return out
    maxrss_before = _children_maxrss_bytes()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    monitor = MemoryMonitor(proc.pid, phase_tmp, interval=rss_interval, cap_bytes=memory_cap_bytes if monitor_enabled else 0) if monitor_enabled else None
    deadline = time.time() + timeout
    status_override = None
    while proc.poll() is None:
        if monitor is not None:
            monitor.tick()
            if monitor.killed_for_oom:
                proc.kill()
                status_override = "OOM"
                break
        if time.time() > deadline:
            proc.kill()
            status_override = "TO"
            break
        time.sleep(rss_interval if monitor is not None else 0.05)
    stdout, stderr = proc.communicate()
    os_maxrss_after = _children_maxrss_bytes()
    os_maxrss_delta = max(0, os_maxrss_after - maxrss_before) if os_maxrss_after else None
    mem = None
    if monitor is not None:
        monitor.tick()
        mem = monitor.summarize()
    try:
        phase_tmp.unlink(missing_ok=True)
    except Exception:
        pass

    try:
        payload = json.loads(stdout.strip().splitlines()[-1]) if stdout.strip() else {}
    except Exception:
        payload = {"status": "ERROR", "error": "failed to parse runner stdout", "stdout": stdout[-4000:]}
    err_text = str(payload.get("error") or stderr.strip() or stdout.strip())
    if status_override:
        payload["status"] = status_override
        detail = stderr.strip() or stdout.strip() or f"runner terminated with status {status_override}"
        payload["error"] = detail[-4000:]
        payload["status_reason"] = status_override
    elif proc.returncode != 0 and payload.get("status") != "UNSUPPORTED":
        payload["status"] = payload.get("status") or "ERROR"
        payload["error"] = err_text[-4000:]

    out = dict(row)
    out.update(payload)
    out["run_group_id"] = _ensure_run_group_id(row)
    out["measurement_mode"] = measurement_mode
    out["sample_chunk_size"] = int(row.get("chunk_size", 2_000_000))
    out["cmd"] = " ".join(shlex.quote(x) for x in cmd)
    out["returncode"] = proc.returncode
    out["stderr_tail"] = stderr[-4000:]
    out["hostname"] = socket.gethostname()
    out["started_at"] = started
    out["finished_at"] = datetime.now(timezone.utc).isoformat()
    out["timeout_sec_effective"] = timeout
    out["memory_cap_bytes_effective"] = int(memory_cap_bytes or 0)
    # OSMaxRSS is derived from the process-wide RUSAGE_CHILDREN high-water mark.
    # It is diagnostic only; memory-mode ProcfsVmHWM/PeakRSS is the preferred
    # per-run source because ru_maxrss is not reset between child processes.
    out["OSMaxRSS"] = int(os_maxrss_delta) if os_maxrss_delta is not None else None
    out["OSMaxRSS_scope"] = "process_children_high_water_delta_diagnostic"
    if mem is not None and measurement_mode == "memory":
        out["PeakRSS"] = mem.PeakRSS if mem.PeakRSS is not None else out["OSMaxRSS"]
        out["CountPeakRSS"] = mem.CountPeakRSS
        out["SamplePeakRSS"] = mem.SamplePeakRSS
        out["RSSAfterCount"] = mem.RSSAfterCount
        out["RSSAfterCount_source"] = mem.RSSAfterCount_source
        out["ProcfsVmHWM"] = mem.ProcfsVmHWM
        out["rss_sample_period_ms"] = int(round(rss_interval * 1000.0))
        out["rss_sample_count"] = mem.rss_sample_count
        out["memory_profile_quality"] = mem.memory_profile_quality
        out["PeakRSS_source"] = "procfs_vmhwm_or_periodic" if mem.PeakRSS is not None else "os_rusage_fallback"
    else:
        out.setdefault("PeakRSS", None)
        out.setdefault("CountPeakRSS", None)
        out.setdefault("SamplePeakRSS", None)
        out.setdefault("RSSAfterCount", None)
        out.setdefault("RSSAfterCount_source", None)
        out.setdefault("ProcfsVmHWM", None)
        out.setdefault("rss_sample_period_ms", None)
        out.setdefault("rss_sample_count", None)
        out.setdefault("memory_profile_quality", None)
        out.setdefault("PeakRSS_source", None)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--build-dir", type=Path, default=repo_root() / "build")
    p.add_argument("--mode", choices=["time", "timing", "memory"], default="time")
    p.add_argument("--validate-samples", action="store_true")
    p.add_argument("--rss-interval-ms", type=int, default=100)
    p.add_argument("--memory-cap-bytes", type=int, default=0)
    p.add_argument("--memory-cap-fraction", type=float, default=0.0, help="use e.g. 0.8 to cap memory-mode runs at 80%% of physical RAM")
    p.add_argument("--enforce-memory-cap-in-time", action="store_true")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--overwrite", action="store_true", help="replace the output JSONL before running instead of appending")
    args = p.parse_args(argv)
    rows = [json.loads(line) for line in args.plan.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        rows = rows[: args.limit]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.overwrite and args.out.exists():
        args.out.unlink()
    mode = _normalized_mode(args.mode)
    with args.out.open("a", encoding="utf-8") as f:
        for i, row in enumerate(rows, 1):
            cap_fraction = float(args.memory_cap_fraction or row.get("memory_cap_fraction") or 0.0)
            result = run_one(
                row,
                build_dir=args.build_dir,
                mode=mode,
                validate_samples=args.validate_samples,
                rss_interval=args.rss_interval_ms / 1000.0,
                memory_cap_bytes=int(args.memory_cap_bytes),
                memory_cap_fraction=cap_fraction,
                enforce_memory_cap_in_time=args.enforce_memory_cap_in_time,
            )
            result["raw_output_append_mode"] = "overwrite" if args.overwrite else "append"
            f.write(json.dumps(result, sort_keys=True) + "\n")
            f.flush()
            print(f"[{i}/{len(rows)}] {result.get('measurement_mode')} {result.get('algorithm')} {result.get('dataset_id')} -> {result.get('status')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
