from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Optional


def _status_value_bytes(pid: int, key: str) -> Optional[int]:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith(key + ":"):
                    parts = line.split()
                    return int(parts[1]) * 1024
    except FileNotFoundError:
        return None
    return None


def rss_bytes(pid: int) -> Optional[int]:
    return _status_value_bytes(pid, "VmRSS")


def hwm_bytes(pid: int) -> Optional[int]:
    return _status_value_bytes(pid, "VmHWM")


def read_phase(path: Path | None) -> str:
    if path is None:
        return "unknown"
    try:
        return path.read_text(encoding="utf-8").strip() or "unknown"
    except FileNotFoundError:
        return "unknown"


@dataclass
class MemorySummary:
    PeakRSS: int | None = None
    CountPeakRSS: int | None = None
    SamplePeakRSS: int | None = None
    RSSAfterCount: int | None = None
    RSSAfterCount_source: str | None = None
    ProcfsVmHWM: int | None = None
    killed_for_oom: bool = False
    rss_sample_count: int = 0
    memory_profile_quality: str = "no_samples"


class MemoryMonitor:
    def __init__(self, pid: int, phase_file: Path | None, interval: float = 0.1, cap_bytes: int = 0):
        self.pid = pid
        self.phase_file = phase_file
        self.interval = interval
        self.cap_bytes = cap_bytes
        self.samples: list[tuple[float, int, str]] = []
        self.hwm_samples: list[int] = []
        self.killed_for_oom = False

    def tick(self) -> bool:
        rss = rss_bytes(self.pid)
        hwm = hwm_bytes(self.pid)
        if hwm is not None:
            self.hwm_samples.append(hwm)
        if rss is None:
            return False
        phase = read_phase(self.phase_file)
        self.samples.append((time.time(), rss, phase))
        observed = max(rss, hwm or rss)
        if self.cap_bytes and observed > self.cap_bytes:
            self.killed_for_oom = True
        return True

    def summarize(self) -> MemorySummary:
        hwm_peak = max(self.hwm_samples) if self.hwm_samples else None
        if not self.samples:
            return MemorySummary(PeakRSS=hwm_peak, ProcfsVmHWM=hwm_peak, killed_for_oom=self.killed_for_oom, rss_sample_count=0, memory_profile_quality="hwm_only" if hwm_peak is not None else "no_samples")
        sampled_peak = max(r for _, r, _ in self.samples)
        peak = max(sampled_peak, hwm_peak or sampled_peak)
        count_vals = [r for _, r, p in self.samples if p in {"count", "after_count"}]
        sample_vals = [r for _, r, p in self.samples if p == "sample"]
        rss_after_count = None
        rss_after_count_source = None
        after_count_vals = [r for _, r, p in self.samples if p == "after_count"]
        if after_count_vals:
            rss_after_count = after_count_vals[-1]
            rss_after_count_source = "after_count_phase_sample"
        else:
            last_count_before_sample = None
            seen_sample = False
            first_sample = None
            for _, r, p in self.samples:
                if p == "sample":
                    seen_sample = True
                    first_sample = r if first_sample is None else first_sample
                    break
                if p == "count":
                    last_count_before_sample = r
            if last_count_before_sample is not None:
                rss_after_count = last_count_before_sample
                rss_after_count_source = "last_count_phase_sample_before_sample"
            else:
                rss_after_count = first_sample
                rss_after_count_source = "first_sample_phase_fallback" if first_sample is not None else None
        quality = "phase_resolved" if count_vals and sample_vals else "peak_only_sampled"
        return MemorySummary(
            PeakRSS=peak,
            CountPeakRSS=max(count_vals) if count_vals else None,
            SamplePeakRSS=max(sample_vals) if sample_vals else None,
            RSSAfterCount=rss_after_count,
            RSSAfterCount_source=rss_after_count_source,
            ProcfsVmHWM=hwm_peak,
            killed_for_oom=self.killed_for_oom,
            rss_sample_count=len(self.samples),
            memory_profile_quality=quality,
        )
