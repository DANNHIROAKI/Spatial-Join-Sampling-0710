from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Literal, Tuple
import json
import struct
import numpy as np

MAGIC = b"ANCHOR1\0"

@dataclass(frozen=True)
class BoxArrays:
    R: np.ndarray  # (nR, 2d), float32 preferred
    S: np.ndarray  # (nS, 2d)

    @property
    def d(self) -> int:
        if self.R.ndim != 2 or self.S.ndim != 2 or self.R.shape[1] != self.S.shape[1] or self.R.shape[1] % 2:
            raise ValueError("R and S must be 2D arrays with same even width [lo..., hi...]")
        return self.R.shape[1] // 2


DegeneratePolicy = Literal["error", "filter"]


def validate_boxes(arr: np.ndarray, d: int, name: str) -> None:
    if arr.ndim != 2 or arr.shape[1] != 2 * d:
        raise ValueError(f"{name} must have shape (n, {2*d})")
    lo = arr[:, :d]
    hi = arr[:, d:]
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN/Inf")
    if not np.all(lo < hi):
        bad = int(np.where(~np.all(lo < hi, axis=1))[0][0])
        raise ValueError(f"{name} contains degenerate box at row {bad}")


def _filter_degenerate_rows(arr: np.ndarray, d: int, name: str) -> tuple[np.ndarray, int]:
    if arr.ndim != 2 or arr.shape[1] != 2 * d:
        raise ValueError(f"{name} must have shape (n, {2*d})")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains NaN/Inf")
    lo = arr[:, :d]
    hi = arr[:, d:]
    keep = np.all(lo < hi, axis=1)
    return np.ascontiguousarray(arr[keep]), int(np.count_nonzero(~keep))


def write_anchorbox(path: str | Path, R: np.ndarray, S: np.ndarray, *, degenerate_policy: DegeneratePolicy = "error") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Payload is specified as little-endian float32.  ``<f4`` keeps the file
    # portable and avoids silently writing native-endian floats on big-endian
    # platforms.
    R = np.asarray(R, dtype=np.dtype("<f4"), order="C")
    S = np.asarray(S, dtype=np.dtype("<f4"), order="C")
    if R.ndim != 2 or S.ndim != 2 or R.shape[1] != S.shape[1] or R.shape[1] % 2:
        raise ValueError("R and S must be 2D arrays with same even width")
    d = R.shape[1] // 2
    if degenerate_policy == "error":
        validate_boxes(R, d, "R")
        validate_boxes(S, d, "S")
    elif degenerate_policy == "filter":
        R, filtered_R = _filter_degenerate_rows(R, d, "R")
        S, filtered_S = _filter_degenerate_rows(S, d, "S")
        if filtered_R or filtered_S:
            # Header counts intentionally describe the filtered payload.  Real
            # data builders should record original counts and filter counts in
            # their sidecar manifest when they use this policy.
            pass
    else:
        raise ValueError("degenerate_policy must be 'error' or 'filter'")
    with path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<IQQ", d, R.shape[0], S.shape[0]))
        R.tofile(f)
        S.tofile(f)


def read_header(path: str | Path) -> Dict[str, int]:
    path = Path(path)
    with path.open("rb") as f:
        magic = f.read(8)
        if magic != MAGIC:
            raise ValueError(f"invalid magic in {path}")
        payload = f.read(20)
        if len(payload) != 20:
            raise ValueError(f"payload too short in {path}: incomplete header")
        d, nR, nS = struct.unpack("<IQQ", payload)
    return {"d": int(d), "n_R": int(nR), "n_S": int(nS)}


def read_anchorbox(path: str | Path) -> BoxArrays:
    path = Path(path)
    h = read_header(path)
    d, nR, nS = h["d"], h["n_R"], h["n_S"]
    count = (nR + nS) * 2 * d
    expected_size = 28 + count * np.dtype("<f4").itemsize
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        if actual_size < expected_size:
            raise ValueError(f"payload too short in {path}: expected {expected_size} bytes, found {actual_size}")
        raise ValueError(f"payload has trailing bytes in {path}: expected {expected_size} bytes, found {actual_size}")
    with path.open("rb") as f:
        f.seek(28)
        raw = np.fromfile(f, dtype=np.dtype("<f4"), count=count)
    if raw.size != count:
        raise ValueError(f"payload too short in {path}")
    R = raw[: nR * 2 * d].reshape(nR, 2 * d)
    S = raw[nR * 2 * d :].reshape(nS, 2 * d)
    return BoxArrays(R=R, S=S)


def write_meta(path: str | Path, meta: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


def rank_compress(R: np.ndarray, S: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    R = np.asarray(R)
    S = np.asarray(S)
    if R.ndim != 2 or S.ndim != 2 or R.shape[1] != S.shape[1] or R.shape[1] % 2:
        raise ValueError("R/S shape mismatch")
    d = R.shape[1] // 2
    outR = np.empty_like(R, dtype=np.dtype("<f4"))
    outS = np.empty_like(S, dtype=np.dtype("<f4"))
    counts = []
    for a in range(d):
        endpoints = np.concatenate([R[:, a], R[:, d + a], S[:, a], S[:, d + a]])
        uniq = np.unique(endpoints)
        if uniq.size >= 2**24:
            raise ValueError(f"dimension {a} has {uniq.size} unique endpoints, too many for exact float32 ranks")
        counts.append(int(uniq.size))
        # np.searchsorted preserves ordering and maps equal endpoints to equal ranks.
        outR[:, a] = np.searchsorted(uniq, R[:, a]).astype(np.float32)
        outR[:, d + a] = np.searchsorted(uniq, R[:, d + a]).astype(np.float32)
        outS[:, a] = np.searchsorted(uniq, S[:, a]).astype(np.float32)
        outS[:, d + a] = np.searchsorted(uniq, S[:, d + a]).astype(np.float32)
    meta = {
        "type": "rank_compress",
        "preserves": "strict_endpoint_order",
        "per_dimension_unique_endpoints": counts,
    }
    return outR, outS, meta
