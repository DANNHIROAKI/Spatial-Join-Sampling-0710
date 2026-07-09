#!/usr/bin/env python3
"""Write a tiny 2D .anchorbox file that can be consumed by anchor_runner_d2."""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

MAGIC = b"ANCHOR1\0"


def write_anchorbox(path: Path, R: np.ndarray, S: np.ndarray) -> None:
    R = np.asarray(R, dtype=np.float32, order="C")
    S = np.asarray(S, dtype=np.float32, order="C")
    if R.ndim != 2 or S.ndim != 2 or R.shape[1] != S.shape[1] or R.shape[1] % 2:
        raise ValueError("R/S must have shape (n, 2*d) with the same d")
    d = R.shape[1] // 2
    if not np.all(R[:, :d] < R[:, d:]) or not np.all(S[:, :d] < S[:, d:]):
        raise ValueError("all boxes must be non-degenerate half-open boxes [lo, hi)")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<IQQ", d, R.shape[0], S.shape[0]))
        R.tofile(f)
        S.tofile(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("output", type=Path, nargs="?", default=Path("examples/toy2d.anchorbox"))
    args = ap.parse_args()
    R = np.array([
        [0.0, 0.0, 2.0, 2.0],
        [1.0, 1.0, 3.0, 3.0],
        [3.0, 0.0, 4.0, 1.0],
    ], dtype=np.float32)
    S = np.array([
        [0.5, 0.5, 1.5, 1.5],
        [2.0, 2.0, 4.0, 4.0],
        [4.0, 4.0, 5.0, 5.0],
    ], dtype=np.float32)
    write_anchorbox(args.output, R, S)
    print(args.output)


if __name__ == "__main__":
    main()
