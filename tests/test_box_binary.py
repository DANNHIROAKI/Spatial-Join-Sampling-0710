from pathlib import Path

import numpy as np
import pytest

from sjs_exp.data.box_binary import read_anchorbox, read_header, rank_compress, write_anchorbox


def test_roundtrip(tmp_path: Path):
    R = np.array([[0, 0, 1, 1], [2, 2, 3, 3]], dtype=np.float32)
    S = np.array([[0.5, 0.5, 1.5, 1.5]], dtype=np.float32)
    p = tmp_path / "x.anchorbox"
    write_anchorbox(p, R, S)
    assert read_header(p) == {"d": 2, "n_R": 2, "n_S": 1}
    ds = read_anchorbox(p)
    assert np.allclose(ds.R, R)
    assert np.allclose(ds.S, S)


def test_rank_compress_preserves_order():
    R = np.array([[10, 100, 20, 200]], dtype=np.int64)
    S = np.array([[15, 50, 30, 150]], dtype=np.int64)
    Rc, Sc, meta = rank_compress(R, S)
    assert meta["type"] == "rank_compress"
    assert Rc.dtype == np.float32
    assert Rc[0, 0] < Sc[0, 2]
    assert Sc[0, 0] < Rc[0, 2]


def test_write_anchorbox_can_filter_degenerate_rows_when_requested(tmp_path: Path):
    R = np.array([[0, 0, 1, 1], [2, 2, 2, 3]], dtype=np.float32)
    S = np.array([[0.5, 0.5, 1.5, 1.5], [3, 3, 4, 4]], dtype=np.float32)
    p = tmp_path / "filtered.anchorbox"
    write_anchorbox(p, R, S, degenerate_policy="filter")
    assert read_header(p) == {"d": 2, "n_R": 1, "n_S": 2}
    ds = read_anchorbox(p)
    assert np.all(ds.R[:, :2] < ds.R[:, 2:])


def test_read_anchorbox_rejects_trailing_bytes(tmp_path: Path):
    R = np.array([[0, 0, 1, 1]], dtype=np.float32)
    S = np.array([[0.5, 0.5, 1.5, 1.5]], dtype=np.float32)
    p = tmp_path / "trailing.anchorbox"
    write_anchorbox(p, R, S)
    with p.open("ab") as f:
        f.write(b"junk")
    with pytest.raises(ValueError, match="trailing bytes|expected"):
        read_anchorbox(p)
