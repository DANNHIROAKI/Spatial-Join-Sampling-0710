from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
try:
    import pyarrow as pa  # type: ignore
    import pyarrow.compute as pc  # type: ignore
    import pyarrow.parquet as pq  # type: ignore
except Exception:  # pragma: no cover - optional runtime dependency
    pa = pc = pq = None


def _require_pyarrow() -> None:
    if pa is None or pc is None or pq is None:
        raise ImportError("pyarrow is required to build COCO workloads")

from .box_binary import rank_compress, write_anchorbox, write_meta
from .real_common import dataframe_key_hash, list_hash, numeric_summary, source_fingerprint, stable_hash_hex

DEFAULT_SOURCE_ROOT = Path("data/raw/coco-spatial-1b")




def _parquet_column_names(path: Path) -> set[str]:
    if pq is None:
        return set()
    return set(pq.read_schema(path).names)

def _parse_ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def _shard_start(path: Path) -> int | None:
    m = re.match(r"shard-(\d+)\.parquet$", path.name)
    return int(m.group(1)) if m else None


def _all_rect_files(source_root: Path) -> list[Path]:
    _require_pyarrow()
    rect_root = source_root / "data" / "rects"
    if not rect_root.exists():
        raise FileNotFoundError(f"COCO rect root not found: {rect_root}")
    files: list[Path] = []
    for split in ("train2017", "val2017"):
        files.extend(sorted((rect_root / split).glob("shard-*.parquet")))
    if not files:
        raise FileNotFoundError(f"no COCO rect shards found under {rect_root}")
    return files


def _rect_files_for_z_range(source_root: Path, min_z: int, max_z: int) -> list[Path]:
    files: list[Path] = []
    for path in _all_rect_files(source_root):
        start = _shard_start(path)
        if start is None:
            continue
        if start <= max_z and start + 1024 > min_z:
            files.append(path)
    if not files:
        raise FileNotFoundError(f"no COCO rect shards overlap z_idx range [{min_z}, {max_z}]")
    return files


def _images_table(source_root: Path) -> pd.DataFrame:
    _require_pyarrow()
    path = source_root / "data" / "images.parquet"
    if not path.exists():
        raise FileNotFoundError(f"COCO image table not found: {path}")
    names = _parquet_column_names(path)
    cols = ["split", "coco_image_id", "z_idx"]
    for c in ["width", "height", "image_width", "image_height"]:
        if c in names and c not in cols:
            cols.append(c)
    table = pq.read_table(path, columns=cols)
    images = table.to_pandas()
    images["split"] = images["split"].astype(str)
    images["coco_image_id"] = images["coco_image_id"].astype(str)
    images["z_idx"] = images["z_idx"].astype(int)
    return images


def _candidate_images_with_10000(source_root: Path) -> pd.DataFrame:
    images = _images_table(source_root)
    counts: dict[int, int] = {}
    for path in _all_rect_files(source_root):
        table = pq.read_table(path, columns=["z_min", "type", "rank"])
        mask = pc.and_(pc.equal(table["type"], 1), pc.and_(pc.greater_equal(table["rank"], 1), pc.less_equal(table["rank"], 10_000)))
        selected = table.filter(mask)
        if selected.num_rows:
            df = selected.select(["z_min"]).to_pandas()
            vc = df["z_min"].astype(int).value_counts()
            for z, c in vc.items():
                counts[int(z)] = counts.get(int(z), 0) + int(c)
    if not counts:
        raise ValueError("no COCO images with proposal rows found")
    counts_df = pd.DataFrame({"z_idx": list(counts.keys()), "proposal_count_top10000": list(counts.values())})
    out = images.merge(counts_df, on="z_idx", how="inner")
    out = out[out["proposal_count_top10000"] >= 10_000].copy()
    if out.empty:
        raise ValueError("no candidate images with at least 10000 proposals")
    out["image_hash"] = [stable_hash_hex("coco-image-shard", row.split, row.coco_image_id) for row in out.itertuples(index=False)]
    return out.sort_values(["image_hash", "split", "coco_image_id"], kind="mergesort").reset_index(drop=True)


def _select_image_shard(source_root: Path, shard_id: int, images_per_shard: int, *, candidates: pd.DataFrame | None = None) -> pd.DataFrame:
    if candidates is None:
        candidates = _candidate_images_with_10000(source_root)
    start = shard_id * images_per_shard
    stop = start + images_per_shard
    if len(candidates) < stop:
        raise ValueError(f"COCO candidate pool has {len(candidates)} images, need shard {shard_id} ending at {stop}")
    shard = candidates.iloc[start:stop].copy().reset_index(drop=True)
    shard["z_slice"] = np.arange(len(shard), dtype=np.int64)
    return shard


def _read_native_proposals(source_root: Path, z_indices: list[int]) -> pd.DataFrame:
    min_z, max_z = min(z_indices), max(z_indices)
    files = _rect_files_for_z_range(source_root, min_z, max_z)
    wanted_z = pa.array(z_indices, type=pa.int32())
    base_columns = ["rect_id", "z_min", "z_max", "min_x", "min_y", "max_x", "max_y", "type", "rank", "coco_image_id"]
    optional = ["score", "proposal_score", "objectness_score"]
    frames: list[pd.DataFrame] = []
    for path in files:
        names = _parquet_column_names(path)
        columns = base_columns + [c for c in optional if c in names]
        table = pq.read_table(path, columns=columns)
        mask = pc.and_(pc.and_(pc.is_in(table["z_min"], value_set=wanted_z), pc.equal(table["type"], 1)), pc.and_(pc.greater_equal(table["rank"], 1), pc.less_equal(table["rank"], 10_000)))
        selected = table.filter(mask)
        if selected.num_rows:
            frames.append(selected.to_pandas())
    if not frames:
        raise ValueError("no native proposal rows selected for COCO-R2")
    df = pd.concat(frames, ignore_index=True)
    counts = df.groupby("z_min").size().to_dict()
    bad = {z: int(counts.get(z, 0)) for z in z_indices if int(counts.get(z, 0)) != 10_000}
    if bad:
        raise ValueError(f"each selected image must have exactly 10000 proposals; bad counts: {dict(list(bad.items())[:10])}")
    return df.sort_values(["z_min", "rank"], kind="mergesort").reset_index(drop=True)


def _proposal_hash(row: pd.Series) -> str:
    return stable_hash_hex(
        "coco-proposal-split",
        str(row["coco_image_id"]),
        int(row["rank"]),
        int(round(float(row["min_x"]))),
        int(round(float(row["min_y"]))),
        int(round(float(row["max_x"]))),
        int(round(float(row["max_y"]))),
    )


def _boxes_from_rows(rows: pd.DataFrame, z_map: dict[int, int]) -> np.ndarray:
    arr = rows[["min_x", "min_y", "z_min", "max_x", "max_y", "z_max"]].to_numpy(dtype=np.float64, copy=True)
    # Re-map z to deterministic 0..images_per_shard-1 slices inside the shard.
    z0 = rows["z_min"].map(lambda z: z_map[int(z)]).to_numpy(dtype=np.float64)
    arr[:, 2] = z0
    arr[:, 5] = z0 + 1.0
    if not np.all(arr[:, :3] < arr[:, 3:]):
        raise ValueError("COCO selected proposals contain degenerate boxes")
    return arr


def build_coco_shard(source_root: Path, out_dir: Path, shard_id: int, images_per_shard: int = 100, dataset_prefix: str = "COCO_1M", candidate_images: pd.DataFrame | None = None) -> tuple[Path, Path]:
    images = _select_image_shard(source_root, shard_id, images_per_shard, candidates=candidate_images)
    z_indices = [int(x) for x in images["z_idx"].tolist()]
    z_map = {int(row.z_idx): int(row.z_slice) for row in images.itertuples(index=False)}
    df = _read_native_proposals(source_root, z_indices)
    r_parts: list[pd.DataFrame] = []
    s_parts: list[pd.DataFrame] = []
    rank_summary: dict[str, list[float]] = {"R": [], "S": []}
    for z in z_indices:
        g = df[df["z_min"] == z].copy()
        g["proposal_hash"] = [_proposal_hash(row) for _, row in g.iterrows()]
        g = g.sort_values(["proposal_hash", "rank", "rect_id"], kind="mergesort").reset_index(drop=True)
        r = g.iloc[:5000].copy()
        s = g.iloc[5000:10000].copy()
        if len(r) != 5000 or len(s) != 5000:
            raise ValueError(f"z_idx={z} has split sizes R={len(r)} S={len(s)}, expected 5000/5000")
        r_parts.append(r)
        s_parts.append(s)
        rank_summary["R"].extend(r["rank"].astype(float).tolist())
        rank_summary["S"].extend(s["rank"].astype(float).tolist())
    R_df = pd.concat(r_parts, ignore_index=True)
    S_df = pd.concat(s_parts, ignore_index=True)
    R = _boxes_from_rows(R_df, z_map)
    S = _boxes_from_rows(S_df, z_map)
    R32, S32, cmeta = rank_compress(R, S)
    out_dir.mkdir(parents=True, exist_ok=True)
    subset_id = f"coco_hash_shard_{shard_id}"
    dataset_id = f"{dataset_prefix}_{subset_id}"
    box_path = out_dir / f"{dataset_id}.anchorbox"
    meta_path = out_dir / f"{dataset_id}.meta.json"
    write_anchorbox(box_path, R32, S32)
    area_R = (R_df["max_x"] - R_df["min_x"]) * (R_df["max_y"] - R_df["min_y"])
    area_S = (S_df["max_x"] - S_df["min_x"]) * (S_df["max_y"] - S_df["min_y"])
    score_col = next((c for c in ["score", "proposal_score", "objectness_score"] if c in R_df.columns and c in S_df.columns), None)
    score_summary = None if score_col is None else {"R": numeric_summary(R_df[score_col]), "S": numeric_summary(S_df[score_col]), "column": score_col}
    width_col = "width" if "width" in images.columns else ("image_width" if "image_width" in images.columns else None)
    height_col = "height" if "height" in images.columns else ("image_height" if "image_height" in images.columns else None)
    image_size_summary = {"status": "not_available_in_images_table"}
    if width_col is not None and height_col is not None:
        image_size_summary = {"width": numeric_summary(images[width_col]), "height": numeric_summary(images[height_col]), "columns": [width_col, height_col]}
    write_meta(meta_path, {
        "dataset_id": dataset_id,
        "dataset_type": "real",
        "source": "COCO",
        "real_dataset": "COCO-1M",
        "workload": "COCO-R2",
        "subset_id": subset_id,
        "image_shard_id": subset_id,
        "split_method": "coco_hash_image_shards",
        "stratification_id": "image_hash_shard",
        "image_selection_method": "coco_hash_image_shards_100x3" if images_per_shard == 100 else "coco_hash_image_shards",
        "proposal_split_method": "coco_per_image_hash_balanced_5000_5000",
        "proposal_source": "native_rpn_proposals_rank_1_to_10000_per_image",
        "num_images": int(images_per_shard),
        "selected_z_idx_hash": list_hash(z_indices),
        "selected_image_table_hash": dataframe_key_hash(images, ["split", "coco_image_id", "z_idx"]),
        "n_R": int(R32.shape[0]),
        "n_S": int(S32.shape[0]),
        "d": 3,
        "interval_semantics": "half_open_strict",
        "box_coordinate_convention": "native proposal [min_x,min_y,max_x,max_y] interpreted as half-open continuous boxes; z remapped to non-overlapping [slice,slice+1)",
        "zero_area_policy": "reject_degenerate_before_anchorbox_write",
        "coordinate_transform": cmeta,
        "proposal_rank_summary_R/S": {"R": numeric_summary(rank_summary["R"]), "S": numeric_summary(rank_summary["S"])},
        "proposal_score_summary_R/S": score_summary,
        "proposal_area_summary_R/S": {"R": numeric_summary(area_R), "S": numeric_summary(area_S)},
        "image_size_summary": image_size_summary,
        "source_root": str(source_root),
        "source_fingerprint": source_fingerprint(source_root),
        "selected_subset_hash": {"R": dataframe_key_hash(R_df, ["z_min", "rank", "rect_id"]), "S": dataframe_key_hash(S_df, ["z_min", "rank", "rect_id"])},
        "generation": {"created_at": datetime.now(timezone.utc).isoformat(), "script": "sjs_exp.data.real_coco"},
    })
    return box_path, meta_path


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build Setup-aligned COCO-R2 hash image shards and per-image hash-balanced proposal splits.")
    p.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    p.add_argument("--out-dir", type=Path, default=Path("data/real_workloads"))
    p.add_argument("--shards", default="0,1,2", help="comma-separated shard ids")
    p.add_argument("--images-per-shard", type=int, default=100)
    p.add_argument("--dataset-prefix", default="COCO_1M")
    args = p.parse_args(argv)
    generated = []
    shard_ids = _parse_ints(args.shards)
    candidate_images = _candidate_images_with_10000(args.source_root)
    for q in shard_ids:
        box_path, meta_path = build_coco_shard(args.source_root, args.out_dir, q, images_per_shard=args.images_per_shard, dataset_prefix=args.dataset_prefix, candidate_images=candidate_images)
        generated.append({"shard": q, "anchorbox": str(box_path), "meta": str(meta_path)})
        print(f"wrote {box_path}")
        print(f"wrote {meta_path}")
    print({"generated": generated})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
