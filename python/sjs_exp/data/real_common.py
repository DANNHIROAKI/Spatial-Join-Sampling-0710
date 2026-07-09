from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
import hashlib
import json
import math

import pandas as pd


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"} or path.is_dir():
        return pd.read_parquet(path)
    if suffix in {".csv", ".csv.gz"}:
        return pd.read_csv(path)
    if suffix in {".json", ".jsonl"}:
        return pd.read_json(path, lines=suffix == ".jsonl")
    raise ValueError(f"unsupported table format: {path}")


def sha256_file(path: str | Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def source_fingerprint(path: str | Path, *, max_files: int = 10_000, content_hash_max_bytes: int = 16 * 1024 * 1024) -> dict[str, Any]:
    root = Path(path)
    if not root.exists():
        return {"path": str(root), "exists": False}
    if root.is_file():
        all_files = [root]
        base = root.parent
    else:
        all_files = sorted(p for p in root.rglob("*") if p.is_file())
        base = root
    entries: list[dict[str, Any]] = []
    for p in all_files[:max_files]:
        st = p.stat()
        rel = p.relative_to(base).as_posix()
        item: dict[str, Any] = {"path": rel, "size_bytes": int(st.st_size)}
        if st.st_size <= content_hash_max_bytes:
            item["sha256"] = sha256_file(p)
        entries.append(item)
    normalized = json.dumps(entries, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "path": str(root), "exists": True, "kind": "file" if root.is_file() else "directory",
        "num_files_recorded": len(entries), "truncated": len(all_files) > len(entries),
        "content_hash_max_bytes": int(content_hash_max_bytes),
        "stat_manifest_sha256": hashlib.sha256(normalized).hexdigest(),
        "files": entries[:100],
    }


def _json_payload(parts: Sequence[Any]) -> bytes:
    return json.dumps(list(parts), ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")


def stable_json_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")).hexdigest()


def stable_hash_bytes(*parts: Any, digest_size: int = 16, person: str | None = None) -> bytes:
    kwargs: dict[str, Any] = {"digest_size": digest_size}
    if person is not None:
        kwargs["person"] = str(person).encode("utf-8")[:16]
    h = hashlib.blake2b(**kwargs)
    for part in parts:
        payload = json.dumps(part, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")
        h.update(len(payload).to_bytes(8, "little"))
        h.update(payload)
    return h.digest()


def stable_hash_hex(*parts: Any, digest_size: int = 16, person: str | None = None) -> str:
    return stable_hash_bytes(*parts, digest_size=digest_size, person=person).hex()


def stable_hash_u64(*parts: Any) -> int:
    return int.from_bytes(stable_hash_bytes(*parts, digest_size=8), "big", signed=False)


def stable_u64_hash(*parts: Any, person: str = "sjs-exp") -> int:
    payload = _json_payload(parts)
    h = hashlib.blake2b(payload, digest_size=8, person=person.encode("utf-8")[:16])
    return int.from_bytes(h.digest(), "big", signed=False)


def stable_hash_int(namespace: str, *parts: Any, bits: int = 128) -> int:
    if bits <= 0 or bits > 256:
        raise ValueError("bits must be in 1..256")
    digest = hashlib.sha256(_json_payload([namespace, *parts])).digest()
    value = int.from_bytes(digest, "big")
    return value if bits == 256 else (value >> (256 - bits))


def dataframe_key_hash(df: pd.DataFrame, columns: Sequence[str]) -> str:
    h = hashlib.sha256()
    cols = list(columns)
    h.update(json.dumps(cols, sort_keys=False).encode("utf-8"))
    for row in df.loc[:, cols].itertuples(index=False, name=None):
        h.update(json.dumps(row, ensure_ascii=False, default=str, separators=(",", ":")).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def list_hash(values: Iterable[Any]) -> str:
    return stable_json_hash(list(values))


def manifest_with_hash(manifest: Mapping[str, Any] | None) -> dict[str, Any]:
    obj = dict(manifest or {})
    return {"present": bool(obj), "sha256": stable_json_hash(obj) if obj else None, "manifest": obj}


def largest_remainder_quotas(counts: Mapping[Any, int], total: int, *, namespace: str) -> dict[Any, int]:
    clean = {k: int(v) for k, v in counts.items() if int(v) > 0}
    denom = sum(clean.values())
    if total < 0 or total > denom:
        raise ValueError(f"quota {total} outside [0,{denom}]")
    quotas: dict[Any, int] = {}
    remainders: list[tuple[float, int, Any]] = []
    used = 0
    for key, count in clean.items():
        exact = total * count / denom if denom else 0.0
        base = min(int(math.floor(exact)), count)
        quotas[key] = base
        used += base
        remainders.append((exact - base, stable_hash_int(namespace, key), key))
    remaining = total - used
    for _, _, key in sorted(remainders, key=lambda x: (-x[0], x[1])):
        if remaining <= 0:
            break
        if quotas[key] < clean[key]:
            quotas[key] += 1
            remaining -= 1
    if sum(quotas.values()) != total:
        raise RuntimeError("largest-remainder quota allocation failed")
    return quotas


def quota_largest_remainder_from_counts(counts: Mapping[Any, int], target: int, *, salt: str) -> dict[Any, int]:
    return largest_remainder_quotas(counts, target, namespace=salt)


def add_hash_column(df: pd.DataFrame, column: str, prefix: str, fields: Sequence[str]) -> pd.DataFrame:
    out = df.copy()
    out[column] = [stable_u64_hash(prefix, *row) for row in out.loc[:, list(fields)].itertuples(index=False, name=None)]
    return out


def add_stable_hash_column(df: pd.DataFrame, column: str, salt: str, cols: Sequence[str]) -> pd.DataFrame:
    out = df.copy()
    out[column] = [stable_hash_hex(salt, tuple(row)) for row in out.loc[:, list(cols)].itertuples(index=False, name=None)]
    return out


def summarize_counts_by(df: pd.DataFrame, column: str) -> dict[str, int]:
    if column not in df.columns:
        return {}
    return value_count_dict(df[column])


def numeric_summary(values: Any, *, quantiles: Sequence[float] = (0, 0.25, 0.5, 0.75, 1.0)) -> dict[str, Any]:
    arr = pd.Series(values).dropna().astype(float)
    arr = arr[arr.map(math.isfinite)]
    if arr.empty:
        return {"count": 0, "min": None, "max": None, "mean": None, "std": None, "quantiles": {}}
    qs = arr.quantile(list(quantiles))
    return {
        "count": int(arr.size), "min": float(arr.min()), "max": float(arr.max()),
        "mean": float(arr.mean()), "std": None if arr.size < 2 else float(arr.std()),
        "quantiles": {str(float(k)): float(v) for k, v in qs.items()},
    }


def value_count_dict(series: pd.Series, *, max_items: int = 1000) -> dict[str, int]:
    vc = series.astype(str).value_counts(dropna=False).sort_index()
    if len(vc) > max_items:
        vc = vc.iloc[:max_items]
    return {str(k): int(v) for k, v in vc.items()}
