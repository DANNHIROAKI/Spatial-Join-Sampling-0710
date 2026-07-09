from __future__ import annotations

import hashlib
import json
from typing import Any


def _payload(part: Any) -> bytes:
    return json.dumps(part, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":")).encode("utf-8")


def stable_u64(*parts: object) -> int:
    """Deterministic BLAKE2b-64 over length-prefixed canonical JSON parts.

    This is used for sampling seeds and run_group_id derivation.  It avoids
    Python's salted hash(), locale-dependent stringification of containers, and
    ambiguous concatenation of variable-length fields.
    """
    h = hashlib.blake2b(digest_size=8)
    for p in parts:
        payload = _payload(p)
        h.update(len(payload).to_bytes(8, "little"))
        h.update(payload)
    return int.from_bytes(h.digest(), "little", signed=False)
