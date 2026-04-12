"""Strict validation for model JSON outputs."""

from __future__ import annotations

import json
import re
import time
from typing import Any


def safe_json_extract_object(text: str) -> dict[str, Any]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        raise ValueError("no json object in model output")
    return json.loads(m.group())


def validate_insight_payload(d: dict[str, Any]) -> None:
    for key in ("summary", "docstring", "issues"):
        if key not in d:
            raise ValueError(f"missing required key {key!r}")
        if not isinstance(d[key], str):
            raise ValueError(f"key {key!r} must be a string")
    if "cited_chunk_ids" not in d:
        raise ValueError("missing required key 'cited_chunk_ids'")
    cc = d["cited_chunk_ids"]
    if not isinstance(cc, list):
        raise ValueError("cited_chunk_ids must be a list")
    for i, x in enumerate(cc):
        if not isinstance(x, str):
            raise ValueError(f"cited_chunk_ids[{i}] must be a string")


def validate_citations(cited_chunk_ids: list[str], allowed_ids: set[str]) -> None:
    """Every citation must name a chunk_id present in retrieved context (allowed_ids)."""
    for cid in cited_chunk_ids:
        if cid not in allowed_ids:
            sample = sorted(allowed_ids)[:12]
            raise ValueError(f"invalid citation chunk_id={cid!r}; allowed sample={sample!r}")


def retry_with_backoff(fn, max_attempts: int = 3, base_delay_sec: float = 0.05) -> Any:
    last: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as e:
            last = e
            time.sleep(base_delay_sec * (2**attempt))
    assert last is not None
    raise last
