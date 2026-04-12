"""Serialize retrieval hits for API and JSON outputs."""

from __future__ import annotations

from typing import Any

from ingestion.models import CodeChunk


def retrieval_evidence(hits: list[tuple[CodeChunk, float]]) -> list[dict[str, Any]]:
    return [
        {
            "chunk_id": ch.chunk_id,
            "relpath": ch.relpath,
            "score": round(score, 6),
            "start_line": ch.start_line,
            "end_line": ch.end_line,
        }
        for ch, score in hits
    ]
