"""Disk cache for per-file LLM insights (lint always re-run)."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path

from configs.settings import Settings
from llm.rag_generate import StructuredCodeInsight

logger = logging.getLogger(__name__)

# Raise this when prompts or parsing change, so answers from older code are not reused.
_CACHE_VERSION = "2"
_SAFE_FP = re.compile(r"[^a-zA-Z0-9_.-]+")


def _safe_repo_fp(repo_fp: str) -> str:
    s = _SAFE_FP.sub("_", repo_fp)[:180]
    return s or "unknown"


def insight_cache_key(
    rel: str,
    full_text: str,
    retrieval_sig: str,
    settings: Settings,
) -> str:
    h = hashlib.sha256()
    for part in (
        _CACHE_VERSION,
        rel,
        full_text,
        retrieval_sig,
        settings.generator_model or "",
        (settings.generator_revision or "").strip(),
        settings.embedding_model,
        (settings.embedding_revision or "").strip(),
        str(settings.retrieval_top_k),
        str(settings.max_new_tokens),
        str(settings.generation_max_input_tokens),
    ):
        h.update(part.encode("utf-8", errors="replace"))
        h.update(b"\0")
    return h.hexdigest()[:48]


def insight_cache_path(settings: Settings, repo_fp: str, key: str) -> Path:
    return settings.cache_dir / "analyze_insight" / _safe_repo_fp(repo_fp) / f"{key}.json"


def try_load_insight(path: Path) -> StructuredCodeInsight | None:
    if not path.is_file():
        return None
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return StructuredCodeInsight(
            summary=str(d.get("summary", "")),
            docstring=str(d.get("docstring", "")),
            issues=str(d.get("issues", "")),
            cited_chunk_ids=[str(x) for x in d.get("cited_chunk_ids", [])],
        )
    except (json.JSONDecodeError, OSError, TypeError, KeyError) as e:
        logger.debug("insight_cache_miss %s: %s", path, e)
        return None


def save_insight(path: Path, ins: StructuredCodeInsight) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": ins.summary,
        "docstring": ins.docstring,
        "issues": ins.issues,
        "cited_chunk_ids": ins.cited_chunk_ids,
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
