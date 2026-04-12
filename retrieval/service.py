"""Build or load vector index + run retrieval for a repository fingerprint."""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np

from configs.settings import Settings, get_settings
from infrastructure.faiss_loader import manifest_matches_settings
from ingestion.models import CodeChunk, IngestionResult
from retrieval.embedder import EmbedderCache, encode_queries
from retrieval.vector_store import FaissCodeStore

logger = logging.getLogger(__name__)


def _index_dir(settings: Settings, repo_fp: str) -> Path:
    return settings.cache_dir / "faiss" / repo_fp


def build_or_load_store(
    ingestion: IngestionResult,
    settings: Settings | None = None,
) -> tuple[FaissCodeStore, np.ndarray | None, dict[str, float]]:
    settings = settings or get_settings()
    timings: dict[str, float] = {}
    out_dir = _index_dir(settings, ingestion.repo_fingerprint)
    embedder = EmbedderCache(settings)

    manifest_path = out_dir / "manifest.json"
    index_ok = (out_dir / "index.faiss").is_file() and (out_dir / "chunks.json").is_file()
    if index_ok:
        stale = False
        if manifest_path.is_file():
            try:
                man = json.loads(manifest_path.read_text(encoding="utf-8"))
                if not manifest_matches_settings(man, settings):
                    stale = True
            except (json.JSONDecodeError, OSError):
                stale = True
        else:
            stale = True
        if stale:
            logger.warning(
                "invalidating FAISS cache at %s (missing or mismatched embedding_model)",
                out_dir,
            )
            shutil.rmtree(out_dir, ignore_errors=True)
            out_dir.mkdir(parents=True, exist_ok=True)
        else:
            t0 = time.perf_counter()
            store = FaissCodeStore.load(out_dir)
            timings["faiss_load_ms"] = (time.perf_counter() - t0) * 1000.0
            return store, None, timings

    if not ingestion.chunks:
        raise ValueError("No chunks ingested")

    t_emb = time.perf_counter()
    emb, chs = embedder.encode_chunks(ingestion.chunks, use_cache=True)
    timings["embedding_encode_ms"] = (time.perf_counter() - t_emb) * 1000.0

    t_idx = time.perf_counter()
    dim = emb.shape[1]
    store = FaissCodeStore(dim)
    store.add(emb, chs)
    timings["faiss_index_add_ms"] = (time.perf_counter() - t_idx) * 1000.0

    t_save = time.perf_counter()
    store.save(out_dir)
    timings["faiss_save_ms"] = (time.perf_counter() - t_save) * 1000.0
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "branch": ingestion.branch,
                "source": ingestion.source,
                "n_chunks": len(chs),
                "embedding_model": settings.embedding_model,
                "embedding_revision": (settings.embedding_revision or "").strip() or None,
            }
        ),
        encoding="utf-8",
    )
    return store, emb, timings


def retrieve_for_query(
    store: FaissCodeStore,
    query: str,
    embedder: EmbedderCache,
    top_k: int | None = None,
    exclude_relpaths: set[str] | None = None,
) -> list[tuple[CodeChunk, float]]:
    settings = embedder.settings
    k = top_k or settings.retrieval_top_k
    qv = encode_queries(embedder, [query])
    hits = store.search(qv[0], k * 3)
    if exclude_relpaths:
        hits = [(c, s) for c, s in hits if c.relpath not in exclude_relpaths]
    return hits[:k]


def retrieve_for_queries_batch(
    store: FaissCodeStore,
    queries: list[str],
    embedder: EmbedderCache,
    top_k: int | None = None,
    exclude_relpaths_per_query: list[set[str] | None] | None = None,
) -> list[list[tuple[CodeChunk, float]]]:
    """
    Batch-encode all queries, then a single batched FAISS search (not N separate searches).
    """
    if not queries:
        return []
    settings = embedder.settings
    k = top_k or settings.retrieval_top_k
    oversample = max(1, settings.retrieval_faiss_oversample)
    n_chunks = len(store.chunks)
    fetch_k = min(max(k * oversample, k), n_chunks) if n_chunks else 0

    qv = encode_queries(embedder, queries)
    if fetch_k <= 0:
        return [[] for _ in queries]

    batch_hits = store.search_batch(qv, fetch_k)
    out: list[list[tuple[CodeChunk, float]]] = []
    for i, hits in enumerate(batch_hits):
        exclude = None
        if exclude_relpaths_per_query is not None and i < len(exclude_relpaths_per_query):
            exclude = exclude_relpaths_per_query[i]
        if exclude:
            hits = [(c, s) for c, s in hits if c.relpath not in exclude]
        out.append(hits[:k])
    return out


def retrieval_signature(hits: list[tuple[CodeChunk, float]]) -> str:
    """Stable string for cache keys (chunk ids + scores)."""
    return "|".join(f"{c.chunk_id}:{s:.6f}" for c, s in hits)


def chunk_ids_from_hits(hits: list[tuple[CodeChunk, float]]) -> set[str]:
    return {ch.chunk_id for ch, _ in hits}


def build_context_from_hits(hits: list[tuple[CodeChunk, float]], max_chars: int = 6000) -> str:
    parts: list[str] = []
    used = 0
    for ch, score in hits:
        block = (
            f"--- chunk_id={ch.chunk_id} | {ch.relpath} "
            f"(lines {ch.start_line}-{ch.end_line}, sim={score:.3f}) ---\n{ch.content}\n"
        )
        if used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block)
    return "\n".join(parts)
