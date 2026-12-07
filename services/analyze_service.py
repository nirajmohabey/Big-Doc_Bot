"""Stateless analyze orchestration (no FAISS in process memory beyond call scope)."""

from __future__ import annotations

import json
import logging
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from configs.settings import Settings, get_settings
from core.timing import StageTimers
from infrastructure.faiss_loader import load_persisted_faiss_store
from infrastructure.model_resources import get_embedder, get_generator
from ingestion.language import language_for_path, refine_language
from ingestion.models import CodeChunk, IngestionResult
from ingestion.scanner import cleanup_temp_ingest, ingest_github_url, ingest_local_path
from llm.rag_generate import (
    StructuredCodeInsight,
    generate_structured_insight,
    generate_structured_insight_batch,
)
from llm.static_analysis import run_linter
from retrieval.evidence import retrieval_evidence
from retrieval.service import (
    build_context_from_hits,
    build_or_load_store,
    chunk_ids_from_hits,
    retrieve_for_queries_batch,
    retrieve_for_query,
    retrieval_signature,
)
from services.analyze_cache import (
    insight_cache_key,
    insight_cache_path,
    save_insight,
    try_load_insight,
)

logger = logging.getLogger(__name__)


def _chunks_by_file(chunks: list[CodeChunk]) -> dict[str, list[CodeChunk]]:
    m: dict[str, list[CodeChunk]] = defaultdict(list)
    for c in chunks:
        m[c.relpath].append(c)
    for k in m:
        m[k].sort(key=lambda x: x.start_line)
    return dict(m)


def _file_text_from_root(root: Path, relpath: str, file_chunks: list[CodeChunk]) -> str:
    p = root / relpath
    if p.is_file():
        try:
            return p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            pass
    return "\n\n".join(c.content for c in file_chunks)


def _pool_workers(configured: int, n_tasks: int, cap: int = 32) -> int:
    if n_tasks <= 1:
        return 1
    if configured <= 0:
        w = min(8, (os.cpu_count() or 4), n_tasks, cap)
    else:
        w = min(configured, n_tasks, cap)
    return max(1, w)


def execute_analyze(
    *,
    kind: str,
    path: str | None,
    url: str | None,
    branch: str | None,
    max_files: int | None,
    artifact_dir: Path | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """
    Run full pipeline. Writes under artifact_dir if set (job), else settings.outputs_dir.
    Does not register global FAISS — index is only on disk keyed by repo_fingerprint.
    """
    settings = settings or get_settings()
    timers = StageTimers()
    tmp_ingest: IngestionResult | None = None
    out_base = artifact_dir if artifact_dir is not None else settings.outputs_dir
    out_base.mkdir(parents=True, exist_ok=True)

    timers.start("ingestion_ms")
    if kind == "local":
        if not path:
            raise ValueError("local source requires path")
        ingestion = ingest_local_path(path, branch=branch, settings=settings)
    elif kind == "github":
        if not url:
            raise ValueError("github source requires url")
        ingestion = ingest_github_url(url, branch=branch, settings=settings)
        tmp_ingest = ingestion
    else:
        raise ValueError(f"unknown source kind {kind}")
    timers.stop("ingestion_ms")

    try:
        if not ingestion.chunks:
            raise ValueError(
                "No ingestible files found (check extensions and that the repository is not empty)"
            )

        t_pipeline0 = time.perf_counter()
        t_index0 = time.perf_counter()
        embedder = get_embedder()
        store, _, index_timings = build_or_load_store(ingestion, settings)
        timers.add_ms("index_wall_ms", (time.perf_counter() - t_index0) * 1000.0)
        for k, v in index_timings.items():
            timers.add_ms(k, v)

        by_file = _chunks_by_file(ingestion.chunks)
        keys = sorted(by_file.keys())
        if max_files is not None:
            keys = keys[: max_files]

        timers.start("prep_ms")

        def prep_one(rel: str) -> tuple[str, str, str, str, set[str] | None]:
            fchunks = by_file[rel]
            text = _file_text_from_root(ingestion.root, rel, fchunks)
            ext_lang = language_for_path(rel)
            lang = refine_language(text, ext_lang)
            query = f"File {rel} purpose and behavior:\n{text[:1200]}"
            exclude: set[str] | None = {rel} if len(keys) > 1 else None
            target = text[:8000] if len(text) > 8000 else text
            return rel, query, lang, target, exclude

        pw = _pool_workers(settings.analyze_prep_workers, len(keys))
        if pw <= 1 or len(keys) <= 1:
            prep = [prep_one(rel) for rel in keys]
        else:
            with ThreadPoolExecutor(max_workers=pw) as pool:
                prep = list(pool.map(prep_one, keys))

        queries = [p[1] for p in prep]
        file_meta = [(p[0], p[2]) for p in prep]
        targets = [p[3] for p in prep]
        exclude_list = [p[4] for p in prep]
        timers.stop("prep_ms")

        timers.start("retrieve_ms")
        hits_per_file = retrieve_for_queries_batch(
            store,
            queries,
            embedder,
            top_k=settings.retrieval_top_k,
            exclude_relpaths_per_query=exclude_list,
        )
        timers.stop("retrieve_ms")

        gen = get_generator()
        n_files = len(keys)
        insights: list[StructuredCodeInsight | None] = [None] * n_files
        cache_paths: dict[int, Path] = {}

        timers.start("cache_lookup_ms")
        if settings.analyze_insight_cache and gen is not None:
            for i, rel in enumerate(keys):
                full_text = _file_text_from_root(ingestion.root, rel, by_file[rel])
                hits = hits_per_file[i]
                sig = retrieval_signature(hits)
                ck = insight_cache_key(rel, full_text, sig, settings)
                cp = insight_cache_path(settings, ingestion.repo_fingerprint, ck)
                hit = try_load_insight(cp)
                if hit is not None:
                    insights[i] = hit
                else:
                    cache_paths[i] = cp
        timers.stop("cache_lookup_ms")

        gen_indices = [i for i in range(n_files) if insights[i] is None]

        timers.start("context_build_ms")

        def build_ctx_target_allowed(
            item: tuple[int, list[tuple[CodeChunk, float]], str],
        ) -> tuple[int, str, str, set[str]]:
            idx, hits, target = item
            ctx = build_context_from_hits(hits, max_chars=6000)
            return idx, ctx, target, chunk_ids_from_hits(hits)

        ctx_items = [(i, hits_per_file[i], targets[i]) for i in gen_indices]
        cw = _pool_workers(settings.context_build_workers, len(ctx_items))
        if cw <= 1 or len(ctx_items) <= 1:
            built = [build_ctx_target_allowed(x) for x in ctx_items]
        else:
            with ThreadPoolExecutor(max_workers=cw) as pool:
                built = list(pool.map(build_ctx_target_allowed, ctx_items))
        triples = [(ctx, tgt, allowed) for _idx, ctx, tgt, allowed in sorted(built, key=lambda x: x[0])]
        timers.stop("context_build_ms")

        timers.start("generate_ms")
        if gen is not None and triples:
            fresh_insights = generate_structured_insight_batch(gen, triples)
            for j, i in enumerate(sorted(gen_indices)):
                insights[i] = fresh_insights[j]
                if settings.analyze_insight_cache and i in cache_paths:
                    try:
                        save_insight(cache_paths[i], fresh_insights[j])
                    except OSError as e:
                        logger.warning("insight_cache_write_failed %s: %s", cache_paths[i], e)
        elif gen is None:
            for i in gen_indices:
                insights[i] = StructuredCodeInsight(
                    summary="(generator unavailable)",
                    docstring="",
                    issues="",
                    cited_chunk_ids=[],
                )
        timers.stop("generate_ms")

        rows: list[tuple[str, str, StructuredCodeInsight, list[tuple[CodeChunk, float]], str]] = []
        for i, rel in enumerate(keys):
            lang = file_meta[i][1]
            ins = insights[i]
            assert ins is not None
            hits = hits_per_file[i]
            full_text = _file_text_from_root(ingestion.root, rel, by_file[rel])
            rows.append((rel, lang, ins, hits, full_text))

        timers.start("lint_ms")
        lint_by_rel: dict[str, dict[str, Any]] = {}
        max_w = max(1, settings.max_analyze_workers)
        with ThreadPoolExecutor(max_workers=max_w) as pool:
            fut_to_rel = {
                pool.submit(
                    run_linter,
                    full_text,
                    lang,
                    settings.pylint_timeout_sec,
                ): rel
                for rel, lang, _ins, _hits, full_text in rows
            }
            for fut in as_completed(fut_to_rel):
                rel = fut_to_rel[fut]
                try:
                    lint_by_rel[rel] = fut.result()
                except Exception as e:
                    lint_by_rel[rel] = {
                        "tool": "error",
                        "num_issues": 1,
                        "raw_output": str(e),
                    }
        timers.stop("lint_ms")

        summaries: list[dict[str, Any]] = []
        issues: list[dict[str, Any]] = []
        for rel, lang, ins, hits, _ft in rows:
            ev = retrieval_evidence(hits)
            lint = lint_by_rel[rel]
            summaries.append(
                {
                    "path": rel,
                    "language": lang,
                    "summary": ins.summary,
                    "docstring": ins.docstring,
                    "model_findings": ins.issues,
                    "cited_chunk_ids": ins.cited_chunk_ids,
                    "retrieval": ev,
                }
            )
            issues.append(
                {
                    "path": rel,
                    "language": lang,
                    "static_analysis": {
                        "tool": lint["tool"],
                        "num_issues": lint["num_issues"],
                        "raw_output": lint["raw_output"],
                    },
                    "model_findings": ins.issues,
                    "cited_chunk_ids": ins.cited_chunk_ids,
                    "retrieval": ev,
                }
            )

        gen_path = (settings.generator_model or "").strip() or None
        generated_at = datetime.now(timezone.utc).isoformat()
        perf = timers.to_dict()
        gen_ms = float(perf.get("generate_ms", 0.0) or 0.0)
        approx_in_tok = sum(len(targets[i]) // 4 for i in gen_indices)
        throughput: dict[str, Any] = {}
        if gen_ms > 0 and gen_indices:
            throughput["approx_llm_target_chars_per_sec"] = round(
                sum(len(targets[i]) for i in gen_indices) / (gen_ms / 1000.0),
                2,
            )
            throughput["approx_llm_input_tokens_per_sec"] = round(
                approx_in_tok / (gen_ms / 1000.0),
                2,
            )
        pipeline_wall_ms = (time.perf_counter() - t_pipeline0) * 1000.0
        throughput["pipeline_wall_ms"] = round(pipeline_wall_ms, 2)
        if pipeline_wall_ms > 0 and n_files > 0:
            throughput["files_per_sec_pipeline_wall"] = round(
                n_files / (pipeline_wall_ms / 1000.0),
                4,
            )

        run_metadata: dict[str, Any] = {
            "schema_version": "3.1",
            "generated_at": generated_at,
            "embedding_model": settings.embedding_model,
            "embedding_revision": (settings.embedding_revision or "").strip() or None,
            "generator_model": gen_path,
            "generator_revision": (settings.generator_revision or "").strip() or None,
            "generator_arch": settings.generator_arch,
            "repo_fingerprint": ingestion.repo_fingerprint,
            "branch": ingestion.branch,
            "source": ingestion.source,
            "commit_sha": ingestion.commit_sha,
            "files_analyzed": len(keys),
            "files_llm_cached": n_files - len(gen_indices),
            "files_llm_generated": len(gen_indices),
            "performance_ms": perf,
            "throughput": throughput,
        }

        summaries_path = out_base / "summaries.json"
        issues_path = out_base / "issues.json"
        summaries_path.write_text(
            json.dumps({"metadata": run_metadata, "files": summaries}, indent=2),
            encoding="utf-8",
        )
        issues_path.write_text(
            json.dumps({"metadata": run_metadata, "files": issues}, indent=2),
            encoding="utf-8",
        )

        if artifact_dir is not None and artifact_dir.parent == settings.outputs_dir / "jobs":
            from dataclasses import replace

            from services.conversation_sources import save_analysis_snapshot

            try:
                # Include the actual analyzed files and their retrieved context when max_files is set.
                analyzed_paths = set(keys)
                evidence_ids = {chunk.chunk_id for hits in hits_per_file for chunk, _ in hits}
                selected = [c for c in ingestion.chunks if c.relpath in analyzed_paths or c.chunk_id in evidence_ids]
                save_analysis_snapshot(replace(ingestion, chunks=selected), url=url, artifact_dir=artifact_dir)
            except (ValueError, OSError) as exc:
                # Large repositories still receive their ordinary full analysis.
                logger.info("conversation_snapshot_skipped: %s", exc)

        payload = {
            "repo_fingerprint": ingestion.repo_fingerprint,
            "branch": ingestion.branch,
            "source": ingestion.source,
            "files_analyzed": len(keys),
            "outputs": {
                "summaries": str(summaries_path.resolve()),
                "issues": str(issues_path.resolve()),
            },
            "summaries": summaries,
            "issues": issues,
            "metadata": run_metadata,
        }
        logger.info(
            "analyze_complete fingerprint=%s files=%s perf=%s",
            ingestion.repo_fingerprint,
            len(keys),
            run_metadata["performance_ms"],
        )
        return payload
    finally:
        if tmp_ingest is not None:
            cleanup_temp_ingest(tmp_ingest)


def summarize_with_optional_rag(
    *,
    content: str,
    language: str | None,
    virtual_path: str | None,
    use_repository_index: bool,
    repo_fingerprint: str | None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Load FAISS from disk by fingerprint when RAG is requested — multi-worker safe."""
    settings = settings or get_settings()

    ext_lang = language or "unknown"
    if ext_lang == "unknown":
        ext_lang = refine_language(content, "python")
    lang = refine_language(content, ext_lang)

    ctx = ""
    retrieved_paths: list[str] = []
    hits: list[tuple[CodeChunk, float]] = []
    retrieval_used = False

    if use_repository_index:
        if not repo_fingerprint or not repo_fingerprint.strip():
            raise ValueError("repo_fingerprint is required when use_repository_index is true")
        embedder = get_embedder()
        store, _man = load_persisted_faiss_store(repo_fingerprint.strip(), settings)
        retrieval_used = True
        q = (virtual_path or "snippet") + "\n" + content[:1200]
        hits = retrieve_for_query(store, q, embedder, top_k=settings.retrieval_top_k)
        ctx = build_context_from_hits(hits, max_chars=6000)
        retrieved_paths = list(dict.fromkeys(h.relpath for h, _ in hits))

    gen = get_generator()
    allowed = chunk_ids_from_hits(hits) if retrieval_used else set()

    if gen is None:
        return {
            "path": virtual_path,
            "language": lang,
            "summary": "",
            "docstring": "",
            "model_findings": "generator not loaded",
            "cited_chunk_ids": [],
            "retrieved_paths": retrieved_paths,
            "retrieval_hits": retrieval_evidence(hits),
            "retrieval_used": retrieval_used,
        }

    ins = generate_structured_insight(gen, ctx, content[:8000], allowed_chunk_ids=allowed)
    return {
        "path": virtual_path,
        "language": lang,
        "summary": ins.summary,
        "docstring": ins.docstring,
        "model_findings": ins.issues,
        "cited_chunk_ids": ins.cited_chunk_ids,
        "retrieved_paths": retrieved_paths,
        "retrieval_hits": retrieval_evidence(hits),
        "retrieval_used": retrieval_used,
    }
