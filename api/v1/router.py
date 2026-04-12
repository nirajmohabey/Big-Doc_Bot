"""Versioned HTTP API (stateless, multi-worker safe)."""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException, Request

from api.rate_limit import get_limiter
from api.v1.schemas import JobAnalyzeRequest, JobCreatedResponse, SummarizeV1Request
from configs.settings import get_settings
from infrastructure.metrics import incr, record_error, snapshot
from evaluation.full_pipeline import run_full_pipeline_evaluation
from evaluation.runner import run_evaluation as run_fixture_eval
from infrastructure.model_resources import get_embedder, get_generator
from utils.tooling import tools_on_path
from services.analyze_service import summarize_with_optional_rag
from services.jobs import read_job_record, submit_analyze_job

router = APIRouter(tags=["v1"])
_lim = get_limiter()
_rl_analyze = get_settings().rate_limit_analyze
_rl_summarize = get_settings().rate_limit_summarize


@router.get("/health")
def health_v1() -> dict[str, Any]:
    """
    Liveness: no model weights loaded (safe for probes and multi-worker scale-out).
    """
    import torch

    try:
        import faiss  # noqa: F401

        faiss_ok = True
    except ImportError:
        faiss_ok = False

    s = get_settings()
    return {
        "status": "ok",
        "api_version": "v1",
        "embedding_model": s.embedding_model,
        "embedding_revision": (s.embedding_revision or "").strip() or None,
        "generator_model": (s.generator_model or "").strip() or None,
        "generator_revision": (s.generator_revision or "").strip() or None,
        "generator_arch": s.generator_arch,
        "generator_configured": bool((s.generator_model or "").strip()),
        "cuda_available": torch.cuda.is_available(),
        "faiss_available": faiss_ok,
        "tools_on_path": tools_on_path(),
        "job_backend": s.job_backend,
        "max_concurrent_analyze_jobs": s.max_concurrent_analyze_jobs,
    }


@router.get("/ready")
def ready_v1() -> dict[str, Any]:
    """
    Readiness: initializes embedder (and generator if configured). Heavy — use after deploy.
    """
    emb = get_embedder()
    gen = get_generator()
    return {
        "ready": True,
        "embedding_model": emb.settings.embedding_model,
        "generator_loaded": gen is not None,
    }


@router.get("/metrics")
def metrics_v1() -> dict[str, Any]:
    """In-process counters and recent job duration stats (per API worker)."""
    incr("metrics_requests")
    return snapshot()


@router.post("/jobs/analyze", response_model=JobCreatedResponse)
@_lim.limit(_rl_analyze)
def create_analyze_job(request: Request, body: JobAnalyzeRequest) -> JobCreatedResponse:
    src = body.source
    job_id = submit_analyze_job(
        kind=src.kind,
        path=src.path,
        url=src.url,
        branch=src.branch,
        max_files=body.max_files,
    )
    return JobCreatedResponse(job_id=job_id, poll_url=f"/v1/jobs/{job_id}")


@router.get("/jobs/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    try:
        return read_job_record(job_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@router.post("/summarize")
@_lim.limit(_rl_summarize)
def summarize_v1(request: Request, body: SummarizeV1Request) -> dict[str, Any]:
    try:
        incr("summarize_requests")
        return summarize_with_optional_rag(
            content=body.content,
            language=body.language,
            virtual_path=body.path,
            use_repository_index=body.use_repository_index,
            repo_fingerprint=body.repo_fingerprint,
        )
    except (ValueError, FileNotFoundError) as e:
        record_error("summarize_client_error")
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        record_error("summarize_server_error")
        raise HTTPException(status_code=503, detail=str(e)) from e


@router.post("/evaluation/fixtures")
def evaluation_fixtures() -> dict[str, Any]:
    out = run_fixture_eval()
    if out.get("error"):
        raise HTTPException(status_code=503, detail=out["error"])
    return out


@router.post("/evaluation/pipeline")
def evaluation_pipeline() -> dict[str, Any]:
    """Full ingestion → FAISS → retrieval → generation on bundled golden repo."""
    return run_full_pipeline_evaluation()


@router.get("/evaluation/report")
def evaluation_report_file() -> Any:
    path = get_settings().outputs_dir / "evaluation" / "report.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Run POST /v1/evaluation/pipeline first")
    return json.loads(path.read_text(encoding="utf-8"))
