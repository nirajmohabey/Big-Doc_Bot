"""Versioned HTTP API (stateless, multi-worker safe)."""

import json
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request

from api.operators import Operator, operator, operator_settings
from api.rate_limit import get_limiter
from api.v1.schemas import JobAnalyzeRequest, JobCreatedResponse, SummarizeV1Request
from configs.settings import get_settings
from infrastructure.jobs.concurrency import get_analyze_semaphore
from infrastructure.metrics import incr, record_error, snapshot
from evaluation.full_pipeline import run_full_pipeline_evaluation
from evaluation.runner import run_evaluation as run_fixture_eval
from infrastructure.model_resources import get_embedder, get_generator
from utils.tooling import tools_on_path
from services.analyze_service import summarize_with_optional_rag
from services.jobs import QueueFull, read_job_record, submit_analyze_job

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


def model_slot(_owner: Operator):
    semaphore = get_analyze_semaphore(get_settings())
    if not semaphore.acquire(blocking=False):
        raise HTTPException(429, "Analysis workers are busy. Retry later.")
    try:
        yield
    finally:
        semaphore.release()


@router.get("/ready", dependencies=[Depends(model_slot)])
@_lim.limit(_rl_analyze)
def ready_v1(request: Request) -> dict[str, Any]:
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
def create_analyze_job(request: Request, body: JobAnalyzeRequest, owner: Operator) -> JobCreatedResponse:
    src = body.source
    path = get_settings().local_repositories.get(src.repository) if src.repository else None
    try:
        job_id = submit_analyze_job(
            kind=src.kind, path=str(path.resolve(strict=True)) if path else None,
            url=src.url, branch=src.branch, max_files=body.max_files, owner=owner,
        )
    except QueueFull as exc:
        raise HTTPException(429, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(503, "Analysis storage unavailable") from exc
    return JobCreatedResponse(job_id=job_id, poll_url=f"/v1/jobs/{job_id}")


@router.get("/jobs/{job_id}")
def get_job(job_id: UUID, owner: Operator) -> dict[str, Any]:
    try:
        return read_job_record(str(job_id), operator_settings(owner))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@router.post("/summarize", dependencies=[Depends(model_slot)])
@_lim.limit(_rl_summarize)
def summarize_v1(request: Request, body: SummarizeV1Request, owner: Operator) -> dict[str, Any]:
    try:
        incr("summarize_requests")
        return summarize_with_optional_rag(
            content=body.content,
            language=body.language,
            virtual_path=body.path,
            use_repository_index=body.use_repository_index,
            repo_fingerprint=body.repo_fingerprint,
            settings=operator_settings(owner),
        )
    except (ValueError, FileNotFoundError) as e:
        record_error("summarize_client_error")
        raise HTTPException(status_code=400, detail=str(e)) from e
    except Exception as e:
        record_error("summarize_server_error")
        raise HTTPException(status_code=503, detail="Summarization unavailable") from e


@router.post("/evaluation/fixtures", dependencies=[Depends(model_slot)])
@_lim.limit(_rl_analyze)
def evaluation_fixtures(request: Request) -> dict[str, Any]:
    out = run_fixture_eval()
    if out.get("error"):
        raise HTTPException(status_code=503, detail=out["error"])
    return out


@router.post("/evaluation/pipeline", dependencies=[Depends(model_slot)])
@_lim.limit(_rl_analyze)
def evaluation_pipeline(request: Request) -> dict[str, Any]:
    """Full ingestion → FAISS → retrieval → generation on bundled golden repo."""
    return run_full_pipeline_evaluation()


@router.get("/evaluation/report", dependencies=[Depends(operator)])
def evaluation_report_file() -> Any:
    path = get_settings().outputs_dir / "evaluation" / "report.json"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Run POST /v1/evaluation/pipeline first")
    return json.loads(path.read_text(encoding="utf-8"))
