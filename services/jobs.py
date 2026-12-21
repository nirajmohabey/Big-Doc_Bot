"""Filesystem-backed job records under outputs/jobs/{job_id}/."""

from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from filelock import FileLock, Timeout

from configs.settings import Settings, get_settings
from infrastructure.jobs.concurrency import get_analyze_semaphore
from infrastructure.metrics import incr, observe_job_duration_ms, record_error
from services.analyze_service import execute_analyze

logger = logging.getLogger(__name__)

JobState = Literal["pending", "running", "completed", "failed"]


class QueueFull(Exception):
    """No room for another pending, running or retained analysis."""


def _reserve(settings: Settings, job_id: str):
    jobs = settings.outputs_dir / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(jobs / ".admission.lock", timeout=2):
            records = list(jobs.glob("*/status.json"))
            if len(records) >= 64:
                raise QueueFull("Archive completed jobs before submitting more.")
            active = sum(json.loads(p.read_text(encoding="utf-8"))["status"] in ("pending", "running")
                         for p in records)
            if active >= 4:
                raise QueueFull("Four analyses are already queued or running. Retry later.")
            write_status(job_id, "pending", None, settings)
    except Timeout as exc:
        raise QueueFull("Job admission is busy. Retry later.") from exc


def new_job_id() -> str:
    return str(uuid.uuid4())


def job_root(settings: Settings, job_id: str) -> Path:
    return settings.outputs_dir / "jobs" / job_id


def write_status(job_id: str, status: JobState, error: str | None, settings: Settings | None = None) -> None:
    settings = settings or get_settings()
    root = job_root(settings, job_id)
    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "job_id": job_id,
        "status": status,
        "error": error,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    pending = root / f"{uuid.uuid4()}.tmp"
    pending.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    pending.replace(root / "status.json")


def read_job_record(job_id: str, settings: Settings | None = None) -> dict[str, Any]:
    settings = settings or get_settings()
    root = job_root(settings, job_id)
    status_path = root / "status.json"
    if not status_path.is_file():
        raise FileNotFoundError(f"unknown job_id {job_id!r}")
    st = json.loads(status_path.read_text(encoding="utf-8"))
    out: dict[str, Any] = dict(st)
    timing_path = root / "timing.json"
    if timing_path.is_file():
        out["timing"] = json.loads(timing_path.read_text(encoding="utf-8"))
    res_path = root / "result.json"
    if res_path.is_file():
        out["result"] = json.loads(res_path.read_text(encoding="utf-8"))
    return out


def run_analyze_job_body(
    job_id: str,
    kind: str,
    path: str | None,
    url: str | None,
    branch: str | None,
    max_files: int | None,
    owner: str | None = None,
) -> None:
    settings = get_settings().for_operator(owner) if owner is not None else get_settings()
    sem = get_analyze_semaphore(settings)
    t_queue0 = time.perf_counter()
    acquired = sem.acquire(timeout=7200.0)
    queue_wait_ms = (time.perf_counter() - t_queue0) * 1000.0
    if not acquired:
        logger.error("job %s could not acquire slot within timeout", job_id)
        write_status(job_id, "failed", "timeout waiting for concurrent analyze slot", settings)
        incr("jobs_failed")
        record_error("job_slot_timeout")
        return

    t_run0 = time.perf_counter()
    root = job_root(settings, job_id)
    try:
        write_status(job_id, "running", None, settings)
        result = execute_analyze(
            kind=kind,
            path=path,
            url=url,
            branch=branch,
            max_files=max_files,
            artifact_dir=root,
            settings=settings,
        )
        perf = (result.get("metadata") or {}).get("performance_ms", {})
        wall_ms = (time.perf_counter() - t_run0) * 1000.0
        timing_payload = {
            "queue_wait_ms": round(queue_wait_ms, 2),
            "execute_wall_ms": round(wall_ms, 2),
            "performance_ms": perf,
        }
        (root / "timing.json").write_text(json.dumps(timing_payload, indent=2), encoding="utf-8")
        (root / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        write_status(job_id, "completed", None, settings)
        incr("jobs_completed")
        observe_job_duration_ms(wall_ms)
        logger.info(
            "job_complete job_id=%s timing=%s",
            job_id,
            timing_payload,
        )
    except Exception as e:
        logger.exception("job %s failed", job_id)
        write_status(job_id, "failed", str(e), settings)
        err_file = root / "error.txt"
        err_file.write_text(str(e), encoding="utf-8")
        incr("jobs_failed")
        record_error("job_exception")
        try:
            (root / "timing.json").write_text(
                json.dumps(
                    {
                        "queue_wait_ms": round(queue_wait_ms, 2),
                        "execute_wall_ms": round((time.perf_counter() - t_run0) * 1000.0, 2),
                        "failed": True,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
        except OSError:
            pass
    finally:
        sem.release()


def submit_analyze_job(
    kind: str,
    path: str | None,
    url: str | None,
    branch: str | None,
    max_files: int | None,
    owner: str,
) -> str:
    settings = get_settings().for_operator(owner)
    job_id = new_job_id()
    _reserve(settings, job_id)
    from infrastructure.jobs.backend import get_analyze_job_backend

    try:
        backend = get_analyze_job_backend(settings)
        backend.submit_analyze(job_id, kind, path, url, branch, max_files, owner)
    except Exception:
        write_status(job_id, "failed", "Job dispatch failed", settings)
        raise
    incr("jobs_submitted")
    return job_id
