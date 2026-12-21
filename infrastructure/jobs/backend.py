"""Pluggable job dispatch: local thread pool or Celery."""

from __future__ import annotations

import logging
from typing import Protocol

from configs.settings import Settings, get_settings

logger = logging.getLogger(__name__)


class AnalyzeJobBackend(Protocol):
    def submit_analyze(
        self,
        job_id: str,
        kind: str,
        path: str | None,
        url: str | None,
        branch: str | None,
        max_files: int | None,
        owner: str,
    ) -> None:
        ...


class LocalThreadBackend:
    def submit_analyze(
        self,
        job_id: str,
        kind: str,
        path: str | None,
        url: str | None,
        branch: str | None,
        max_files: int | None,
        owner: str,
    ) -> None:
        from infrastructure.job_executor import submit_job
        from services.jobs import run_analyze_job_body

        submit_job(run_analyze_job_body, job_id, kind, path, url, branch, max_files, owner)


class CeleryBackend:
    def submit_analyze(
        self,
        job_id: str,
        kind: str,
        path: str | None,
        url: str | None,
        branch: str | None,
        max_files: int | None,
        owner: str,
    ) -> None:
        from infrastructure.jobs.celery_app import dispatch_celery_analyze

        dispatch_celery_analyze(job_id, kind, path, url, branch, max_files, owner)


def get_analyze_job_backend(settings: Settings | None = None) -> AnalyzeJobBackend:
    settings = settings or get_settings()
    if settings.job_backend != "celery":
        return LocalThreadBackend()
    try:
        import celery  # noqa: F401

        return CeleryBackend()
    except ImportError:
        logger.warning("job_backend=celery but celery is not installed; using local threads")
        return LocalThreadBackend()
