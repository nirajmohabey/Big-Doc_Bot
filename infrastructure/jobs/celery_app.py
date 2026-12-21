"""Celery application and analyze task (use when job_backend=celery)."""

from __future__ import annotations

from celery import Celery

from configs.settings import get_settings


def _broker_url() -> str:
    s = get_settings()
    u = (s.celery_broker_url or "").strip()
    return u or "redis://localhost:6379/0"


celery_app = Celery(
    "code_intel",
    broker=_broker_url(),
    backend=_broker_url(),
)
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    task_track_started=True,
)


@celery_app.task(name="code_intel.run_analyze_job", bind=False)
def run_analyze_job_task(
    job_id: str,
    kind: str,
    path: str | None,
    url: str | None,
    branch: str | None,
    max_files_marker: int,
    owner: str,
) -> None:
    """max_files_marker is -1 when max_files is None."""
    from services.jobs import run_analyze_job_body

    mf = None if max_files_marker < 0 else max_files_marker
    run_analyze_job_body(job_id, kind, path, url, branch, mf, owner)


def dispatch_celery_analyze(
    job_id: str,
    kind: str,
    path: str | None,
    url: str | None,
    branch: str | None,
    max_files: int | None,
    owner: str,
) -> None:
    marker = -1 if max_files is None else max_files
    run_analyze_job_task.delay(job_id, kind, path, url, branch, marker, owner)
