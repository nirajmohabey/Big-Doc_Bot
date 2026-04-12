"""Background analyze jobs (thread pool — no Redis required)."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from configs.settings import get_settings

logger = logging.getLogger(__name__)

_executor: ThreadPoolExecutor | None = None


def get_job_executor() -> ThreadPoolExecutor:
    global _executor
    if _executor is None:
        n = get_settings().job_executor_workers
        _executor = ThreadPoolExecutor(max_workers=max(1, n), thread_name_prefix="analyze_job")
    return _executor


def submit_job(fn, *args, **kwargs) -> None:
    ex = get_job_executor()
    fut = ex.submit(fn, *args, **kwargs)

    def _log_err(f) -> None:
        try:
            f.result()
        except Exception:
            logger.exception("background job failed")

    fut.add_done_callback(_log_err)
