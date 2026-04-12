"""Per-process cap on concurrent analyze runs."""

from __future__ import annotations

import threading

from configs.settings import Settings

_sem: threading.Semaphore | None = None
_sem_value: int = -1
_lock = threading.Lock()


def get_analyze_semaphore(settings: Settings) -> threading.Semaphore:
    global _sem, _sem_value
    n = settings.max_concurrent_analyze_jobs
    with _lock:
        if _sem is None or _sem_value != n:
            _sem = threading.Semaphore(n)
            _sem_value = n
        return _sem
