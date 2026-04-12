"""Shared SlowAPI limiter (in-memory per process)."""

from __future__ import annotations

from slowapi import Limiter
from slowapi.util import get_remote_address

from configs.settings import get_settings

_limiter: Limiter | None = None


def get_limiter() -> Limiter:
    global _limiter
    if _limiter is None:
        s = get_settings()
        _limiter = Limiter(key_func=get_remote_address, default_limits=[s.rate_limit_default])
    return _limiter
