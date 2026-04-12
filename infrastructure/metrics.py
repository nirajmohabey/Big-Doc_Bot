"""In-process metrics (counters + bounded latency samples). Thread-safe."""

from __future__ import annotations

import threading
import time
from collections import defaultdict
from typing import Any

_lock = threading.Lock()
_counters: dict[str, int] = defaultdict(int)
_errors: dict[str, int] = defaultdict(int)
_job_durations_ms: list[float] = []
_MAX_SAMPLES = 500


def incr(counter: str, delta: int = 1) -> None:
    with _lock:
        _counters[counter] += delta


def record_error(category: str) -> None:
    with _lock:
        _errors[category] += 1


def observe_job_duration_ms(ms: float) -> None:
    with _lock:
        _job_durations_ms.append(ms)
        if len(_job_durations_ms) > _MAX_SAMPLES:
            del _job_durations_ms[: _MAX_SAMPLES // 2]


def _percentile(sorted_vals: list[float], p: float) -> float | None:
    if not sorted_vals:
        return None
    k = (len(sorted_vals) - 1) * p
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return round(sorted_vals[f], 2)
    return round(sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f), 2)


def snapshot() -> dict[str, Any]:
    with _lock:
        now = time.time()
        durs = sorted(_job_durations_ms)
        return {
            "ts": now,
            "counters": dict(_counters),
            "errors": dict(_errors),
            "job_duration_ms": {
                "n": len(durs),
                "mean": round(sum(durs) / len(durs), 2) if durs else None,
                "p50": _percentile(durs, 0.50),
                "p95": _percentile(durs, 0.95),
            },
        }


def reset_for_tests() -> None:
    with _lock:
        _counters.clear()
        _errors.clear()
        _job_durations_ms.clear()
