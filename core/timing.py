"""Wall-clock stage timings for observability (milliseconds)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class StageTimers:
    """Collect named stage durations in milliseconds."""

    _starts: dict[str, float] = field(default_factory=dict, repr=False)
    ms: dict[str, float] = field(default_factory=dict)

    def start(self, name: str) -> None:
        self._starts[name] = time.perf_counter()

    def stop(self, name: str) -> float:
        t0 = self._starts.pop(name, None)
        if t0 is None:
            return 0.0
        elapsed = (time.perf_counter() - t0) * 1000.0
        self.ms[name] = self.ms.get(name, 0.0) + elapsed
        return elapsed

    def add_ms(self, name: str, milliseconds: float) -> None:
        """Merge externally measured stage time (e.g. from a callee)."""
        self.ms[name] = self.ms.get(name, 0.0) + float(milliseconds)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.ms)
