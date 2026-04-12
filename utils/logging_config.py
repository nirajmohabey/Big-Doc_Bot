"""Central logging setup for API and workers."""

import logging
import os
import sys


def configure_logging(level: str | None = None) -> None:
    lvl = getattr(logging, (level or os.environ.get("CODE_INTEL_LOG_LEVEL", "INFO")).upper(), logging.INFO)
    root = logging.getLogger()
    if root.handlers:
        root.setLevel(lvl)
        return
    logging.basicConfig(
        level=lvl,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        stream=sys.stderr,
    )
