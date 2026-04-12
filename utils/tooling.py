"""Detect optional CLI tools used by ingestion and static analysis."""

from __future__ import annotations

import shutil


def tools_on_path() -> dict[str, bool]:
    """Return whether key executables are discoverable on PATH."""
    return {
        "git": shutil.which("git") is not None,
        "pylint": shutil.which("pylint") is not None,
        "eslint": shutil.which("eslint") is not None,
    }
