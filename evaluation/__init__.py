"""Evaluation entrypoints (lazy imports avoid pulling HF stacks on `import evaluation`)."""

from __future__ import annotations

from typing import Any

__all__ = ["run_evaluation", "run_full_pipeline_evaluation"]


def __getattr__(name: str) -> Any:
    if name == "run_evaluation":
        from evaluation.runner import run_evaluation

        return run_evaluation
    if name == "run_full_pipeline_evaluation":
        from evaluation.full_pipeline import run_full_pipeline_evaluation

        return run_full_pipeline_evaluation
    raise AttributeError(name)
