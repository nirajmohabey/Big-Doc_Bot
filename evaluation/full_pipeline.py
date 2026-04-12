"""End-to-end evaluation: local golden repo → FAISS → retrieval → generation."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

from configs.settings import get_settings
from services.analyze_service import execute_analyze


def _mean_rouge1_f(summaries: list[dict[str, Any]], expected: dict[str, str]) -> float | None:
    if not expected:
        return None
    try:
        from rouge_score import rouge_scorer
    except ImportError:
        return None
    scorer = rouge_scorer.RougeScorer(["rouge1"], use_stemmer=True)
    scores: list[float] = []
    for row in summaries:
        path = (row.get("path") or "").replace("\\", "/").split("/")[-1]
        ref = expected.get(path)
        if not ref:
            continue
        pred = (row.get("summary") or "").strip()
        if not pred:
            continue
        scores.append(scorer.score(ref, pred)["rouge1"].fmeasure)
    if not scores:
        return None
    return round(sum(scores) / len(scores), 4)


def _retrieval_score_stats(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    top1: list[float] = []
    topk_mean: list[float] = []
    for s in summaries:
        ev = s.get("retrieval") or []
        if not ev:
            continue
        scores = [float(h.get("score", 0.0)) for h in ev if isinstance(h, dict)]
        if scores:
            top1.append(scores[0])
            topk_mean.append(sum(scores) / len(scores))
    return {
        "mean_top1_similarity": round(sum(top1) / len(top1), 6) if top1 else None,
        "mean_avg_topk_similarity": round(sum(topk_mean) / len(topk_mean), 6) if topk_mean else None,
        "files_with_retrieval_hits": len(top1),
    }


def _citation_grounding_rate(summaries: list[dict[str, Any]]) -> float | None:
    """Fraction of files where every cited_chunk_id appears in retrieval evidence."""
    if not summaries:
        return None
    ok = 0
    for s in summaries:
        cited = list(s.get("cited_chunk_ids") or [])
        ev = s.get("retrieval") or []
        allowed = {h.get("chunk_id") for h in ev if isinstance(h, dict)}
        if all(c in allowed for c in cited):
            ok += 1
    return round(ok / len(summaries), 4)


def _system_metrics() -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        import psutil

        p = psutil.Process()
        out["process_rss_mb"] = round(p.memory_info().rss / (1024 * 1024), 2)
        out["cpu_percent"] = round(p.cpu_percent(interval=0.05), 2)
    except Exception:
        pass
    return out


def run_full_pipeline_evaluation() -> dict[str, Any]:
    if os.environ.get("CODE_INTEL_SKIP_FULL_PIPELINE_EVAL", "").strip().lower() in (
        "1",
        "true",
        "yes",
    ):
        return {
            "skipped": True,
            "reason": "CODE_INTEL_SKIP_FULL_PIPELINE_EVAL is set",
        }

    settings = get_settings()
    golden = Path(__file__).resolve().parent / "fixtures" / "golden_repo"
    if not golden.is_dir():
        return {"error": "golden_repo fixture missing", "path": str(golden)}

    expected_path = golden / "expected_summaries.json"
    expected: dict[str, str] = {}
    if expected_path.is_file():
        expected = json.loads(expected_path.read_text(encoding="utf-8"))

    out_eval = settings.outputs_dir / "evaluation"
    out_eval.mkdir(parents=True, exist_ok=True)
    scratch = out_eval / "pipeline_run"
    scratch.mkdir(parents=True, exist_ok=True)

    wall0 = time.perf_counter()
    result = execute_analyze(
        kind="local",
        path=str(golden),
        url=None,
        branch=None,
        max_files=None,
        artifact_dir=scratch,
        settings=settings,
    )
    wall_ms = (time.perf_counter() - wall0) * 1000.0
    perf = (result.get("metadata") or {}).get("performance_ms") or {}

    summaries = result.get("summaries") or []
    issues = result.get("issues") or []
    meta = result.get("metadata") or {}

    retrieval_hits = 0
    for s in summaries:
        retrieval_hits += len(s.get("retrieval") or [])

    non_empty_summary = sum(1 for s in summaries if (s.get("summary") or "").strip())
    summary_coverage_ratio = non_empty_summary / max(len(summaries), 1)
    rouge1_mean = _mean_rouge1_f(summaries, expected)
    retr_stats = _retrieval_score_stats(summaries)
    cite_ground = _citation_grounding_rate(summaries)
    sys_m = _system_metrics()

    latency = {
        "wall_clock_ms": round(wall_ms, 2),
        "stage_ms": perf,
        "stages_total_ms": round(sum(float(v) for v in perf.values() if isinstance(v, (int, float))), 2)
        if perf
        else None,
    }

    report: dict[str, Any] = {
        "schema_version": "1.2",
        "golden_repo": str(golden),
        "repo_fingerprint": result.get("repo_fingerprint"),
        "latency": latency,
        "pipeline_performance_ms": perf,
        "system": sys_m,
        "metrics": {
            "files_analyzed": result.get("files_analyzed", 0),
            "total_retrieval_hits": retrieval_hits,
            "non_empty_summaries": non_empty_summary,
            "summary_coverage_ratio": round(summary_coverage_ratio, 4),
            "issues_files": len(issues),
            "rouge1_fmean_vs_expected": rouge1_mean,
            "retrieval_quality": retr_stats,
            "citation_grounding_rate": cite_ground,
        },
        "notes": [
            "summary_coverage_ratio: fraction of files with non-empty model summary.",
            "rouge1_fmean_vs_expected: mean ROUGE-1 F vs expected_summaries.json when present.",
            "retrieval_quality: similarity scores from FAISS inner product on L2-normalized vectors (higher is closer).",
            "citation_grounding_rate: share of files where all cited_chunk_ids appear in retrieval evidence.",
            "system: optional psutil process RSS/CPU when installed.",
        ],
    }
    report_path = out_eval / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path.resolve())
    return report
