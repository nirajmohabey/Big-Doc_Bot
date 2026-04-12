"""Evaluate RAG vs no-context generation; optional second model from settings."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from configs.settings import get_settings
from evaluation.metrics import rouge_l
from llm.model_loader import load_generator
from llm.rag_generate import generate_structured_insight


def _load_eval_samples() -> list[dict]:
    path = Path(__file__).parent / "fixtures" / "eval_samples.jsonl"
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def run_evaluation() -> dict:
    settings = get_settings()
    primary = load_generator(settings.generator_model or "", local_files_only=False)
    secondary_path = (settings.generator_baseline_model or "").strip()
    secondary = load_generator(secondary_path, local_files_only=False) if secondary_path else None

    samples = _load_eval_samples()
    results: list[dict] = []
    agg_rag: list[float] = []
    agg_plain: list[float] = []
    agg_alt: list[float] = []

    if primary is None:
        return {
            "error": "primary generator_model could not be loaded",
            "samples_evaluated": 0,
        }

    syn_chunk = "eval_fixture_ctx_1"
    for row in samples:
        code = row["code"]
        ref = row["reference_summary"]
        rag_ctx = (
            f"--- chunk_id={syn_chunk} | synthetic (lines 1-99, sim=1.000) ---\n"
            f"{code[:400]}\n"
        )
        ins_rag = generate_structured_insight(primary, rag_ctx, code, {syn_chunk})
        ins_plain = generate_structured_insight(primary, "", code, set())
        r_rag = rouge_l(ins_rag.summary, ref)
        r_plain = rouge_l(ins_plain.summary, ref)
        agg_rag.append(r_rag)
        agg_plain.append(r_plain)
        sample_res = {
            "id": row["id"],
            "rougeL_rag": round(r_rag, 4),
            "rougeL_no_context": round(r_plain, 4),
            "delta_rag_minus_plain": round(r_rag - r_plain, 4),
        }
        if secondary is not None:
            ins_b = generate_structured_insight(secondary, rag_ctx, code, {syn_chunk})
            r_b = rouge_l(ins_b.summary, ref)
            agg_alt.append(r_b)
            sample_res["rougeL_baseline_model_rag"] = round(r_b, 4)
        results.append(sample_res)

    def mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    out = {
        "schema_version": "2.2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "primary_model": settings.generator_model,
        "baseline_model": secondary_path or None,
        "samples_evaluated": len(samples),
        "mean_rougeL_rag": mean(agg_rag),
        "mean_rougeL_no_context": mean(agg_plain),
        "per_sample": results,
        "note": "ROUGE-L compares model summary to reference_summary in fixtures; higher is closer overlap.",
    }
    if secondary is not None and agg_alt:
        out["mean_rougeL_baseline_model_rag"] = mean(agg_alt)

    out_path = settings.outputs_dir / "evaluation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    out["output_path"] = str(out_path)
    return out


if __name__ == "__main__":
    import json as _json

    print(_json.dumps(run_evaluation(), indent=2))
