"""Evaluate RAG vs no-context generation; optional second model from settings."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from configs.settings import get_settings
from evaluation.metrics import rouge_l
from infrastructure.model_resources import get_embedder
from ingestion.chunker import chunk_text
from llm.model_loader import load_generator
from llm.rag_generate import generate_structured_insight
from retrieval.service import build_context_from_hits, chunk_ids_from_hits, retrieve_for_query
from retrieval.vector_store import FaissCodeStore

FIXTURES = Path(__file__).parent / "fixtures"


def _load_eval_samples() -> list[dict]:
    """Load the snippets and the golden repository files, each with its reference summary."""
    lines = (FIXTURES / "eval_samples.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    golden = FIXTURES / "golden_repo"
    summaries = json.loads((golden / "expected_summaries.json").read_text(encoding="utf-8"))
    for name, summary in summaries.items():
        code = (golden / name).read_text(encoding="utf-8")
        rows.append({"id": name, "language": "python", "code": code, "reference_summary": summary})
    return rows


def _index_samples(samples: list[dict], embedder) -> FaissCodeStore:
    chunks = [
        chunk for row in samples for chunk in chunk_text(row["code"], row["id"], row["language"])
    ]
    vectors, chunks = embedder.encode_chunks(chunks, use_cache=False)
    store = FaissCodeStore(vectors.shape[1])
    store.add(vectors, chunks)
    return store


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

    embedder = get_embedder()
    store = _index_samples(samples, embedder)
    for row in samples:
        code = row["code"]
        ref = row["reference_summary"]
        # Search the other files only. Finding the target again would just repeat the prompt.
        hits = retrieve_for_query(store, code[:1200], embedder, exclude_relpaths={row["id"]})
        rag_ctx = build_context_from_hits(hits)
        allowed = chunk_ids_from_hits(hits)
        ins_rag = generate_structured_insight(primary, rag_ctx, code, allowed)
        ins_plain = generate_structured_insight(primary, "", code, set())
        r_rag = rouge_l(ins_rag.summary, ref)
        r_plain = rouge_l(ins_plain.summary, ref)
        agg_rag.append(r_rag)
        agg_plain.append(r_plain)
        sample_res = {
            "id": row["id"],
            "retrieved": list(dict.fromkeys(chunk.relpath for chunk, _ in hits)),
            "rougeL_rag": round(r_rag, 4),
            "rougeL_no_context": round(r_plain, 4),
            "delta_rag_minus_plain": round(r_rag - r_plain, 4),
        }
        if secondary is not None:
            ins_b = generate_structured_insight(secondary, rag_ctx, code, allowed)
            r_b = rouge_l(ins_b.summary, ref)
            agg_alt.append(r_b)
            sample_res["rougeL_baseline_model_rag"] = round(r_b, 4)
        results.append(sample_res)

    def mean(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else 0.0

    out = {
        "schema_version": "2.3",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "primary_model": settings.generator_model,
        "baseline_model": secondary_path or None,
        "samples_evaluated": len(samples),
        "mean_rougeL_rag": mean(agg_rag),
        "mean_rougeL_no_context": mean(agg_plain),
        "per_sample": results,
        "note": (
            "ROUGE-L compares each summary with its reference; higher is closer. Context comes from the "
            f"other fixture files, never the target. {len(samples)} samples are too few to rank models."
        ),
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
