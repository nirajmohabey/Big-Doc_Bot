"""ROUGE-L for comparing generation to references (HF-free path uses rouge_score)."""

from __future__ import annotations

from rouge_score import rouge_scorer


def rouge_l(prediction: str, reference: str) -> float:
    if not prediction.strip() or not reference.strip():
        return 0.0
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return scorer.score(reference, prediction)["rougeL"].fmeasure
