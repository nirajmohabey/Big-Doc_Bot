"""Retrieval payload shape (no torch/transformers import chain)."""

from ingestion.models import CodeChunk
from retrieval.evidence import retrieval_evidence


def test_retrieval_evidence_rounds_score():
    ch = CodeChunk(
        chunk_id="f.py:0-10:abc",
        relpath="f.py",
        language="python",
        start_line=1,
        end_line=5,
        content="pass",
        content_sha256="0" * 64,
    )
    out = retrieval_evidence([(ch, 0.9123456789)])
    assert len(out) == 1
    assert out[0]["chunk_id"] == "f.py:0-10:abc"
    assert out[0]["relpath"] == "f.py"
    assert out[0]["score"] == 0.912346
    assert out[0]["start_line"] == 1
    assert out[0]["end_line"] == 5
