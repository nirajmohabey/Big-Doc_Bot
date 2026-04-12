"""FAISS store integrity."""

import json
from pathlib import Path

import numpy as np
import pytest

from ingestion.models import CodeChunk
from retrieval.vector_store import FaissCodeStore


def test_faiss_load_rejects_ntotal_mismatch(tmp_path: Path):
    ch = CodeChunk(
        chunk_id="a.py:0-5:x",
        relpath="a.py",
        language="python",
        start_line=1,
        end_line=2,
        content="x",
        content_sha256="a" * 64,
    )
    dim = 8
    store = FaissCodeStore(dim)
    emb = np.ones((1, dim), dtype=np.float32)
    store.add(emb, [ch])
    store.save(tmp_path)

    payload = json.loads((tmp_path / "chunks.json").read_text(encoding="utf-8"))
    payload.append(
        {
            "chunk_id": "orphan",
            "relpath": "b.py",
            "language": "python",
            "start_line": 1,
            "end_line": 1,
            "content": "y",
            "content_sha256": "b" * 64,
        }
    )
    (tmp_path / "chunks.json").write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="Corrupt or mismatched FAISS cache"):
        FaissCodeStore.load(tmp_path)


def test_search_batch_matches_single_search():
    dim = 4
    store = FaissCodeStore(dim)
    chunks = [
        CodeChunk(
            chunk_id=f"c{i}",
            relpath=f"f{i}.py",
            language="python",
            start_line=1,
            end_line=1,
            content="x",
            content_sha256="a" * 64,
        )
        for i in range(5)
    ]
    emb = np.eye(5, dim, dtype=np.float32)
    store.add(emb, chunks)
    q = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    batch = store.search_batch(q, 2)
    assert len(batch) == 2
    s0 = store.search(q[0], top_k=2)
    s1 = store.search(q[1], top_k=2)
    assert [c.chunk_id for c, _ in batch[0]] == [c.chunk_id for c, _ in s0]
    assert [c.chunk_id for c, _ in batch[1]] == [c.chunk_id for c, _ in s1]
