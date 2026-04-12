"""FAISS inner-product index (cosine similarity on L2-normalized vectors)."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np

from ingestion.models import CodeChunk


class FaissCodeStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.chunks: list[CodeChunk] = []

    def add(self, embeddings: np.ndarray, chunks: list[CodeChunk]) -> None:
        if embeddings.shape[0] != len(chunks):
            raise ValueError("embeddings and chunks length mismatch")
        if embeddings.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {embeddings.shape[1]}")
        self.chunks.extend(chunks)
        self.index.add(embeddings.astype(np.float32))

    def search(self, query_emb: np.ndarray, top_k: int) -> list[tuple[CodeChunk, float]]:
        if query_emb.ndim == 1:
            query_emb = query_emb.reshape(1, -1)
        scores, indices = self.index.search(query_emb.astype(np.float32), min(top_k, len(self.chunks)))
        out: list[tuple[CodeChunk, float]] = []
        for idx, sc in zip(indices[0], scores[0]):
            if 0 <= idx < len(self.chunks):
                out.append((self.chunks[idx], float(sc)))
        return out

    def search_batch(self, query_embs: np.ndarray, fetch_k: int) -> list[list[tuple[CodeChunk, float]]]:
        """
        One FAISS call for all queries. query_embs: (nq, dim). fetch_k neighbors per query row.
        """
        if query_embs.size == 0:
            return []
        q = query_embs.astype(np.float32)
        if q.ndim == 1:
            q = q.reshape(1, -1)
        nq = q.shape[0]
        n_chunks = len(self.chunks)
        if n_chunks == 0:
            return [[] for _ in range(nq)]
        k = min(max(1, fetch_k), n_chunks)
        scores, indices = self.index.search(q, k)
        results: list[list[tuple[CodeChunk, float]]] = []
        for row in range(nq):
            pairs: list[tuple[CodeChunk, float]] = []
            for col in range(k):
                idx = int(indices[row, col])
                if idx < 0 or idx >= len(self.chunks):
                    continue
                pairs.append((self.chunks[idx], float(scores[row, col])))
            results.append(pairs)
        return results

    def save(self, directory: Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(directory / "index.faiss"))
        payload = [
            {
                "chunk_id": c.chunk_id,
                "relpath": c.relpath,
                "language": c.language,
                "start_line": c.start_line,
                "end_line": c.end_line,
                "content": c.content,
                "content_sha256": c.content_sha256,
            }
            for c in self.chunks
        ]
        (directory / "chunks.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> FaissCodeStore:
        directory = Path(directory)
        index = faiss.read_index(str(directory / "index.faiss"))
        raw = json.loads((directory / "chunks.json").read_text(encoding="utf-8"))
        store = cls(dim=index.d)
        for row in raw:
            store.chunks.append(
                CodeChunk(
                    chunk_id=row["chunk_id"],
                    relpath=row["relpath"],
                    language=row["language"],
                    start_line=row["start_line"],
                    end_line=row["end_line"],
                    content=row["content"],
                    content_sha256=row["content_sha256"],
                )
            )
        store.index = index
        if index.ntotal != len(store.chunks):
            raise ValueError(
                f"Corrupt or mismatched FAISS cache: index.ntotal={index.ntotal} "
                f"!= len(chunks)={len(store.chunks)}"
            )
        return store
