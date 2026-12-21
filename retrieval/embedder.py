"""Sentence-transformer embeddings with optional disk cache."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np

from configs.settings import Settings, get_settings
from ingestion.models import CodeChunk


def _fingerprint_for_cache(chunks: list[CodeChunk], model_id: str) -> str:
    lines = [f"{model_id}", *[f"{c.chunk_id}:{c.content_sha256}" for c in chunks]]
    h = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:20]
    return h


class EmbedderCache:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._model = None
        self._model_id = self.settings.embedding_model

    def _embedding_revision_norm(self) -> str:
        return (self.settings.embedding_revision or "").strip()

    def _embedding_cache_key(self) -> str:
        rev = self._embedding_revision_norm()
        return f"{self._model_id}@{rev}" if rev else self._model_id

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            rev = self._embedding_revision_norm()
            kwargs = {"revision": rev} if rev else {}
            self._model = SentenceTransformer(
                self._model_id, trust_remote_code=False, model_kwargs={"use_safetensors": True}, **kwargs
            )
        return self._model

    def encode_chunks(
        self,
        chunks: list[CodeChunk],
        cache_dir: Path | None = None,
        use_cache: bool = True,
    ) -> tuple[np.ndarray, list[CodeChunk]]:
        """
        Return L2-normalized embeddings (float32) aligned with chunk list.
        Loads from cache when fingerprint matches.
        """
        if not chunks:
            return np.zeros((0, 0), dtype=np.float32), []

        cache_root = cache_dir or self.settings.cache_dir
        fp = _fingerprint_for_cache(chunks, self._embedding_cache_key())
        cache_path = Path(cache_root) / "emb" / fp
        emb_file = cache_path / "embeddings.npy"
        meta_file = cache_path / "meta.json"

        if use_cache and emb_file.is_file() and meta_file.is_file():
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            rev_ok = meta.get("revision", "") == self._embedding_revision_norm()
            if meta.get("model") == self._model_id and rev_ok and meta.get("n") == len(chunks):
                emb = np.load(emb_file)
                return emb.astype(np.float32), chunks

        texts = [self._embed_input(c) for c in chunks]
        emb_list: list[np.ndarray] = []
        bs = self.settings.embedding_batch_size
        for i in range(0, len(texts), bs):
            batch = texts[i : i + bs]
            v = self.model.encode(
                batch,
                convert_to_numpy=True,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            emb_list.append(v.astype(np.float32))
        emb = np.vstack(emb_list)

        if use_cache:
            cache_path.mkdir(parents=True, exist_ok=True)
            np.save(emb_file, emb)
            meta_file.write_text(
                json.dumps(
                    {
                        "model": self._model_id,
                        "revision": self._embedding_revision_norm(),
                        "n": len(chunks),
                        "fp": fp,
                    }
                ),
                encoding="utf-8",
            )

        return emb, chunks

    @staticmethod
    def _embed_input(c: CodeChunk) -> str:
        return f"[{c.language}] {c.relpath}\n{c.content}"


def encode_queries(embedder: EmbedderCache, queries: list[str]) -> np.ndarray:
    m = embedder.model
    q = m.encode(
        queries,
        convert_to_numpy=True,
        show_progress_bar=False,
        normalize_embeddings=True,
    )
    return q.astype(np.float32)
