"""
Process-local caches for heavy HF models (weights).

This is not business state: no repo fingerprint or FAISS index is stored here.
Each worker process has its own cache — safe for multi-worker deployments.
"""

from __future__ import annotations

from threading import Lock
from typing import TYPE_CHECKING, Optional

from configs.settings import get_settings
from retrieval.embedder import EmbedderCache

if TYPE_CHECKING:
    from llm.model_loader import GeneratorModel

_lock = Lock()
_embedder: EmbedderCache | None = None
_embedder_key: tuple[str, str] | None = None
_generator: Optional["GeneratorModel"] = None
_generator_key: tuple[str, str] | None = None


def get_embedder() -> EmbedderCache:
    global _embedder, _embedder_key
    settings = get_settings()
    key = (settings.embedding_model, (settings.embedding_revision or "").strip())
    with _lock:
        if _embedder is not None and _embedder_key == key:
            return _embedder
        _embedder = EmbedderCache(settings)
        _embedder_key = key
        return _embedder


def get_generator() -> Optional["GeneratorModel"]:
    global _generator, _generator_key
    from llm.model_loader import load_generator

    settings = get_settings()
    path = (settings.generator_model or "").strip()
    rev = (settings.generator_revision or "").strip()
    key = (path, rev)
    if not path:
        with _lock:
            _generator = None
            _generator_key = None
        return None
    with _lock:
        if _generator is not None and _generator_key == key:
            return _generator
        _generator = load_generator(path, local_files_only=False)
        _generator_key = key
        return _generator
