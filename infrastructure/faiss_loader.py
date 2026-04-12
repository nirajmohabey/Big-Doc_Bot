"""Load persisted FAISS indices by repo_fingerprint (stateless, multi-worker safe)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from configs.settings import Settings
from retrieval.vector_store import FaissCodeStore

logger = logging.getLogger(__name__)


def manifest_matches_settings(man: dict[str, Any], settings: Settings) -> bool:
    emb_rev = (settings.embedding_revision or "").strip()
    man_rev = (man.get("embedding_revision") or "").strip()
    return bool(
        man.get("embedding_model") == settings.embedding_model
        and man_rev == emb_rev
    )


def load_persisted_faiss_store(repo_fingerprint: str, settings: Settings) -> tuple[FaissCodeStore, dict[str, Any]]:
    """
    Load index from disk only. Validates manifest vs current embedding model + revision.
    """
    out_dir = settings.cache_dir / "faiss" / repo_fingerprint
    idx_file = out_dir / "index.faiss"
    man_file = out_dir / "manifest.json"
    if not idx_file.is_file() or not (out_dir / "chunks.json").is_file():
        raise FileNotFoundError(
            f"No persisted FAISS index for fingerprint {repo_fingerprint!r} under {out_dir}"
        )
    if not man_file.is_file():
        raise ValueError(f"Missing manifest.json for fingerprint {repo_fingerprint!r}")
    man = json.loads(man_file.read_text(encoding="utf-8"))
    if not manifest_matches_settings(man, settings):
        raise ValueError(
            "FAISS manifest does not match current CODE_INTEL_EMBEDDING_MODEL / "
            "CODE_INTEL_EMBEDDING_REVISION; re-run analyze for this repository."
        )
    store = FaissCodeStore.load(out_dir)
    logger.info(
        "loaded_faiss fingerprint=%s ntotal=%s",
        repo_fingerprint,
        store.index.ntotal,
    )
    return store, man
