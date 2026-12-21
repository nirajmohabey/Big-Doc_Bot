"""Load persisted FAISS indices by repo_fingerprint (stateless, multi-worker safe)."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

from configs.settings import Settings
from retrieval.vector_store import FaissCodeStore

logger = logging.getLogger(__name__)


def index_directory(settings: Settings, fingerprint: str) -> Path:
    if not re.fullmatch(r"(?:[0-9a-f]{16}_)?[0-9a-f]{24}", fingerprint):
        raise ValueError("Invalid repository fingerprint")
    root = settings.cache_dir.resolve() / "faiss"
    directory = root / fingerprint
    if directory.resolve() != directory:
        raise ValueError("Invalid index directory")
    for name in ("manifest.json", "index.faiss", "chunks.json"):
        path = directory / name
        if path.resolve() != path:
            raise ValueError("Invalid index file")
    return directory


def file_digest(path: Path) -> str:
    if path.stat().st_size > 128 * 1024 * 1024:
        raise ValueError("Index artifact exceeds the size limit")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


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
    out_dir = index_directory(settings, repo_fingerprint)
    idx_file = out_dir / "index.faiss"
    man_file = out_dir / "manifest.json"
    if not idx_file.is_file() or not (out_dir / "chunks.json").is_file():
        raise FileNotFoundError(
            "No persisted FAISS index for this fingerprint"
        )
    if not man_file.is_file():
        raise ValueError(f"Missing manifest.json for fingerprint {repo_fingerprint!r}")
    man = json.loads(man_file.read_text(encoding="utf-8"))
    if not manifest_matches_settings(man, settings):
        raise ValueError(
            "FAISS manifest does not match current CODE_INTEL_EMBEDDING_MODEL / "
            "CODE_INTEL_EMBEDDING_REVISION; re-run analyze for this repository."
        )
    if (man.get("fingerprint") != repo_fingerprint
            or man.get("index_sha256") != file_digest(idx_file)
            or man.get("chunks_sha256") != file_digest(out_dir / "chunks.json")):
        raise ValueError("Index metadata mismatch. Re-run the analysis.")
    store = FaissCodeStore.load(out_dir)
    if store.dim != man.get("dimension") or len(store.chunks) != man.get("n_chunks"):
        raise ValueError("Index dimensions do not match the manifest")
    logger.info(
        "loaded_faiss fingerprint=%s ntotal=%s",
        repo_fingerprint,
        store.index.ntotal,
    )
    return store, man
