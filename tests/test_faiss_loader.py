"""Stateless FAISS load by repo_fingerprint."""

import pytest

from configs.settings import get_settings
from infrastructure.faiss_loader import load_persisted_faiss_store


def test_missing_index_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_persisted_faiss_store("__nonexistent_fingerprint__", get_settings())
