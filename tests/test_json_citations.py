"""Grounded citation validation."""

import pytest

from llm.json_strict import safe_json_extract_object, validate_citations, validate_insight_payload


def test_validate_citations_ok():
    validate_citations(["a", "b"], {"a", "b", "c"})


def test_validate_citations_rejects_unknown():
    with pytest.raises(ValueError, match="invalid citation"):
        validate_citations(["x"], {"a"})


def test_insight_payload_requires_cited_chunk_ids():
    raw = '{"summary":"s","docstring":"d","issues":"i","cited_chunk_ids":[]}'
    d = safe_json_extract_object(raw)
    validate_insight_payload(d)
