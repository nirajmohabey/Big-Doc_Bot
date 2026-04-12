"""Chunker invariants: stable ids for reproducible embedding cache."""

from ingestion.chunker import chunk_text


def test_chunk_ids_stable_across_calls():
    code = "def foo():\n    return 42\n"
    first = chunk_text(code, "pkg/module.py", "python")
    second = chunk_text(code, "pkg/module.py", "python")
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]


def test_chunk_id_includes_relpath():
    code = "x = 1\n"
    a = chunk_text(code, "a.py", "python")
    b = chunk_text(code, "b.py", "python")
    assert a and b
    assert a[0].chunk_id != b[0].chunk_id
