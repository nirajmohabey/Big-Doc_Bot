"""Lint counts, the prompt budget, the insight cache and the fixture evaluation."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from configs.settings import get_settings
from llm import rag_generate, static_analysis
from llm.model_loader import GeneratorModel
from llm.rag_generate import _fit_prompt, _visible_ids, generate_structured_insight

LIMIT = 600


class Words:
    """A tokenizer with one token per word, which needs no download."""

    pad_token_id = eos_token_id = 0

    def encode(self, text, **_):
        return text.split() + ["</s>"]


def test_pylint_problems_are_counted():
    code = "import os\nimport requests\n\ndef f(x=[]):\n    y = 1\n    return undefined_name\n"
    result = static_analysis.run_linter(code, "python")
    assert result["status"] == "checked" and result["num_issues"] == 6
    assert "E0602" in result["raw_output"] and "import-error" not in result["raw_output"]
    assert static_analysis.run_linter("x = 1\n", "python")["num_issues"] == 0


def test_syntax_error_is_one_problem():
    assert static_analysis.run_linter("def f(:\n", "python")["num_issues"] == 1


@pytest.mark.parametrize("language", ["python", "javascript", "typescript", "go"])
def test_missing_linter_is_not_clean_code(monkeypatch, language):
    monkeypatch.setenv("PATH", "")
    monkeypatch.setattr(sys, "executable", "/missing/python")
    result = static_analysis.run_linter("x = 1\n", language)
    assert result["status"] == "not_checked" and result["num_issues"] is None


@pytest.mark.parametrize("output, suffix, count", [
    ('[{"messages": [{"line": 1, "message": "Unused", "ruleId": "no-unused-vars"}]}]', ".js", 1),
    ('[{"messages": [{"line": 1, "message": "Unexpected token", "ruleId": null, "fatal": true}]}]', ".js", 1),
    ('[{"messages": [{"line": 1, "message": "Unexpected token", "ruleId": null, "fatal": true}]}]', ".ts", None),
    ("", ".js", None),
])
def test_eslint_results(monkeypatch, output, suffix, count):
    monkeypatch.setattr(static_analysis, "_run", lambda *_: (output, "no config"))
    assert static_analysis.run_eslint_on_code("x", suffix=suffix)["num_issues"] == count


def chunk(name, words):
    return f"--- chunk_id={name} | {name}.py (lines 1-9, sim=0.900) ---\n" + f"{name}_word " * words + "\n"


@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("code_words", [20, 5000])
@pytest.mark.parametrize("suffix", ["", "\nOutput ONLY JSON.\n"])
def test_long_context_never_removes_the_target(causal, code_words, suffix):
    context = "\n".join(chunk(name, 90) for name in ("one", "two", "three", "four", "five", "six"))
    code = "TARGET_START " + "code " * code_words
    prompt = _fit_prompt(Words(), context, code, causal, suffix, LIMIT)
    assert len(Words().encode(prompt)) <= LIMIT
    assert "TARGET_START" in prompt and prompt.rstrip().endswith("ONLY JSON." if suffix else ("### JSON", "JSON:"))
    visible = _visible_ids(prompt, {"one", "two", "three", "four", "five", "six"})
    assert "one" in visible and "six" not in visible
    for name in visible:
        assert f"{name}_word" in prompt


def test_short_prompt_is_unchanged():
    context = chunk("one", 5)
    assert _fit_prompt(Words(), context, "x = 1", False, "", LIMIT) == rag_generate._build_prompt(
        context, "x = 1", False
    )


def generator(monkeypatch, reply):
    prompts = []

    def forward(_gen, batch, _max_new_tokens):
        prompts.extend(batch)
        return [reply] * len(batch)

    monkeypatch.setattr(rag_generate, "_run_one_forward", forward)
    monkeypatch.setattr(rag_generate, "_prompt_token_lens", lambda _t, texts, _m: [1] * len(texts))
    return GeneratorModel(Words(), SimpleNamespace(), False, "stub"), prompts


def test_only_visible_chunks_can_be_cited(monkeypatch):
    monkeypatch.setattr(get_settings(), "generation_max_input_tokens", LIMIT)
    reply = json.dumps({"summary": "s", "docstring": "d", "issues": "", "cited_chunk_ids": ["six"]})
    gen, _ = generator(monkeypatch, reply)
    context = "\n".join(chunk(name, 200) for name in ("one", "six"))
    result = generate_structured_insight(gen, context, "code " * 300, {"one", "six"})
    assert not result.parsed and result.cited_chunk_ids == []


def test_fallback_is_marked_as_not_parsed(monkeypatch):
    gen, _ = generator(monkeypatch, "not json")
    result = generate_structured_insight(gen, "", "x = 1")
    assert result.summary == "not json" and not result.parsed


@pytest.mark.parametrize("reply, cached", [
    ("not json", 0),
    ('{"summary": "s", "docstring": "d", "issues": "", "cited_chunk_ids": []}', 2),
])
def test_only_parsed_answers_are_cached(monkeypatch, tmp_path, reply, cached):
    from services import analyze_service

    repo = tmp_path / "repo"
    repo.mkdir()
    for name in ("a.py", "b.py"):
        (repo / name).write_text(f"def {name[0]}():\n    return 1\n", encoding="utf-8")
    settings = get_settings().model_copy(update={
        "cache_dir": tmp_path / "cache", "outputs_dir": tmp_path / "out", "analyze_insight_cache": True,
    })
    gen, _ = generator(monkeypatch, reply)
    embedder = stub_embedder(settings)
    monkeypatch.setattr(analyze_service, "get_settings", lambda: settings)
    monkeypatch.setattr(analyze_service, "get_generator", lambda: gen)
    monkeypatch.setattr(analyze_service, "get_embedder", lambda: embedder)
    monkeypatch.setattr("retrieval.service.EmbedderCache", lambda _s: embedder)
    analyze_service.execute_analyze(
        kind="local", path=str(repo), url=None, branch=None, max_files=None, settings=settings
    )
    assert len(list((tmp_path / "cache").rglob("analyze_insight/**/*.json"))) == cached


def stub_embedder(settings):
    from retrieval.embedder import EmbedderCache

    class Model:
        def encode(self, texts, **_):
            rows = np.array([[text.count(c) + 1e-3 for c in "abcdefgh"] for text in texts], dtype=np.float32)
            return rows / np.linalg.norm(rows, axis=1, keepdims=True)

    embedder = EmbedderCache(settings)
    embedder._model = Model()
    return embedder


def test_evaluation_never_retrieves_the_target(monkeypatch, tmp_path):
    from evaluation import runner

    settings = get_settings().model_copy(update={"outputs_dir": tmp_path, "generator_baseline_model": ""})
    reply = json.dumps({"summary": "adds one", "docstring": "", "issues": "", "cited_chunk_ids": []})
    gen, prompts = generator(monkeypatch, reply)
    monkeypatch.setattr(runner, "get_settings", lambda: settings)
    monkeypatch.setattr(runner, "load_generator", lambda *_, **__: gen)
    monkeypatch.setattr(runner, "get_embedder", lambda: stub_embedder(settings))
    report = runner.run_evaluation()
    assert report["samples_evaluated"] == 5
    for row in report["per_sample"]:
        assert row["retrieved"] and row["id"] not in row["retrieved"]
    assert sum("chunk_id=" in p.split("Retrieved context:")[1] for p in prompts) == 5
