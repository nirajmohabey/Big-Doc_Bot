"""Operator admission, source limits and public workspace behavior."""

import io
import stat
import zipfile
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from api.main import app
from configs.settings import Settings, get_settings
from ingestion.notebooks import notebook_to_code
from ingestion.scanner import github_source, ingest_github_url, ingest_local_path
from services.conversations import CapacityError, ConversationStore, fixture_snapshot
from services.jobs import QueueFull, submit_analyze_job


def test_heavy_routes_require_configured_operator(monkeypatch):
    client = TestClient(app)
    monkeypatch.setattr(get_settings(), "analysis_keys", {})
    assert client.get("/v1/ready").status_code == 503
    monkeypatch.setattr(get_settings(), "analysis_keys", {"test": SecretStr("x" * 32)})
    assert client.get("/v1/ready").status_code == 401
    for endpoint in ("evaluation/fixtures", "evaluation/pipeline", "summarize", "jobs/analyze"):
        assert client.post("/v1/" + endpoint, json={}).status_code == 401
    client.headers["X-Analysis-Key"] = "x" * 32
    assert client.post("/v1/jobs/analyze", json={"source": {"kind": "local", "path": "fixture"}}).status_code == 422
    assert client.post("/v1/jobs/analyze", json={"source": {"kind": "local", "repository": "unconfigured"}}).status_code == 422
    assert client.post("/v1/summarize", json={"content": "a" * 65537}).status_code == 413
    assert client.post("/v1/summarize", json={"content": "a", "repo_fingerprint": "unknown"}).status_code == 422


def test_operator_admission_is_atomic(tmp_path, monkeypatch):
    backend = Mock()
    monkeypatch.setattr("infrastructure.jobs.backend.get_analyze_job_backend", lambda _: backend)
    monkeypatch.setattr(get_settings(), "outputs_dir", tmp_path)

    def submit(owner):
        try:
            return submit_analyze_job("local", "fixture", None, None, 1, owner)
        except QueueFull:
            return None

    with ThreadPoolExecutor(6) as workers:
        jobs = list(workers.map(submit, ["a" * 64] * 6))
    assert sum(job is not None for job in jobs) == 4
    assert submit("b" * 64)
    assert backend.submit_analyze.call_count == 5


def test_public_reservations_expire_and_have_a_separate_budget(tmp_path, monkeypatch):
    now = 100
    monkeypatch.setattr("services.conversations.time.time", lambda: now)
    database = tmp_path / "test.db"
    sessions = ConversationStore(database, max_sessions=16)
    snapshot = fixture_snapshot()
    for n in range(8):
        sessions.create(f"test-{n}", snapshot, public_client="a")
    other_worker = ConversationStore(database, max_sessions=16)
    assert other_worker.create("test-1", snapshot, public_client="a")["session_id"] == "test-1"
    with pytest.raises(CapacityError):
        other_worker.create("next", snapshot, public_client="a")
    for n in range(6):
        sessions.create(f"other-{n}", snapshot, public_client="b")
    with pytest.raises(CapacityError):
        other_worker.create("extra", snapshot, public_client="b")
    assert sessions.create("operator", snapshot)
    sessions.submit("test-2", "first", "Explain the checksum")
    now += 601
    assert other_worker.create("next", snapshot, public_client="a")
    assert other_worker.get("test-2")["turns"]
    with pytest.raises(KeyError):
        other_worker.get("test-1")


def test_snapshot_ignores_archive_links_and_honors_file_limit(monkeypatch):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.comment = b"a" * 40
        link = zipfile.ZipInfo("repo-main/a.py")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        bundle.writestr(link, "b.py")
        bundle.writestr("repo-main/b.py", "value = 1")
        bundle.writestr("repo-main/c.py", "value = 2")
    monkeypatch.setattr("ingestion.scanner._download_archive", lambda slug, branch: archive)
    result = ingest_github_url("https://github.com/owner/repo.git", max_files=1)
    assert result.commit_sha == "a" * 40
    assert result.contents == {"b.py": "value = 1"}
    assert archive.closed
    assert github_source("https://github.com/owner/repo/", "release/v2") == ("owner/repo", "release/v2")
    for url in ("http://github.com/owner/repo", "https://invalid.example/owner/repo", "https://github.com/owner"):
        with pytest.raises(ValueError):
            github_source(url, "main")


def test_archive_is_closed_if_parsing_fails(monkeypatch):
    data = io.BytesIO(b"not an archive")
    monkeypatch.setattr("ingestion.scanner._download_archive", lambda slug, branch: data)
    with pytest.raises(zipfile.BadZipFile):
        ingest_github_url("https://github.com/owner/repo")
    assert data.closed


def test_local_file_and_notebook_limits(tmp_path):
    assert notebook_to_code("[]") == ""
    assert notebook_to_code('{"cells":[null,{"cell_type":"code","source":[null]}]}') == ""
    assert notebook_to_code('{"cells":[{"cell_type":"code","source":["x = 1"]}]}') == "x = 1"
    (tmp_path / "a.py").write_text("x = 1")
    (tmp_path / "b.py").write_bytes(b"x" * (512 * 1024 + 1))
    assert list(ingest_local_path(tmp_path, max_files=1).contents) == ["a.py"]
    with pytest.raises(ValueError, match="512 KiB"):
        ingest_local_path(tmp_path)


def test_only_pinned_models_are_loaded(monkeypatch):
    from llm import model_loader

    with pytest.raises(ValueError, match="full Hub commit"):
        Settings(generator_model="owner/model", generator_revision="main")
    model = Mock()
    tokenizer = Mock()
    monkeypatch.setattr(model_loader.AutoTokenizer, "from_pretrained", tokenizer)
    monkeypatch.setattr(model_loader.AutoModelForSeq2SeqLM, "from_pretrained", model)
    settings = get_settings()
    assert model_loader.load_generator(settings.generator_model)
    for loader in (tokenizer, model):
        assert loader.call_args.kwargs["trust_remote_code"] is False
        assert loader.call_args.kwargs["revision"] == settings.generator_revision
    assert model.call_args.kwargs["use_safetensors"] is True
