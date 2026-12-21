"""FastAPI v1: liveness and validation (no heavy model downloads)."""

import hashlib

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from configs.settings import get_settings

from api.main import app


def test_v1_health_is_lightweight():
    c = TestClient(app)
    r = c.get("/v1/health")
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok"
    assert j["api_version"] == "v1"
    assert "faiss_available" in j
    assert "generator_configured" in j
    assert "embedding_model" in j


@pytest.fixture
def authorized(monkeypatch):
    monkeypatch.setattr(get_settings(), "analysis_keys", {"one": SecretStr("a" * 32)})
    return TestClient(app, headers={"X-Analysis-Key": "a" * 32})


def test_summarize_rag_requires_repo_fingerprint(authorized):
    c = authorized
    r = c.post(
        "/v1/summarize",
        json={
            "content": "def foo():\n    return 1\n",
            "use_repository_index": True,
            "repo_fingerprint": None,
        },
    )
    assert r.status_code == 400
    detail = r.json().get("detail", "")
    assert isinstance(detail, str)
    assert "repo_fingerprint" in detail.lower()


def test_analyze_accepts_a_json_job_submission(monkeypatch, authorized, tmp_path):
    from unittest.mock import Mock

    submit = Mock(return_value="fixture-job")
    monkeypatch.setattr("api.v1.router.submit_analyze_job", submit)
    monkeypatch.setattr(get_settings(), "local_repositories", {"fixture": tmp_path})
    response = authorized.post("/v1/jobs/analyze", json={"source": {"kind": "local", "repository": "fixture"}})
    assert response.status_code == 200
    assert response.json()["job_id"] == "fixture-job"
    submit.assert_called_once_with(kind="local", path=str(tmp_path.resolve()), url=None, branch=None,
                                   max_files=128, owner=hashlib.sha256(b"one").hexdigest())


def test_unknown_job_returns_404(authorized):
    c = authorized
    r = c.get("/v1/jobs/00000000-0000-0000-0000-000000000000")
    assert r.status_code == 404


def test_metrics_snapshot():
    c = TestClient(app)
    r = c.get("/v1/metrics")
    assert r.status_code == 200
    j = r.json()
    assert "counters" in j
    assert "job_duration_ms" in j
