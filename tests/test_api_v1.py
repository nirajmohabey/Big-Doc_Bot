"""FastAPI v1: liveness and validation (no heavy model downloads)."""

from fastapi.testclient import TestClient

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


def test_summarize_rag_requires_repo_fingerprint():
    c = TestClient(app)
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


def test_analyze_accepts_a_json_job_submission(monkeypatch):
    from unittest.mock import Mock

    submit = Mock(return_value="fixture-job")
    monkeypatch.setattr("api.v1.router.submit_analyze_job", submit)
    response = TestClient(app).post("/v1/jobs/analyze", json={"source": {"kind": "local", "path": "fixture"}})
    assert response.status_code == 200
    assert response.json()["job_id"] == "fixture-job"
    submit.assert_called_once_with(kind="local", path="fixture", url=None, branch=None, max_files=None)


def test_unknown_job_returns_404():
    c = TestClient(app)
    r = c.get("/v1/jobs/00000000-0000-0000-0000-000000000000")
    assert r.status_code == 404


def test_metrics_snapshot():
    c = TestClient(app)
    r = c.get("/v1/metrics")
    assert r.status_code == 200
    j = r.json()
    assert "counters" in j
    assert "job_duration_ms" in j
