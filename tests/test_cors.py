"""Which other sites may call each entry point from a browser."""

import importlib

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import api.main
from api.conversation_app import app as public_app
from configs.settings import Settings, get_settings

ALLOWED = "https://docs.example.com"
OTHERS = ["https://evil.example", "http://docs.example.com", "https://docs.example.com.evil.example", "null"]


@pytest.fixture
def full_app(monkeypatch):
    def build(origins=None):
        monkeypatch.delenv("CODE_INTEL_CORS_ORIGINS", raising=False)
        if origins is not None:
            monkeypatch.setenv("CODE_INTEL_CORS_ORIGINS", origins)
        get_settings.cache_clear()
        return importlib.reload(api.main).app

    yield build
    build()


def grants(app, origin, method="POST"):
    """The origin a browser would accept, on a plain request and on a preflight."""
    client = TestClient(app)
    plain = client.get("/v1/health", headers={"Origin": origin})
    assert plain.status_code == 200
    preflight = client.options("/v1/summarize", headers={
        "Origin": origin, "Access-Control-Request-Method": method,
        "Access-Control-Request-Headers": "x-analysis-key,content-type"})
    return [r.headers.get("access-control-allow-origin") for r in (plain, preflight)], preflight.status_code


@pytest.mark.parametrize("origin", [ALLOWED, *OTHERS])
def test_neither_entry_point_allows_other_sites_by_default(full_app, origin):
    for app in (full_app(), public_app):
        granted, preflight = grants(app, origin)
        assert granted == [None, None] and preflight >= 400


def test_listed_origin_is_allowed_on_the_full_api_only(full_app):
    app = full_app(f'["{ALLOWED}"]')
    assert grants(app, ALLOWED) == ([ALLOWED, ALLOWED], 200)
    assert grants(app, ALLOWED, method="DELETE")[1] == 400
    for origin in OTHERS:
        granted, preflight = grants(app, origin)
        assert granted == [None, None] and preflight == 400
    assert grants(public_app, ALLOWED)[0] == [None, None]


@pytest.mark.parametrize("value", ["*", "https://*.example.com", "https://docs.example.com/", "docs.example.com", "null"])
def test_vague_origins_are_refused(value):
    with pytest.raises(ValidationError, match="CORS origin"):
        Settings(cors_origins=(value,))
