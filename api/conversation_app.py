"""Public, model-free profile of the repository documentation service."""
import hashlib
import ipaddress
import os
import re
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from uuid import UUID

from fastapi import APIRouter, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from starlette.types import ASGIApp, Receive, Scope, Send

from api.operators import Operator, operator_settings
from services.conversations import CapacityError, ConflictError, ConversationStore, analysis_job_snapshot, fixture_snapshot

ROOT = Path(__file__).resolve().parents[1]
router = APIRouter(prefix="/v1/conversations", tags=["conversations"])
job_router = APIRouter(prefix="/v1/jobs", tags=["conversations"])


class ConversationBodyLimit:
    """Bound JSON requests before parsing, including requests streamed without a size."""
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        path = scope.get("path", "")
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        limit = 65536 if path.rstrip("/") == "/v1/summarize" else 8192
        payload = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            part = message.get("body", b"")
            if len(payload) + len(part) > limit:
                return await JSONResponse({"detail": "Request too large."}, status_code=413)(scope, receive, send)
            payload.extend(part)
            if not message.get("more_body"):
                break
        consumed = False

        async def replay():
            nonlocal consumed
            if consumed:
                return await receive()
            consumed = True
            return {"type": "http.request", "body": bytes(payload), "more_body": False}

        return await self.app(scope, replay, send)


class SessionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session_id: UUID
    token: SecretStr


class TurnRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_key: str = Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_-]+$")
    question: str = Field(min_length=1, max_length=800)


class StepRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_checkpoint: int = Field(strict=True, ge=0, le=3)


@lru_cache(maxsize=1)
def store():
    database = os.environ.get("BIGDOC_DATABASE_URL") or os.environ.get("DATABASE_URL")
    if not database:
        if os.environ.get("VERCEL"):
            raise HTTPException(503, "The checkpoint database is unavailable. Retry shortly.")
        database = ROOT / "outputs/conversations/checkpoints.sqlite3"
    return ConversationStore(database)


def session_key(session_id: UUID, token: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9_-]{43}", token):
        raise HTTPException(401, "A valid conversation key is required.")
    return hashlib.sha256(f"{session_id}:{token}".encode("ascii")).hexdigest()


def authorized(session_id: UUID, header: str | None):
    scheme, _, token = (header or "").partition(" ")
    if scheme.lower() != "bearer":
        raise HTTPException(401, "A conversation key is required.")
    return session_key(session_id, token)


@contextmanager
def errors():
    try:
        yield
    except (KeyError, FileNotFoundError):
        raise HTTPException(404, "Conversation, turn or source unavailable.") from None
    except CapacityError as exc:
        raise HTTPException(429, str(exc)) from None
    except ConflictError as exc:
        raise HTTPException(409, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None


def view(session_id, result):
    return {**result, "session_id": str(session_id)}


def public_bucket(request: Request) -> str:
    host = request.client.host if request.client else "unknown"
    if os.environ.get("VERCEL"):
        host = request.headers.get("x-vercel-forwarded-for", host).split(",")[0].strip()
    try:
        ip = ipaddress.ip_address(host)
        if isinstance(ip, ipaddress.IPv6Address):
            host = str(ip.ipv4_mapped or ipaddress.ip_network((ip, 64), strict=False))
    except ValueError:
        host = "unknown"
    return hashlib.sha256(host.encode()).hexdigest()


@router.post("")
def start(request: Request, body: SessionRequest):
    key = session_key(body.session_id, body.token.get_secret_value())
    with errors():
        return view(body.session_id, store().create(key, fixture_snapshot(), public_client=public_bucket(request)))


@router.get("/{session_id}")
def reopen(session_id: UUID, authorization: str | None = Header(default=None)):
    with errors():
        return view(session_id, store().get(authorized(session_id, authorization)))


@router.post("/{session_id}/turns")
def ask(session_id: UUID, body: TurnRequest, authorization: str | None = Header(default=None)):
    with errors():
        return view(session_id, store().submit(authorized(session_id, authorization), body.request_key, body.question))


@router.post("/{session_id}/turns/{turn_id}/step")
def advance(session_id: UUID, turn_id: UUID, body: StepRequest, authorization: str | None = Header(default=None)):
    with errors():
        return view(session_id, store().step(authorized(session_id, authorization), str(turn_id), body.expected_checkpoint))


@router.get("/{session_id}/source")
def source(session_id: UUID, chunk_id: str = Query(min_length=1, max_length=1024), authorization: str | None = Header(default=None)):
    with errors():
        return store().source(authorized(session_id, authorization), chunk_id)


@job_router.post("/{job_id}/conversation")
def from_analysis(job_id: UUID, body: SessionRequest, owner: Operator):
    key = session_key(body.session_id, body.token.get_secret_value())
    with errors():
        snapshot = analysis_job_snapshot(str(job_id), operator_settings(owner).outputs_dir)
        return view(body.session_id, store().create(key, snapshot))


app = FastAPI(title="Big Doc Bot", version="4.0", description="Repository documentation conversations with durable checkpoints.")
app.include_router(router)


@app.get("/v1/health")
def health():
    return {"status": "ok", "profile": "documentation-conversations", "tools": "deterministic",
            "release": os.environ.get("VERCEL_GIT_COMMIT_SHA")}


@app.middleware("http")
async def response_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store" if request.url.path.startswith("/v1/") else "no-cache"
    revision = os.environ.get("VERCEL_GIT_COMMIT_SHA")
    if revision:
        response.headers["X-BigDoc-Release"] = revision
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Content-Type-Options"] = "nosniff"
    if request.url.path in ("/", "/conversations", "/recovery"):
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "frame-src https://portfolio-niraj-mohabeys-projects.vercel.app/demo-metrics.html; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        )
    return response


@app.get("/", include_in_schema=False)
@app.get("/conversations", include_in_schema=False)
def playground():
    return FileResponse(ROOT / "web/index.html")


@app.get("/recovery", include_in_schema=False)
def recovery_report():
    return FileResponse(ROOT / "web/recovery.html")


app.mount("/assets", StaticFiles(directory=ROOT / "web"), name="conversation-assets")
app.add_middleware(ConversationBodyLimit)
