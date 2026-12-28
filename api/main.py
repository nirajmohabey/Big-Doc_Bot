"""
Code Intelligence Platform — production-oriented FastAPI entry.

Run: uvicorn api.main:app --host 0.0.0.0 --port 8000

All capabilities are under /v1 (stateless, multi-worker safe).
"""

from __future__ import annotations

import sys
from contextlib import asynccontextmanager
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from api.rate_limit import get_limiter
from api.v1.router import router as v1_router
from api.conversation_app import ROOT, ConversationBodyLimit, job_router, playground, recovery_report, router as conversation_router
from fastapi.staticfiles import StaticFiles
from configs.settings import get_settings


@asynccontextmanager
async def lifespan(_app: FastAPI):
    from infrastructure.json_logging import configure_logging

    configure_logging(json_logs=get_settings().log_json, level="INFO")
    yield


app = FastAPI(
    title="Code Intelligence Platform",
    version="3.1.0",
    description="RAG code intelligence — versioned API, async jobs, stateless retrieval",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.state.limiter = get_limiter()
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(get_settings().cors_origins),
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type", "X-Analysis-Key"],
)


app.include_router(v1_router, prefix="/v1")
app.include_router(conversation_router)
app.add_middleware(ConversationBodyLimit)
app.include_router(job_router)
app.add_api_route("/conversations", playground, methods=["GET"], include_in_schema=False)
app.add_api_route("/recovery", recovery_report, methods=["GET"], include_in_schema=False)
app.mount("/assets", StaticFiles(directory=ROOT / "web"), name="conversation-assets")


@app.get("/")
def root() -> dict:
    return {
        "service": "code-intelligence-platform",
        "version": "3.1.0",
        "api": "/v1/health",
        "conversations": "/conversations",
        "openapi": "/docs",
    }
