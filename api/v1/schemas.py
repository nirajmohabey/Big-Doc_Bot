"""Request/response models for /v1 API."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class RepoSourceV1(BaseModel):
    kind: Literal["local", "github"]
    path: Optional[str] = None
    url: Optional[str] = None
    branch: Optional[str] = None


class JobAnalyzeRequest(BaseModel):
    source: RepoSourceV1
    max_files: Optional[int] = Field(default=None, ge=1)


class JobCreatedResponse(BaseModel):
    job_id: str
    status: Literal["pending"] = "pending"
    poll_url: str


class SummarizeV1Request(BaseModel):
    content: str = Field(..., min_length=1)
    language: Optional[str] = None
    path: Optional[str] = None
    use_repository_index: bool = False
    repo_fingerprint: Optional[str] = Field(
        default=None,
        description="Required when use_repository_index is true (from a completed analyze job)",
    )


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
