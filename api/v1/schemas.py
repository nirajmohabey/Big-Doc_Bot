"""Request/response models for /v1 API."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from configs.settings import get_settings
from ingestion.scanner import MAX_FILES, github_source


class RepoSourceV1(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["local", "github"]
    repository: str | None = Field(None, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    url: str | None = Field(None, max_length=256)
    branch: str | None = Field(None, max_length=128)

    @model_validator(mode="after")
    def validate_source(self):
        settings = get_settings()
        if self.kind == "github":
            if self.repository is not None:
                raise ValueError("Select one source")
            github_source(self.url or "", self.branch or settings.default_branch)
        elif self.repository not in settings.local_repositories or self.url or self.branch:
            raise ValueError("Select a configured local repository")
        return self


class JobAnalyzeRequest(BaseModel):
    source: RepoSourceV1
    max_files: int = Field(default=MAX_FILES, ge=1, le=MAX_FILES)


class JobCreatedResponse(BaseModel):
    job_id: str
    status: Literal["pending"] = "pending"
    poll_url: str


class SummarizeV1Request(BaseModel):
    content: str = Field(..., min_length=1, max_length=16000)
    language: str | None = Field(None, max_length=64)
    path: str | None = Field(None, max_length=512)
    use_repository_index: bool = False
    repo_fingerprint: Optional[str] = Field(
        default=None, pattern=r"^(?:[0-9a-f]{16}_)?[0-9a-f]{24}$",
        description="Required when use_repository_index is true (from a completed analyze job)",
    )


class ErrorResponse(BaseModel):
    error: str
    detail: Optional[str] = None
