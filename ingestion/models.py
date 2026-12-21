from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CodeChunk:
    chunk_id: str
    relpath: str
    language: str
    start_line: int
    end_line: int
    content: str
    content_sha256: str
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class IngestionResult:
    root: Path
    branch: str
    source: str  # "local" | "github"
    chunks: list[CodeChunk]
    repo_fingerprint: str
    temp_clone_root: Path | None = None  # set when a temp Git clone was created
    commit_sha: str | None = None  # HEAD when root is a git checkout (optional)
    contents: dict[str, str] = field(default_factory=dict)  # Never re-open paths from a scan.
