"""Snapshot analyzed code so later turns never resolve a citation against a moving branch."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import TypedDict
from urllib.parse import quote, urlsplit
from uuid import UUID

from ingestion.chunker import chunk_text
from ingestion.models import CodeChunk, IngestionResult

FIXTURE_REVISION = "8e924362efb90b6b27321b8b4e7eaba044c37242"
FIXTURE_PREFIX = "evaluation/fixtures/golden_repo/"
FIXTURE_BLOBS = {
    "module_a.py": "0fb28e4f603365cc24f4f303655e8779963529a6",
    "module_b.py": "c9ee86746b77d9859abe9565ed515f0fdb0649e5",
}
MAX_SOURCE_BYTES = 256 * 1024
SOURCE_ARTIFACT = "conversation-sources.json"


class Passage(TypedDict):
    chunk_id: str
    relpath: str
    language: str
    start_line: int
    end_line: int
    excerpt: str


class Citation(Passage):
    revision: str
    source_url: str | None
    line_basis: str


class Snapshot(TypedDict):
    repository: str
    revision: str
    path_prefix: str
    fingerprint: str
    github: bool
    job_id: str | None
    passages: dict[str, Passage]


def _snapshot(chunks: list[CodeChunk], repository: str, commit: str | None = None,
              path_prefix: str = "", job_id: str | None = None) -> Snapshot:
    if not chunks or len(chunks) > 256:
        raise ValueError("A conversation can pin between 1 and 256 code chunks.")
    passages: dict[str, Passage] = {}
    for chunk in chunks:
        if len(chunk.content.encode("utf-8")) > 8192:
            raise ValueError("A conversation source passage cannot exceed 8 KiB.")
        passages[chunk.chunk_id] = {
            "chunk_id": chunk.chunk_id, "relpath": chunk.relpath, "language": chunk.language,
            "start_line": chunk.start_line, "end_line": chunk.end_line, "excerpt": chunk.content,
        }
    if len(passages) != len(chunks):
        raise ValueError("Duplicate chunk IDs in source snapshot.")
    payload = json.dumps(passages, sort_keys=True, ensure_ascii=False).encode()
    if len(payload) > MAX_SOURCE_BYTES:
        raise ValueError("This analysis exceeds the 256 KiB conversation source limit.")
    fingerprint = hashlib.sha256(payload).hexdigest()
    return {"repository": repository, "revision": commit or fingerprint, "path_prefix": path_prefix,
            "fingerprint": fingerprint, "github": commit is not None, "job_id": job_id,
            "passages": passages}


def fixture_snapshot() -> Snapshot:
    """The two existing evaluation files at their verified Git revision."""
    root = Path(__file__).resolve().parents[1] / FIXTURE_PREFIX
    chunks = []
    for filename, expected_blob in FIXTURE_BLOBS.items():
        text = (root / filename).read_text(encoding="utf-8")
        data = text.encode()
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if blob != expected_blob:
            raise ValueError(f"{filename} differs from its pinned Git revision.")
        chunks.extend(chunk_text(text, filename, "python", chunk_size=2000, overlap=200))
    return _snapshot(chunks, "nirajmohabey/Big-Doc_Bot", FIXTURE_REVISION, FIXTURE_PREFIX)


def snapshot_from_ingestion(ingestion: IngestionResult, *, url: str | None = None,
                            job_id: str | None = None) -> Snapshot:
    """Local working trees use content identity even when HEAD has uncommitted changes."""
    remote = urlsplit(url or "")
    name = remote.path.strip("/").removesuffix(".git")
    if (ingestion.source == "github" and remote.hostname == "github.com"
            and re.fullmatch(r"[\w.-]+/[\w.-]+", name)
            and re.fullmatch(r"[0-9a-f]{40}", ingestion.commit_sha or "")):
        return _snapshot(ingestion.chunks, name, ingestion.commit_sha, job_id=job_id)
    return _snapshot(ingestion.chunks, ingestion.root.name, job_id=job_id)


def save_analysis_snapshot(ingestion: IngestionResult, *, url: str | None, artifact_dir: Path) -> None:
    """A duplicate job delivery cannot replace an already published source artifact."""
    snapshot = snapshot_from_ingestion(ingestion, url=url, job_id=artifact_dir.name)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", delete=False, dir=artifact_dir) as out:
        temp = Path(out.name)
        try:
            json.dump(snapshot, out, ensure_ascii=False)
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            out.close()
            temp.unlink(missing_ok=True)
            raise
    try:
        if os.name == "nt":
            # Windows rename is atomic and refuses to replace an existing target.
            temp.rename(artifact_dir / SOURCE_ARTIFACT)
        else:
            os.link(temp, artifact_dir / SOURCE_ARTIFACT)
    except FileExistsError:
        pass
    finally:
        temp.unlink(missing_ok=True)


def analysis_job_snapshot(job_id: str, outputs_dir: Path) -> Snapshot:
    """Read only an existing completed job's server-owned immutable copy."""
    if str(UUID(job_id)) != job_id:
        raise ValueError("Use the canonical analysis job UUID.")
    root = Path(outputs_dir) / "jobs" / job_id
    status_file = root / "status.json"
    if not status_file.is_file():
        raise KeyError("Unknown analysis job")
    status = json.loads(status_file.read_text(encoding="utf-8"))
    if status["status"] != "completed":
        raise ValueError("The analysis job must complete before starting a conversation.")
    artifact = root / SOURCE_ARTIFACT
    if not artifact.is_file():
        raise ValueError("This job has no bounded source snapshot. Analyze a smaller repository again.")
    snapshot = json.loads(artifact.read_text(encoding="utf-8"))
    if snapshot["job_id"] != job_id:
        raise ValueError("The saved sources belong to a different job.")
    return snapshot


def cited_source(snapshot: Snapshot, chunk_id: str) -> Citation:
    passage = snapshot["passages"][chunk_id]
    notebook = passage["relpath"].endswith(".ipynb")
    source_url = None
    if snapshot["github"]:
        source_path = quote(snapshot["path_prefix"] + passage["relpath"], safe="/")
        source_url = f"https://github.com/{snapshot['repository']}/blob/{snapshot['revision']}/{source_path}"
        if not notebook:
            source_url += f"#L{passage['start_line']}-L{passage['end_line']}"
    return {**passage, "revision": snapshot["revision"], "source_url": source_url,
            "line_basis": "extracted notebook code" if notebook else "source file"}
