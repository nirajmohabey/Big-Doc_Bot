"""Repository ingestion: local paths and shallow Git clones with branch selection."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

from configs.settings import Settings, get_settings
from ingestion.chunker import chunk_text, iter_files_with_content
from ingestion.language import language_for_path, refine_language
from ingestion.models import CodeChunk, IngestionResult
from ingestion.notebooks import notebook_to_code


def _fingerprint_local(root: Path, extensions: tuple[str, ...]) -> str:
    parts: list[str] = []
    root = root.resolve()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in extensions:
            continue
        try:
            st = path.stat()
            rel = path.relative_to(root).as_posix()
            parts.append(f"{rel}:{st.st_size}:{int(st.st_mtime)}")
        except OSError:
            continue
    blob = "\n".join(parts).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:24]


def _fingerprint_chunks(chunks: list[CodeChunk]) -> str:
    blob = "\n".join(f"{c.relpath}:{c.content_sha256}" for c in chunks).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:24]


def _chunks_for_file(relpath: str, content: str, root: Path, settings: Settings) -> list[CodeChunk]:
    path = root / relpath
    if path.suffix.lower() == ".ipynb":
        content = notebook_to_code(path)
    ext_lang = language_for_path(relpath)
    lang = refine_language(content, ext_lang)
    return chunk_text(content, relpath, lang)


def _collect_chunks_from_root(root: Path, settings: Settings) -> list[CodeChunk]:
    exts = settings.allowed_extensions
    files = list(iter_files_with_content(root, exts))
    w = settings.ingestion_file_workers

    if w <= 1 or len(files) <= 1:
        chunks: list[CodeChunk] = []
        for relpath, content in files:
            chunks.extend(_chunks_for_file(relpath, content, root, settings))
        return chunks

    workers = min(w, len(files), 32)

    def _one(item: tuple[str, str]) -> list[CodeChunk]:
        return _chunks_for_file(item[0], item[1], root, settings)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        lists = list(pool.map(_one, files))
    merged: list[CodeChunk] = []
    for lst in lists:
        merged.extend(lst)
    merged.sort(key=lambda c: (c.relpath, c.start_line))
    return merged


def ingest_local_path(
    path: str | Path,
    branch: str | None = None,
    settings: Settings | None = None,
) -> IngestionResult:
    settings = settings or get_settings()
    root = Path(path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Not a directory: {root}")

    br = branch or _detect_git_branch(root) or settings.default_branch
    chunks = _collect_chunks_from_root(root, settings)
    fp = _fingerprint_local(root, settings.allowed_extensions)
    return IngestionResult(
        root=root,
        branch=br,
        source="local",
        chunks=chunks,
        repo_fingerprint=fp,
        commit_sha=_git_head_sha(root),
    )


def _git_head_sha(root: Path) -> str | None:
    """Return full SHA for HEAD if `root` is a git working tree."""
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return None


def _detect_git_branch(root: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return None


def ingest_github_url(
    url: str,
    branch: str | None = None,
    settings: Settings | None = None,
) -> IngestionResult:
    settings = settings or get_settings()
    parsed = urlparse(url.strip())
    if "github.com" not in (parsed.netloc or ""):
        raise ValueError("URL must be a github.com repository")

    path_parts = [p for p in parsed.path.strip("/").split("/") if p]
    if len(path_parts) < 2:
        raise ValueError("Invalid GitHub URL")

    br = branch or settings.default_branch
    tmp = Path(tempfile.mkdtemp(prefix="code_intel_repo_"))
    try:
        subprocess.run(
            [
                "git",
                "clone",
                "--depth",
                "1",
                "-b",
                br,
                url.strip(),
                str(tmp / "repo"),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except subprocess.CalledProcessError as e:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError(
            f"git clone failed (branch '{br}' may not exist): {e.stderr or e}"
        ) from e
    except FileNotFoundError as e:
        shutil.rmtree(tmp, ignore_errors=True)
        raise RuntimeError("git executable not found; install Git and ensure it is on PATH") from e

    repo_root = tmp / "repo"
    chunks = _collect_chunks_from_root(repo_root, settings)
    url_key = hashlib.sha256(f"{url.strip()}:{br}".encode()).hexdigest()[:16]
    fp = f"{url_key}_{_fingerprint_chunks(chunks)}"
    return IngestionResult(
        root=repo_root,
        branch=br,
        source="github",
        chunks=chunks,
        repo_fingerprint=fp,
        temp_clone_root=tmp,
        commit_sha=_git_head_sha(repo_root),
    )


def cleanup_temp_ingest(result: IngestionResult) -> None:
    if result.temp_clone_root is not None:
        shutil.rmtree(result.temp_clone_root, ignore_errors=True)
        result.temp_clone_root = None
