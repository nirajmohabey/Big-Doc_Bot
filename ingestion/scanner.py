"""Repository ingestion: approved local paths and bounded GitHub branch archives."""

from __future__ import annotations

import hashlib
import re
import shutil
import stat
import subprocess
import time
import zipfile
from collections.abc import Iterable, Iterator
from io import BytesIO
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote


from configs.settings import Settings, get_settings
from ingestion.chunker import MAX_FILE_BYTES, MAX_TREE_ENTRIES, chunk_text, iter_files_with_content
from ingestion.language import language_for_path, refine_language
from ingestion.models import CodeChunk, IngestionResult
from ingestion.notebooks import notebook_to_code


MAX_FILES = 128
MAX_BYTES = 4 * 1024 * 1024
MAX_ARCHIVE = 16 * 1024 * 1024
MAX_CHUNKS = 4096


def _fingerprint_chunks(chunks: list[CodeChunk]) -> str:
    blob = "\n".join(f"{c.relpath}:{c.content_sha256}" for c in chunks).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:24]


def _chunks_for_file(relpath: str, content: str) -> list[CodeChunk]:
    path = Path(relpath)
    if path.suffix.lower() == ".ipynb":
        content = notebook_to_code(content)
    ext_lang = language_for_path(relpath)
    lang = refine_language(content, ext_lang)
    return chunk_text(content, relpath, lang)


def _collect_chunks(
    sources: Iterable[tuple[str, str]], settings: Settings, max_files: int | None,
) -> tuple[list[CodeChunk], dict[str, str]]:
    files = {}
    total = 0
    limit = MAX_FILES if max_files is None else max_files
    if not 1 <= limit <= MAX_FILES:
        raise ValueError(f"Select between 1 and {MAX_FILES} files")
    for relpath, content in sources:
        total += len(content.encode("utf-8"))
        if total > MAX_BYTES or len(relpath) > 512:
            raise ValueError("Source tree or path exceeds analysis limits")
        files[relpath] = content
        if len(files) == limit:
            break
    workers = min(settings.ingestion_file_workers, len(files), 32)
    if workers <= 1:
        chunks = [c for name, text in files.items() for c in _chunks_for_file(name, text)]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            chunks = [c for group in pool.map(_chunks_for_file, files, files.values()) for c in group]
    if len(chunks) > MAX_CHUNKS:
        raise ValueError("Too many source chunks")
    return chunks, files


def ingest_local_path(
    path: str | Path,
    branch: str | None = None,
    settings: Settings | None = None,
    max_files: int | None = None,
) -> IngestionResult:
    settings = settings or get_settings()
    root = Path(path).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Not a directory: {root}")

    br = branch or _detect_git_branch(root) or settings.default_branch
    chunks, contents = _collect_chunks(
        iter_files_with_content(root, settings.allowed_extensions), settings, max_files
    )
    fp = _fingerprint_chunks(chunks)
    return IngestionResult(
        root=root,
        branch=br,
        source="local",
        chunks=chunks,
        contents=contents,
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


def github_source(url: str, branch: str) -> tuple[str, str]:
    """Return the slug and ref, never a user-provided network location."""
    match = re.fullmatch(r"https://github\.com/([a-zA-Z0-9-]{1,39})/([a-zA-Z0-9_.-]{1,104})/?", url)
    if not match or match[2].removesuffix(".git") in ("", ".", ".."):
        raise ValueError("Use an HTTPS GitHub repository URL")
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*", branch) or ".." in branch or "." in branch.split("/"):
        raise ValueError("Invalid branch name")
    return f"{match[1]}/{match[2].removesuffix('.git')}", branch


def _download_archive(slug: str, branch: str) -> BytesIO:
    import requests

    url = f"https://codeload.github.com/{slug}/zip/refs/heads/{quote(branch)}"
    data = BytesIO()
    deadline = time.monotonic() + 60
    with requests.Session() as client:
        client.trust_env = False
        with client.get(url, timeout=(5, 10), stream=True, allow_redirects=False) as response:
            if response.status_code != 200:
                raise ValueError("Cannot download this public GitHub branch")
            for block in response.iter_content(64 * 1024):
                if data.tell() + len(block) > MAX_ARCHIVE or time.monotonic() > deadline:
                    raise ValueError("GitHub download exceeded its time or size limit")
                data.write(block)
    return data


def _archive_files(archive: zipfile.ZipFile, settings: Settings) -> Iterator[tuple[str, str]]:
    if len(archive.filelist) > MAX_TREE_ENTRIES:
        raise ValueError("Repository contains too many entries")
    for entry in sorted(archive.infolist(), key=lambda item: item.filename):
        mode = stat.S_IFMT(entry.external_attr >> 16)
        if entry.is_dir() or mode not in (0, stat.S_IFREG):
            continue
        _, _, rel = entry.filename.partition("/")
        if not rel or "\\" in rel or ":" in rel or any(p in ("", ".", "..") for p in rel.split("/")):
            continue
        if Path(rel).suffix.lower() not in settings.allowed_extensions:
            continue
        if entry.file_size > MAX_FILE_BYTES:
            raise ValueError("Source file exceeds 512 KiB")
        yield rel, archive.read(entry).decode("utf-8", errors="replace")


def ingest_github_url(
    url: str,
    branch: str | None = None,
    settings: Settings | None = None,
    max_files: int | None = None,
) -> IngestionResult:
    settings = settings or get_settings()
    slug, br = github_source(url, branch or settings.default_branch)
    # Stream a bounded snapshot. Never check out a tree or materialize remote links.
    with _download_archive(slug, br) as data, zipfile.ZipFile(data) as archive:
        chunks, contents = _collect_chunks(_archive_files(archive, settings), settings, max_files)
        commit = archive.comment.decode("ascii", errors="replace").strip()
    url_key = hashlib.sha256(f"{slug}:{br}".encode()).hexdigest()[:16]
    return IngestionResult(
        root=Path(slug), branch=br, source="github", chunks=chunks, contents=contents,
        repo_fingerprint=f"{url_key}_{_fingerprint_chunks(chunks)}",
        commit_sha=commit if re.fullmatch("[0-9a-f]{40}", commit) else None,
    )


def cleanup_temp_ingest(result: IngestionResult) -> None:
    if result.temp_clone_root is not None:
        shutil.rmtree(result.temp_clone_root, ignore_errors=True)
        result.temp_clone_root = None
