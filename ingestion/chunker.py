import hashlib
import os
import stat
from bisect import bisect_right
from collections.abc import Iterator
from pathlib import Path

from configs.settings import get_settings
from ingestion.models import CodeChunk


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def chunk_text(
    text: str,
    relpath: str,
    language: str,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> list[CodeChunk]:
    """
    Split source text into overlapping character windows with line metadata.
    """
    settings = get_settings()
    size = chunk_size if chunk_size is not None else settings.chunk_size_chars
    ov = overlap if overlap is not None else settings.chunk_overlap_chars
    if not text.strip():
        return []

    lines = text.splitlines()
    if not lines:
        return []

    # Map char offset -> line number (1-based)
    line_starts: list[int] = []
    pos = 0
    for i, line in enumerate(lines):
        line_starts.append(pos)
        pos += len(line) + 1  # newline

    chunks: list[CodeChunk] = []
    start_char = 0
    n = len(text)
    while start_char < n:
        end_char = min(start_char + size, n)
        piece = text[start_char:end_char]

        def line_for_offset(off: int) -> int:
            return bisect_right(line_starts, off)

        sl = line_for_offset(start_char)
        el = line_for_offset(max(end_char - 1, start_char))

        # Stable id so embedding disk cache hits across runs (fingerprint uses chunk_id)
        cid = f"{relpath}:{start_char}-{end_char}:{_sha256(piece)[:12]}"
        chunks.append(
            CodeChunk(
                chunk_id=cid,
                relpath=relpath,
                language=language,
                start_line=sl,
                end_line=el,
                content=piece.strip(),
                content_sha256=_sha256(piece),
            )
        )
        if end_char >= n:
            break
        next_start = end_char - ov
        if next_start <= start_char:
            next_start = end_char
        start_char = next_start

    return [c for c in chunks if c.content]


MAX_FILE_BYTES = 512 * 1024
MAX_TREE_ENTRIES = 20_000


def iter_files_with_content(
    root: Path,
    extensions: tuple[str, ...],
) -> Iterator[tuple[str, str]]:
    """Read regular files once. Never traverse links or Windows junctions."""
    root = root.resolve(strict=True)
    seen = 0
    for folder, dirs, files in os.walk(root, followlinks=False):
        seen += len(dirs) + len(files)
        if seen > MAX_TREE_ENTRIES:
            raise ValueError("Repository contains too many entries")
        directory = Path(folder)
        dirs[:] = sorted(name for name in dirs if name != ".git"
                         and (directory / name).resolve() == directory / name)
        for name in sorted(files):
            path = directory / name
            if path.suffix.lower() not in extensions:
                continue
            try:
                if not stat.S_ISREG(path.lstat().st_mode) or path.resolve(strict=True) != path:
                    continue
                flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
                with os.fdopen(os.open(path, flags), "rb") as source:
                    if not stat.S_ISREG(os.fstat(source.fileno()).st_mode):
                        continue
                    raw = source.read(MAX_FILE_BYTES + 1)
            except OSError:
                continue
            if len(raw) > MAX_FILE_BYTES:
                raise ValueError("Source file exceeds 512 KiB")
            yield path.relative_to(root).as_posix(), raw.decode("utf-8", errors="replace")
