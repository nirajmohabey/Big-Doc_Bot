import hashlib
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
            for li, ls in enumerate(line_starts):
                next_ls = line_starts[li + 1] if li + 1 < len(line_starts) else n
                if ls <= off < next_ls:
                    return li + 1
            return len(lines)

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


def iter_files_with_content(
    root: Path,
    extensions: tuple[str, ...],
) -> Iterator[tuple[str, str]]:
    """Yield (posix_relpath, utf-8 content) for text files under root."""
    root = root.resolve()
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in extensions:
            continue
        try:
            data = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        rel = path.relative_to(root).as_posix()
        yield rel, data
