"""Extract code from Jupyter notebooks."""

import json
from pathlib import Path


def notebook_to_code(path: Path) -> str:
    """Concatenate all code cell sources from an .ipynb file."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    try:
        nb = json.loads(raw)
    except json.JSONDecodeError:
        return ""
    cells = nb.get("cells") or []
    parts: list[str] = []
    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        src = cell.get("source", "")
        if isinstance(src, list):
            src = "".join(src)
        if src.strip():
            parts.append(src.strip())
    return "\n\n".join(parts)
