"""Extract code from Jupyter notebooks."""

import json


def notebook_to_code(raw: str) -> str:
    """Concatenate all code cell sources from an .ipynb file."""
    try:
        nb = json.loads(raw)
    except (ValueError, RecursionError):
        return ""
    if not isinstance(nb, dict) or not isinstance(nb.get("cells"), list):
        return ""
    cells = nb["cells"]
    parts: list[str] = []
    for cell in cells:
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        src = cell.get("source", "")
        if isinstance(src, list) and all(isinstance(part, str) for part in src):
            src = "".join(src)
        if isinstance(src, str) and src.strip():
            parts.append(src.strip())
    return "\n\n".join(parts)
