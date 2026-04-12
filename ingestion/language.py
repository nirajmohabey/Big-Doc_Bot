"""Language detection from extension and light heuristics."""

import re
from pathlib import Path

_EXT_LANG = {
    ".py": "python",
    ".js": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".ipynb": "python",
}


def language_for_path(path: str | Path) -> str:
    suf = Path(path).suffix.lower()
    return _EXT_LANG.get(suf, "unknown")


def refine_language(code: str, ext_lang: str) -> str:
    """Disambiguate notebook/mixed content using simple heuristics."""
    if ext_lang in ("python", "unknown") and code.strip():
        js_score = sum(
            1
            for p in (r"\bconst\b", r"\bfunction\b", r"=>", r"require\(")
            if re.search(p, code)
        )
        py_score = sum(
            1
            for p in (r"\bdef\b", r"\bimport\b", r"\bfrom\b", r":\s*$")
            if re.search(p, code, re.MULTILINE)
        )
        if js_score >= 3 and js_score > py_score:
            return "javascript"
        if py_score >= 1 or ext_lang == "python":
            return "python"
    return ext_lang if ext_lang != "unknown" else "text"
