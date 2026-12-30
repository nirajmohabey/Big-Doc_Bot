"""Static analysis wrappers (pylint / eslint) for structured issues.

``num_issues`` is a count only when ``status`` is "checked". It is None when the
tool could not run, so a missing linter never looks like clean code.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile


def _checked(tool: str, issues: list[str]) -> dict:
    return {
        "tool": tool,
        "status": "checked",
        "num_issues": len(issues),
        "raw_output": "\n".join(issues),
    }


def _not_checked(tool: str, reason: str) -> dict:
    return {"tool": tool, "status": "not_checked", "num_issues": None, "raw_output": reason}


def _run(command: list[str], code: str, suffix: str, timeout: int) -> tuple[str, str]:
    """Run a linter on a temporary copy of the code and return its output."""
    with tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        path = tmp.name
    try:
        result = subprocess.run([*command, path], capture_output=True, text=True, timeout=timeout)
        return (result.stdout or "").strip(), (result.stderr or "").strip()
    finally:
        os.unlink(path)


def run_pylint_on_code(code: str, timeout: int = 30) -> dict:
    try:
        ast.parse(code)
    except (SyntaxError, ValueError) as e:
        line = getattr(e, "lineno", None)
        return _checked("pylint", [f"[AST Parse Error] {getattr(e, 'msg', e)} (line {line})"])

    command = [
        sys.executable,  # The same environment as this app, even when it is not on the path.
        "-m",
        "pylint",
        "--disable=all",
        "--enable=E,W",
        # The analyzed project's dependencies are not installed here.
        "--disable=import-error,no-name-in-module",
        "--score=n",
        "--output-format=json",
    ]
    try:
        stdout, stderr = _run(command, code, ".py", timeout)
        issues = json.loads(stdout)
        lines = [f"line {i['line']}: {i['message-id']} {i['message']} ({i['symbol']})" for i in issues]
    except (OSError, subprocess.SubprocessError) as e:
        return _not_checked("pylint", f"[Pylint Runtime Error] {e}")
    except (ValueError, KeyError, TypeError):
        return _not_checked("pylint", f"[Pylint Runtime Error] {stderr or 'unreadable output'}")
    return _checked("pylint", lines)


def run_eslint_on_code(code: str, timeout: int = 30, suffix: str = ".js") -> dict:
    try:
        stdout, stderr = _run(["eslint", "--format", "json"], code, suffix, timeout)
        messages = json.loads(stdout)[0]["messages"]
        lines = [f"line {m.get('line', 0)}: {m['message']} ({m.get('ruleId') or 'parser'})" for m in messages]
    except (OSError, subprocess.SubprocessError) as e:
        return _not_checked("eslint", f"[ESLint Runtime Error] {e}")
    except (ValueError, KeyError, IndexError, TypeError):
        return _not_checked("eslint", f"[ESLint Runtime Error] {stderr or 'unreadable output'}")
    # ESLint reports an ignored file, or TypeScript without its parser, as one message.
    if suffix != ".js" and any(m.get("fatal") or not m.get("ruleId") for m in messages):
        return _not_checked("eslint", "[ESLint] No TypeScript parser is configured")
    return _checked("eslint", lines)


def run_linter(code: str, language: str, timeout: int = 30) -> dict:
    if language == "python":
        return run_pylint_on_code(code, timeout=timeout)
    if language in ("javascript", "typescript", "tsx"):
        suffix = {"typescript": ".ts", "tsx": ".tsx"}.get(language, ".js")
        return run_eslint_on_code(code, timeout=timeout, suffix=suffix)
    return _not_checked("none", "No linter for language")
