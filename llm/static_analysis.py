"""Static analysis wrappers (pylint / eslint) for structured issues."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import ast


def run_pylint_on_code(code: str, timeout: int = 30) -> dict:
    try:
        ast.parse(code)
    except SyntaxError as e:
        return {
            "tool": "pylint",
            "num_issues": 1,
            "raw_output": f"[AST Parse Error] {e.msg} (line {e.lineno})",
        }

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp.flush()
        temp_path = tmp.name

    try:
        result = subprocess.run(
            ["pylint", temp_path, "--disable=all", "--enable=E,W", "--score=n", "--output-format=text"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        stdout = (result.stdout or "").strip()
        issues = [line for line in stdout.splitlines() if ": warning" in line or ": error" in line]
    except Exception as e:
        stdout = f"[Pylint Runtime Error] {e}"
        issues = []
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)

    return {"tool": "pylint", "num_issues": len(issues), "raw_output": stdout}


def run_eslint_on_code(code: str, timeout: int = 30) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tmp:
        tmp.write(code)
        tmp.flush()
        temp_path = tmp.name

    try:
        result = subprocess.run(
            ["eslint", temp_path, "--format", "json"],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        stdout = (result.stdout or "").strip()
        try:
            parsed = json.loads(stdout)
            issues = parsed[0].get("messages", []) if parsed else []
        except (json.JSONDecodeError, IndexError):
            issues = []
    except Exception as e:
        stdout = f"[ESLint Runtime Error] {e}"
        issues = []
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)

    return {"tool": "eslint", "num_issues": len(issues), "raw_output": stdout}


def run_linter(code: str, language: str, timeout: int = 30) -> dict:
    if language == "python":
        return run_pylint_on_code(code, timeout=timeout)
    if language in ("javascript", "typescript", "tsx"):
        return run_eslint_on_code(code, timeout=timeout)
    return {"tool": "none", "num_issues": 0, "raw_output": "No linter for language"}
