from __future__ import annotations

import fnmatch
import json
import shlex
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .base import ToolSpec

ALLOWED_COMMANDS = frozenset(
    {
        "python",
        "python3",
        "pip",
        "pip3",
        "pytest",
        "rg",
        "git",
        "npm",
        "npx",
        "node",
        "tsc",
        "vitest",
        # Full-stack application builds (Django backend, React frontend, Docker).
        "django-admin",
        "docker",
        "make",
    }
)

# run_command default/cap timeouts (seconds). Docker image builds and npm installs
# are far slower than unit tests, so allow a generous ceiling when the agent asks.
DEFAULT_COMMAND_TIMEOUT = 120
MAX_COMMAND_TIMEOUT = 1200


@dataclass(frozen=True)
class CodingTask:
    task_id: str
    goal: str
    success_checks: list[str]
    early_checks: list[str] | None = None
    verify_tests: bool = False
    max_steps: int = 80
    allow_write: bool = True
    build_template: str = "minimal_python"


def _resolve_path(workspace: Path, rel: str) -> Path:
    root = workspace.resolve()
    path = (root / rel).resolve()
    if path != root and root not in path.parents:
        raise ValueError("Path escapes workspace")
    return path


def load_coding_tasks(path: Path) -> list[CodingTask]:
    tasks: list[CodingTask] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("early_checks") is None:
            row["early_checks"] = []
        tasks.append(CodingTask(**row))
    return tasks


def coding_tools(workspace: Path, *, allow_write: bool = True) -> dict[str, ToolSpec]:
    ws = workspace.resolve()

    def read_file(args: dict[str, Any]) -> str:
        rel = str(args.get("path", ""))
        if not rel:
            return "path is required"
        path = _resolve_path(ws, rel)
        if not path.is_file():
            return f"File not found: {rel}"
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        start = max(1, int(args.get("start_line", 1)))
        end = int(args.get("end_line", len(lines) or 1))
        end = min(len(lines), end)
        if start > end:
            return f"Invalid line range: {start}-{end}"
        selected = lines[start - 1 : end]
        numbered = [f"{start + i:5d}| {line}" for i, line in enumerate(selected)]
        text = "\n".join(numbered)
        limit = int(args.get("max_chars", 12000))
        return text[:limit]

    def list_files(args: dict[str, Any]) -> str:
        rel = str(args.get("path", "."))
        path = _resolve_path(ws, rel)
        if not path.is_dir():
            return f"Not a directory: {rel}"
        entries = sorted(path.iterdir())[:300]
        rows = []
        for e in entries:
            kind = "d" if e.is_dir() else "f"
            try:
                display = str(e.relative_to(ws))
            except ValueError:
                display = e.name
            rows.append(f"{kind} {display}")
        return "\n".join(rows)

    def search_files(args: dict[str, Any]) -> str:
        pattern = str(args.get("pattern", "*"))
        rel = str(args.get("path", "."))
        root = _resolve_path(ws, rel)
        if not root.is_dir():
            return f"Not a directory: {rel}"
        matches: list[str] = []
        ignore_dirs = {
            ".git",
            "node_modules",
            ".venv",
            "venv",
            "__pycache__",
            "dist",
            "build",
        }

        def _walk(dir_path: Path):
            if len(matches) >= 100:
                return
            try:
                for p in sorted(dir_path.iterdir()):
                    if p.is_dir():
                        if p.name in ignore_dirs:
                            continue
                        _walk(p)
                    elif p.is_file():
                        if fnmatch.fnmatch(p.name, pattern):
                            matches.append(str(p.relative_to(ws)))
                        if len(matches) >= 100:
                            return
            except Exception:
                pass

        _walk(root)
        return "\n".join(matches) or "(no matches)"

    def grep(args: dict[str, Any]) -> str:
        pattern = str(args.get("pattern", ""))
        if not pattern:
            return "pattern is required"
        rel = str(args.get("path", "."))
        search_root = _resolve_path(ws, rel)
        cmd = ["rg", "-n", "--max-count", "30", pattern, str(search_root)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            out = (proc.stdout or proc.stderr or "").strip()
            return out[:8000] or "(no matches)"
        except FileNotFoundError:
            # Pure-Python fallback using re and rglob
            import re

            try:
                rx = re.compile(
                    pattern, re.IGNORECASE if args.get("ignore_case") else 0
                )
            except re.error as e:
                return f"Invalid regex pattern: {e}"

            matches = []
            count = 0
            ignore_dirs = {
                ".git",
                "node_modules",
                ".venv",
                "venv",
                "__pycache__",
                "dist",
                "build",
            }

            def _walk_grep(dir_path: Path):
                nonlocal count
                if count >= 30:
                    return
                try:
                    for p in sorted(dir_path.iterdir()):
                        if p.is_dir():
                            if p.name in ignore_dirs:
                                continue
                            _walk_grep(p)
                        elif p.is_file():
                            try:
                                content = p.read_text(
                                    encoding="utf-8", errors="replace"
                                )
                                for line_num, line in enumerate(
                                    content.splitlines(), 1
                                ):
                                    if rx.search(line):
                                        rel_path = p.relative_to(ws)
                                        matches.append(
                                            f"{rel_path}:{line_num}:{line.strip()}"
                                        )
                                        count += 1
                                        if count >= 30:
                                            return
                            except Exception:
                                pass
                except Exception:
                    pass

            _walk_grep(search_root)
            return "\n".join(matches)[:8000] or "(no matches)"

    def view_outline(args: dict[str, Any]) -> str:
        rel = str(args.get("path", ""))
        if not rel:
            return "path is required"
        path = _resolve_path(ws, rel)
        if not path.is_file():
            return f"File not found: {rel}"
        if not rel.endswith(".py"):
            return "Only Python (.py) files are supported for outline view"

        import ast

        try:
            content = path.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(content)
        except Exception as e:
            return f"Failed to parse Python file: {e}"

        outline = []

        class OutlineVisitor(ast.NodeVisitor):
            def __init__(self):
                self.indent = 0

            def visit_ClassDef(self, node: ast.ClassDef):
                outline.append(
                    f"{'  ' * self.indent}class {node.name} (lines {node.lineno}-{node.end_lineno if hasattr(node, 'end_lineno') else '?'})"
                )
                self.indent += 1
                self.generic_visit(node)
                self.indent -= 1

            def visit_FunctionDef(self, node: ast.FunctionDef):
                outline.append(
                    f"{'  ' * self.indent}def {node.name} (lines {node.lineno}-{node.end_lineno if hasattr(node, 'end_lineno') else '?'})"
                )

            def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
                outline.append(
                    f"{'  ' * self.indent}async def {node.name} (lines {node.lineno}-{node.end_lineno if hasattr(node, 'end_lineno') else '?'})"
                )

        visitor = OutlineVisitor()
        visitor.visit(tree)
        return "\n".join(outline) or "(no classes or functions found)"

    def edit_file(args: dict[str, Any]) -> str:
        if not allow_write:
            return "Write tools disabled. Re-run with --allow-write."
        rel = str(args.get("path", ""))
        old = str(args.get("old_string", ""))
        new = str(args.get("new_string", ""))
        if not rel or not old:
            return "path and old_string are required"
        path = _resolve_path(ws, rel)
        if not path.is_file():
            return f"File not found: {rel}"
        content = path.read_text(encoding="utf-8")
        if old not in content:
            return f"old_string not found in {rel}"
        count = content.count(old)
        if count > 1 and not args.get("replace_all"):
            return f"old_string appears {count} times; set replace_all=true or provide more context"
        if args.get("replace_all"):
            updated = content.replace(old, new)
        else:
            updated = content.replace(old, new, 1)
        path.write_text(updated, encoding="utf-8")
        return (
            f"Edited {rel} ({'all' if args.get('replace_all') else 'one'} occurrence)"
        )

    def write_file(args: dict[str, Any]) -> str:
        if not allow_write:
            return "Write tools disabled. Re-run with --allow-write."
        rel = str(args.get("path", ""))
        content = str(args.get("content", ""))
        if not rel:
            return "path is required"
        path = _resolve_path(ws, rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"Wrote {len(content)} chars to {rel}"

    def run_command(args: dict[str, Any]) -> str:
        command = str(args.get("command", "")).strip()
        if not command:
            return "command is required"
        try:
            parts = shlex.split(command)
        except ValueError as e:
            return f"Invalid command: {e}"
        if not parts or parts[0] not in ALLOWED_COMMANDS:
            return f"Command not allowed: {parts[0] if parts else '(empty)'}. Allowed: {', '.join(sorted(ALLOWED_COMMANDS))}"
        rel_cwd = str(args.get("cwd", "."))
        try:
            run_cwd = _resolve_path(ws, rel_cwd)
        except ValueError as e:
            return str(e)
        if not run_cwd.is_dir():
            return f"cwd is not a directory: {rel_cwd}"
        try:
            requested_timeout = int(args.get("timeout", DEFAULT_COMMAND_TIMEOUT))
        except (TypeError, ValueError):
            requested_timeout = DEFAULT_COMMAND_TIMEOUT
        timeout = max(1, min(requested_timeout, MAX_COMMAND_TIMEOUT))
        try:
            proc = subprocess.run(
                parts,
                cwd=run_cwd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return f"Command timed out after {timeout}s: {command}"
        except FileNotFoundError:
            return (
                f"Command not available in this environment: {parts[0]}. "
                "The tool is allowlisted but not installed here."
            )
        out = f"exit_code={proc.returncode}\n"
        out += (proc.stdout or "")[-4000:]
        out += (proc.stderr or "")[-2000:]
        return out[:8000]

    def run_tests(_args: dict[str, Any]) -> str:
        cmd = ["python3", "-m", "unittest", "discover", "-s", "tests", "-q"]
        proc = subprocess.run(cmd, cwd=ws, capture_output=True, text=True, timeout=180)
        summary = f"exit_code={proc.returncode}\n"
        summary += (proc.stdout or "")[-4000:]
        summary += (proc.stderr or "")[-2000:]
        return summary

    def git_status(_args: dict[str, Any]) -> str:
        proc = subprocess.run(
            ["git", "status", "--short"],
            cwd=ws,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return f"exit_code={proc.returncode}\n{(proc.stdout or proc.stderr or '').strip()}"[
            :4000
        ]

    tools: dict[str, ToolSpec] = {
        "read_file": ToolSpec(
            "read_file",
            "Read file with line numbers. Use start_line/end_line for partial reads.",
            {
                "path": "relative path",
                "start_line": "optional 1-based",
                "end_line": "optional",
                "max_chars": "optional int",
            },
            read_file,
        ),
        "list_files": ToolSpec(
            "list_files",
            "List directory entries.",
            {"path": "relative dir, default ."},
            list_files,
        ),
        "search_files": ToolSpec(
            "search_files",
            "Find files by glob pattern under a directory.",
            {"pattern": "e.g. *.py", "path": "relative dir"},
            search_files,
        ),
        "grep": ToolSpec(
            "grep",
            "Search file contents with ripgrep (or pure-Python fallback).",
            {
                "pattern": "text/regex",
                "path": "optional subdir",
                "ignore_case": "optional bool",
            },
            grep,
        ),
        "view_outline": ToolSpec(
            "view_outline",
            "Show a nested outline of classes and functions in a Python file with line numbers.",
            {"path": "relative path to a .py file"},
            view_outline,
        ),
        "run_command": ToolSpec(
            "run_command",
            "Run an allowlisted command in the workspace. Allowed: "
            + ", ".join(sorted(ALLOWED_COMMANDS))
            + ". Use for scaffolding (django-admin, npx), installing "
            "(pip, npm), testing (pytest, python3 -m pytest, npm test), and "
            "containerizing (docker build, docker compose up/config).",
            {
                "command": "e.g. python3 manage.py test  |  docker compose config",
                "cwd": "optional workspace-relative directory for the command",
                "timeout": f"optional seconds (default {DEFAULT_COMMAND_TIMEOUT}, max {MAX_COMMAND_TIMEOUT})",
            },
            run_command,
        ),
        "run_tests": ToolSpec(
            "run_tests", "Run project unit tests (unittest discover).", {}, run_tests
        ),
        "git_status": ToolSpec(
            "git_status", "Show git working tree status.", {}, git_status
        ),
    }
    if allow_write:
        tools["edit_file"] = ToolSpec(
            "edit_file",
            "Replace old_string with new_string in a file (exact match).",
            {
                "path": "relative path",
                "old_string": "exact text",
                "new_string": "replacement",
                "replace_all": "optional bool",
            },
            edit_file,
        )
        tools["write_file"] = ToolSpec(
            "write_file",
            "Write or overwrite a file.",
            {"path": "relative path", "content": "full file body"},
            write_file,
        )
    return tools


def default_coding_goals() -> list[str]:
    return [
        "Build a Python CLI todo app under app/ with argparse subcommands add, list, and done. Persist todos to todos.json and add tests/test_todo.py.",
        "Build app/calc.py with add, subtract, multiply, and divide functions plus tests/test_calc.py covering zero-division.",
        "Build app/notes.py with create_note, list_notes, and get_note backed by notes.json, plus tests/test_notes.py.",
    ]
