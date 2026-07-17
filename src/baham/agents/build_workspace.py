"""Isolated workspaces for long-horizon application-building agent tasks."""

from __future__ import annotations

import shutil
from pathlib import Path

from ..config import PROJECT_ROOT
from .coding import CodingTask

TEMPLATES_ROOT = PROJECT_ROOT / "data" / "build_templates"


def prepare_build_workspace(task: CodingTask, runs_dir: Path) -> Path:
    """Create a fresh workspace for one app-building task run."""
    workspace = (runs_dir / task.task_id).resolve()
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir(parents=True, exist_ok=True)

    template_name = task.build_template or "minimal_python"
    template_dir = TEMPLATES_ROOT / template_name
    if template_dir.is_dir():
        for item in template_dir.iterdir():
            dest = workspace / item.name
            if item.is_dir():
                shutil.copytree(item, dest)
            else:
                shutil.copy2(item, dest)
    return workspace


def scan_workspace_text(workspace: Path, *, max_files: int = 40) -> str:
    """Concatenate text from built files for scoring early-recall checks."""
    chunks: list[str] = []
    count = 0
    for path in sorted(workspace.rglob("*")):
        if count >= max_files:
            break
        if not path.is_file():
            continue
        if path.suffix not in {".py", ".md", ".txt", ".toml", ".json"}:
            continue
        try:
            chunks.append(path.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
        count += 1
    return "\n".join(chunks)
