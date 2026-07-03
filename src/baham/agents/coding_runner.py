"""Backward-compatible re-exports; use coding_agent module for the full implementation."""

from .coding_agent import (
    CodingAgent,
    CodingAgentResult,
    run_coding_agent,
    run_coding_benchmark,
    run_coding_task,
    run_coding_tasks_file,
)

__all__ = [
    "CodingAgent",
    "CodingAgentResult",
    "run_coding_agent",
    "run_coding_benchmark",
    "run_coding_task",
    "run_coding_tasks_file",
]
