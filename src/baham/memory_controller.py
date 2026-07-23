"""Framework-agnostic memory-control seam for BA-HAM.

This module defines the single interface an agent loop needs in order to use a
memory policy. It exists to protect the research contribution: the budget-aware
hierarchical memory *controller* is the novelty, while the agent orchestration
loop (LangGraph, a legacy linear loop, or any future framework) is replaceable
plumbing.

Design rule enforced across the codebase:

- The memory-control layer (``memory_controller``, ``memory``, ``agent``,
  ``models``, ``retrieval``, ``scoring``, ``budgets``, ``comparators``,
  ``costing``) MUST depend only on BA-HAM domain types and the standard library.
- It MUST NOT import LangGraph, LangChain, or any other orchestration framework.

Keeping this seam narrow means ``MemoryStore`` and its budget-aware policy can be
lifted into any agent framework unchanged, and results can be attributed to the
memory policy rather than to a particular orchestrator.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from .models import Architecture, MemoryItem, Task

# Orchestration frameworks that must never leak into the memory-control layer.
# The enforcement test scans the layer's source for these import roots.
FORBIDDEN_FRAMEWORK_IMPORTS: frozenset[str] = frozenset({"langgraph", "langchain"})

# Modules that form the framework-agnostic memory-control layer. Their source is
# scanned by the enforcement test to guarantee no framework dependency leaks in.
MEMORY_CONTROL_LAYER: tuple[str, ...] = (
    "baham.memory_controller",
    "baham.memory",
    "baham.agent",
    "baham.models",
    "baham.retrieval",
    "baham.scoring",
    "baham.budgets",
    "baham.comparators",
    "baham.costing",
    "baham.rl",
    "baham.rl.actions",
    "baham.rl.state",
    "baham.rl.policy",
    "baham.rl.apply",
    "baham.rl.controller",
)


@runtime_checkable
class MemoryController(Protocol):
    """The seam between an agent loop and a memory policy.

    Any orchestrator drives an agent through exactly two memory operations per
    step:

    1. ``retrieve(query)`` -- select the budgeted context to expose to the model.
    2. ``write(task, step, observation, plan)`` -- commit the step's observation
       into tiered memory under the active budget policy.

    Implementations (e.g. :class:`baham.agent.SimulatedAgent`) hold the tiered
    :class:`baham.memory.MemoryStore` and apply the architecture-specific
    retrieval/write policy. They must depend only on BA-HAM domain types so the
    controller stays portable across agent frameworks.
    """

    architecture: Architecture

    def retrieve(self, query: str) -> list[MemoryItem]:
        """Return the budgeted set of memory items relevant to ``query``."""
        ...

    def write(self, task: Task, step: int, observation: str, plan: str) -> None:
        """Commit a step observation into tiered memory under budget policy."""
        ...
