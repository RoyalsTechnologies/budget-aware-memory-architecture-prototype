"""Paper-faithful baseline policies (docs/BASELINES_PAPER_FAITHFUL_SPEC.md).

A ``BaselinePolicy`` owns a baseline's memory and decides what its LLM sees.
The live agent loop calls the hooks below; nothing else in the harness is
architecture-specific for these baselines. Legacy configurations (``hiagent``,
``agentic_plan_caching``, ``fixed_rag``) do not use this module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..models import Architecture

if TYPE_CHECKING:
    from ..agents.base import AgentStepLog, RealMemoryAgent


@dataclass
class InternalAction:
    """An action the policy handles itself instead of calling a tool.

    ``observation`` is shown to the model as the action's result, exactly as a
    tool result would be (e.g. HiAgent's ``retrieve(subgoal_id)``).
    """

    action: str
    args: dict[str, Any]
    observation: str


class BaselinePolicy:
    """Hook interface. Defaults reproduce a plain ReAct agent with a full transcript."""

    def system_prompt_addendum(self) -> str:
        """Extra instructions appended to the shared system prompt."""
        return ""

    def step_context(
        self, agent: RealMemoryAgent, step: int, logs: list[AgentStepLog]
    ) -> tuple[str, list[str]]:
        """Memory text for this step's user turn, and the ids of what it contains."""
        return "", []

    def build_messages(
        self, agent: RealMemoryAgent, messages: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        """The context the LLM actually receives, built from the full history."""
        return messages

    def on_model_output(
        self, agent: RealMemoryAgent, step: int, action_obj: dict[str, Any]
    ) -> InternalAction | None:
        """Inspect the parsed model output; return an InternalAction to handle it here."""
        return None

    def on_observation(
        self,
        agent: RealMemoryAgent,
        step: int,
        action: str,
        args: dict[str, Any],
        observation: str,
        thought: str,
    ) -> None:
        """Record a tool (or internal) action and its observation."""

    def on_finish(self, agent: RealMemoryAgent, final_answer: str) -> None:
        """Called once when the episode ends with an explicit finish."""

    def on_scored(self, agent: RealMemoryAgent, success: bool) -> None:
        """Called after the episode is scored (APC caches only on success)."""

    def metadata(self) -> dict[str, Any]:
        """Per-episode facts worth logging (e.g. APC hit/miss, routing counts)."""
        return {}


def make_policy(architecture: Architecture, **kwargs: Any) -> BaselinePolicy | None:
    """Return the policy for a paper-faithful baseline, or None for any other architecture."""
    if architecture is Architecture.HIAGENT_PAPER:
        from .hiagent import HiAgentPolicy

        return HiAgentPolicy(**kwargs)
    if architecture is Architecture.APC_PAPER:
        from .apc import APCPolicy

        return APCPolicy(**kwargs)
    if architecture is Architecture.ADAPTIVE_RAG:
        from .adaptive_rag import AdaptiveRAGPolicy

        return AdaptiveRAGPolicy(**kwargs)
    if architecture is Architecture.BUDGETED_RETRIEVAL:
        from .adaptive_rag import BudgetedRetrievalPolicy

        return BudgetedRetrievalPolicy(**kwargs)
    return None
