from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .costing import count_tokens


class Tier(str, Enum):
    WORKING = "working"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    PLAN_CACHE = "plan_cache"
    ARCHIVE = "archive"


class Architecture(str, Enum):
    NO_MEMORY = "no_memory"
    FULL_CONTEXT = "full_context"
    FIXED_RAG = "fixed_rag"
    HYBRID_RAG = "hybrid_rag"
    SUMMARY_ONLY = "summary_only"
    HIAGENT = "hiagent"
    AGENTIC_PLAN_CACHING = "agentic_plan_caching"
    BAHAM = "baham"
    BAHAM_UTILITY = "baham_utility"
    BAHAM_HYBRID = "baham_hybrid"
    BAHAM_NO_SEMANTIC = "baham_no_semantic"
    BAHAM_NO_PLAN_CACHE = "baham_no_plan_cache"
    BAHAM_NO_ARCHIVE = "baham_no_archive"
    BAHAM_NO_CONTROLLER = "baham_no_controller"
    # Label-free configurations (docs/PREREG_LABEL_FREE_FIX.md); store protocol.
    BAHAM_LF = "baham_lf"
    FIXED_RAG_ATOMIC = "fixed_rag_atomic"
    # Paper-faithful baselines (docs/BASELINES_PAPER_FAITHFUL_SPEC.md); live
    # agent loop only. HIAGENT, AGENTIC_PLAN_CACHING and FIXED_RAG above are the
    # legacy configurations that produced the results reported to 2026-10-15.
    HIAGENT_PAPER = "hiagent_paper"
    APC_PAPER = "apc_paper"
    ADAPTIVE_RAG = "adaptive_rag"
    # Budgeted Retrieval as RAG (Lewis et al., 2020): top-k retrieval under the
    # regime's token cap on every step, context = query + retrieved documents.
    BUDGETED_RETRIEVAL = "budgeted_retrieval"

    @property
    def is_baham_family(self) -> bool:
        return self.value.startswith("baham")

    @property
    def is_paper_baseline(self) -> bool:
        return self in {
            Architecture.HIAGENT_PAPER,
            Architecture.APC_PAPER,
            Architecture.ADAPTIVE_RAG,
            Architecture.BUDGETED_RETRIEVAL,
        }

    @property
    def is_label_free(self) -> bool:
        return self in {Architecture.BAHAM_LF, Architecture.FIXED_RAG_ATOMIC}

    @property
    def uses_rl_controller(self) -> bool:
        """True when BA-HAM should prefer the learned controller (with fallback)."""
        return self is Architecture.BAHAM

    @property
    def uses_hybrid_retrieval(self) -> bool:
        # Default BA-HAM stays lexical for the primary thesis benchmark.
        # Use Architecture.BAHAM_HYBRID (or HiAgent) when comparing hybrid
        # relevance. Archive/index fixes address delayed-recall underperformance
        # without changing the lexical-vs-hybrid experimental factor.
        return self in {
            Architecture.HYBRID_RAG,
            Architecture.HIAGENT,
            Architecture.BAHAM_HYBRID,
        }

    @property
    def uses_semantic_memory(self) -> bool:
        return self.is_baham_family and self is not Architecture.BAHAM_NO_SEMANTIC

    @property
    def uses_plan_cache(self) -> bool:
        return self.is_baham_family and self is not Architecture.BAHAM_NO_PLAN_CACHE

    @property
    def uses_archive(self) -> bool:
        return self.is_baham_family and self is not Architecture.BAHAM_NO_ARCHIVE


class BudgetRegime(str, Enum):
    STRICT = "strict"
    BALANCED = "balanced"
    GENEROUS = "generous"


@dataclass(slots=True)
class MemoryItem:
    id: str
    tier: Tier
    content: str
    task_id: str
    step: int
    salience: float = 0.5
    trust: float = 1.0
    risk: float = 0.0
    stale: bool = False
    poisoned: bool = False
    source_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def token_cost(self) -> int:
        return count_tokens(self.content)


@dataclass(slots=True)
class TaskStep:
    need: str
    required_facts: list[str]
    distractors: list[str] = field(default_factory=list)
    observable_text: str = ""

    def observation(self) -> str:
        """Text visible to the simulated agent.

        `required_facts` remain hidden scoring labels; by default the benchmark
        exposes the same facts as unlabeled evidence text, not as answer keys.
        Task authors can provide `observable_text` when the surface form should
        differ from the scoring labels.
        """
        if self.observable_text:
            return self.observable_text
        evidence = ", ".join(self.required_facts)
        text = f"{self.need}. Evidence observed: {evidence}."
        if self.distractors:
            text += (
                " Additional noisy or conflicting observation: "
                + ", ".join(self.distractors)
                + "."
            )
        return text


@dataclass(slots=True)
class Task:
    id: str
    task_type: str
    horizon: str
    stress: str
    description: str
    steps: list[TaskStep]
    final_required: list[str]
    seed: int = 0
    variant_id: str = "base"
    final_query: str = ""

    def query_for_final(self) -> str:
        if self.final_query:
            return self.final_query
        final_need = self.steps[-1].need if self.steps else "final deliverable"
        return f"{self.description} {final_need}"

    @property
    def horizon_steps(self) -> int:
        return len(self.steps)

    @property
    def delayed_recall_gap(self) -> int:
        """Distance between the first required fact and final evaluation.

        This makes long-horizon pressure measurable instead of merely descriptive.
        """
        return max(0, len(self.steps) - 1)


@dataclass(slots=True)
class Budget:
    max_context_tokens: int
    max_retrievals_per_step: int
    max_archive_items: int
    relevance_threshold: float
    risk_threshold: float
    cost_weight: float
    latency_weight: float
    risk_weight: float
