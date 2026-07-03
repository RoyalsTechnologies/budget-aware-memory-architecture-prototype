from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from time import perf_counter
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
    MAGMA = "magma"
    HIAGENT = "hiagent"
    AGENTIC_PLAN_CACHING = "agentic_plan_caching"
    BAHAM = "baham"
    BAHAM_HYBRID = "baham_hybrid"
    BAHAM_NO_SEMANTIC = "baham_no_semantic"
    BAHAM_NO_PLAN_CACHE = "baham_no_plan_cache"
    BAHAM_NO_ARCHIVE = "baham_no_archive"
    BAHAM_NO_CONTROLLER = "baham_no_controller"

    @property
    def is_baham_family(self) -> bool:
        return self.value.startswith("baham")

    @property
    def uses_hybrid_retrieval(self) -> bool:
        return self in {
            Architecture.HYBRID_RAG,
            Architecture.MAGMA,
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


@dataclass(slots=True)
class StepLog:
    task_id: str
    architecture: str
    budget_regime: str
    step: int
    retrieved_ids: list[str]
    retrieved_tokens: int
    useful_retrieved: int
    redundant_retrieved: int
    decision: str
    latency_ms: float
    output: str


@dataclass(slots=True)
class RunResult:
    task_id: str
    architecture: str
    budget_regime: str
    stress: str
    seed: int
    variant_id: str
    horizon_steps: int
    delayed_recall_gap: int
    delayed_recall_success: float
    success: float
    token_cost: int
    retrieval_calls: int
    latency_ms: float
    retrieval_precision: float
    useful_memory_ratio: float
    redundant_context_ratio: float
    plan_consistency: float
    robustness: float
    cost_normalized_success: float
    logs: list[StepLog]


class Timer:
    def __enter__(self):
        self.start = perf_counter()
        return self

    def __exit__(self, *_exc):
        self.ms = (perf_counter() - self.start) * 1000
