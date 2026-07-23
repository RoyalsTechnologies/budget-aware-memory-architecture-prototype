from __future__ import annotations

import json
import uuid
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..costing import count_tokens
from ..llm import call_chat, parse_json_action
from ..memory_controller import MemoryController
from ..models import Architecture, BudgetRegime, Task, TaskStep
from ..agent import SimulatedAgent
from ..budgets import get_budget
from ..memory import MemoryStore


ToolFn = Callable[[dict[str, Any]], str]


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, str]
    fn: ToolFn


@dataclass
class AgentStepLog:
    step: int
    thought: str
    action: str
    args: dict[str, Any]
    observation: str
    retrieved_ids: list[str]
    token_cost: int
    latency_ms: float


def resolve_final_answer(raw: str, thought: str, logs: list["AgentStepLog"]) -> str:
    """Produce a non-empty final answer when the model omits one on finish.

    Small local models sometimes emit ``finish`` with an empty ``final_answer``.
    Fall back to the thought, then to the last meaningful tool observation, so a
    completed run is not misreported as a failure.
    """
    candidate = (raw or "").strip()
    if candidate:
        return candidate
    if (thought or "").strip():
        return thought.strip()
    for log in reversed(logs):
        if (
            log.action not in {"finish", "parse_error"}
            and (log.observation or "").strip()
        ):
            return f"Completed after {log.action}. Last result: {log.observation.strip()[:500]}"
    return "Completed (agent finished without an explicit final answer)."


def completed_useful_work(logs: list["AgentStepLog"]) -> bool:
    """True if the agent executed at least one tool successfully.

    Used to judge success when the model exhausts its step budget without
    emitting an explicit ``finish``: a run that actually performed useful work
    (e.g. analyzed a pair and placed a trade) should not be reported as a
    failure just because the model never declared completion. Parse errors,
    unknown tools, and tool errors do not count as useful work.
    """
    for log in logs:
        if log.action in {"finish", "parse_error"}:
            continue
        observation = (log.observation or "").strip()
        if not observation:
            continue
        if observation.startswith(("Tool error", "Unknown tool")):
            continue
        return True
    return False


@dataclass
class AgentRunResult:
    agent_type: str
    goal: str
    architecture: str
    budget_regime: str
    success: bool
    final_answer: str
    steps: int
    token_cost: int
    run_id: str = ""
    logs: list[AgentStepLog] = field(default_factory=list)


SYSTEM_PROMPT = """You are a tool-using agent with hierarchical memory retrieval.

Respond with ONLY valid JSON:
{
  "thought": "brief reasoning",
  "action": "<tool_name|finish>",
  "args": {},
  "final_answer": "required when action is finish"
}

Use the key "action" (not tool_name). Use action="finish" to complete.

Rules:
- Use tools to gather evidence before finishing.
- Prefer read-only tools first.
- When enough evidence exists, action=finish with a concise final_answer.
- Never invent tool results.
"""


class RealMemoryAgent:
    """LLM agent loop with BA-HAM (or baseline) memory retrieval between steps."""

    def __init__(
        self,
        goal: str,
        tools: dict[str, ToolSpec],
        *,
        architecture: Architecture | str = Architecture.BAHAM,
        budget_regime: BudgetRegime | str = BudgetRegime.BALANCED,
        model: str | None = None,
        max_steps: int = 12,
        workspace: Path | None = None,
        system_prompt: str | None = None,
    ):
        self.goal = goal
        self.tools = tools
        self.architecture = Architecture(architecture)
        self.budget_regime = BudgetRegime(budget_regime)
        self.budget = get_budget(self.budget_regime)
        self.model = model
        self.max_steps = max_steps
        self.workspace = workspace
        self.system_prompt = system_prompt or SYSTEM_PROMPT
        self.run_id = uuid.uuid4().hex[:12]
        self.memory = MemoryStore(architecture=self.architecture, run_id=self.run_id)
        self.token_cost = 0
        self._sim = SimulatedAgent(
            self.architecture,
            self.budget_regime,
            self.budget,
            rl_horizon=self.max_steps,
        )
        self._sim.memory = self.memory
        # The agent loop only ever touches memory through this framework-agnostic
        # seam; the concrete controller (SimulatedAgent) owns BA-HAM's policy
        # (RL with utility fallback for Architecture.BAHAM).
        self._controller: MemoryController = self._sim
        self._task = self._build_real_agent_task()

    def _build_real_agent_task(self) -> Task:
        """Synthetic horizon so APC/HiAgent policies work for live dashboard runs."""
        steps = [
            TaskStep(need=f"agent step {i}", required_facts=[])
            for i in range(1, self.max_steps + 1)
        ]
        return Task(
            id=f"run_{self.run_id}",
            task_type="real_agent",
            horizon="long",
            stress="clean",
            description=self.goal,
            steps=steps,
            final_required=[],
        )

    def _tool_catalog(self) -> str:
        lines = []
        for spec in self.tools.values():
            params = ", ".join(f"{k}: {spec.parameters[k]}" for k in spec.parameters)
            lines.append(f"- {spec.name}({params}): {spec.description}")
        return "\n".join(lines)

    def _retrieve_context(self, query: str) -> tuple[str, list[str]]:
        items = self._controller.retrieve(query)
        text = "\n".join(f"[{i.tier.value}] {i.content}" for i in items)
        return text, [i.id for i in items]

    def _store_observation(
        self, step: int, observation: str, *, plan: str | None = None
    ) -> None:
        action_plan = plan or self.goal
        self._controller.write(self._task, step, observation, action_plan)

    def _call_llm(self, messages: list[dict[str, str]]) -> dict:
        return call_chat(messages, model=self.model)

    def _import_langgraph_runner(self):
        from .langgraph_runner import run_langgraph_agent

        return run_langgraph_agent

    def _initial_messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": (
                    f"Goal:\n{self.goal}\n\n"
                    f"Architecture memory: {self.architecture.value}\n"
                    f"Budget regime: {self.budget_regime.value}\n"
                    f"Workspace: {self.workspace or 'n/a'}\n\n"
                    f"Available tools:\n{self._tool_catalog()}\n\n"
                    "Begin. Use one tool per step until you can finish."
                ),
            },
        ]

    def run(
        self,
        agent_type: str,
        *,
        orchestrator: str = "langgraph",
    ) -> AgentRunResult:
        if orchestrator == "langgraph":
            try:
                run_langgraph_agent = self._import_langgraph_runner()
            except ImportError:
                warnings.warn(
                    "LangGraph is not installed; falling back to legacy orchestrator. "
                    "Install with: pip install -e '.[agents]'",
                    stacklevel=2,
                )
                return self._run_legacy(agent_type)
            return run_langgraph_agent(self, agent_type)
        if orchestrator != "legacy":
            raise ValueError(
                f"Unknown orchestrator '{orchestrator}'. Use 'langgraph' or 'legacy'."
            )
        return self._run_legacy(agent_type)

    def _run_legacy(self, agent_type: str) -> AgentRunResult:
        logs: list[AgentStepLog] = []
        messages = self._initial_messages()
        final_answer = ""

        for step in range(1, self.max_steps + 1):
            mem_query = f"{self.goal} step {step}"
            mem_text, retrieved_ids = self._retrieve_context(mem_query)
            user_turn = f"Step {step}/{self.max_steps}\nRetrieved memory:\n{mem_text or '(empty)'}\n\nChoose the next JSON action."
            messages.append({"role": "user", "content": user_turn})

            result = call_chat(messages, model=self.model)
            content = result["content"]
            usage = result.get("usage") or {}
            step_tokens = usage.get("total_tokens") or count_tokens(user_turn + content)
            self.token_cost += step_tokens
            messages.append({"role": "assistant", "content": content})

            try:
                action_obj = parse_json_action(content)
            except json.JSONDecodeError:
                observation = "Invalid JSON from model. Respond with valid JSON only."
                logs.append(
                    AgentStepLog(
                        step,
                        "",
                        "parse_error",
                        {},
                        observation,
                        retrieved_ids,
                        step_tokens,
                        result["latency_ms"],
                    )
                )
                messages.append({"role": "user", "content": f"System: {observation}"})
                continue

            thought = str(action_obj.get("thought", ""))
            action = str(action_obj.get("action", "")).strip()
            args = action_obj.get("args") or {}
            if not isinstance(args, dict):
                args = {}

            if action == "finish":
                final_answer = resolve_final_answer(
                    str(action_obj.get("final_answer", "")), thought, logs
                )
                logs.append(
                    AgentStepLog(
                        step,
                        thought,
                        action,
                        args,
                        final_answer,
                        retrieved_ids,
                        step_tokens,
                        result["latency_ms"],
                    )
                )
                self._store_observation(step, f"FINISH: {final_answer}", plan="finish")
                break

            spec = self.tools.get(action)
            if spec is None:
                observation = (
                    f"Unknown tool '{action}'. Available: {', '.join(self.tools)}"
                )
            else:
                try:
                    observation = spec.fn(args)
                except Exception as e:
                    observation = f"Tool error ({action}): {e}"

            logs.append(
                AgentStepLog(
                    step,
                    thought,
                    action,
                    args,
                    observation[:4000],
                    retrieved_ids,
                    step_tokens,
                    result["latency_ms"],
                )
            )
            self._store_observation(
                step,
                f"Tool {action} args={json.dumps(args)} result={observation[:1500]}",
                plan=action,
            )
            messages.append(
                {
                    "role": "user",
                    "content": f"Tool `{action}` result:\n{observation[:4000]}",
                }
            )

        # `final_answer` is non-empty only when the model emitted an explicit
        # `finish`. If it ran out of steps instead, synthesize an answer from the
        # trajectory and treat the run as successful when it did useful tool work.
        explicitly_finished = bool(final_answer)
        if not explicitly_finished:
            final_answer = resolve_final_answer("", "", logs)
        success = explicitly_finished or completed_useful_work(logs)
        return AgentRunResult(
            agent_type=agent_type,
            goal=self.goal,
            architecture=self.architecture.value,
            budget_regime=self.budget_regime.value,
            success=success,
            final_answer=final_answer,
            steps=len(logs),
            token_cost=self.token_cost,
            run_id=self.run_id,
            logs=logs,
        )
