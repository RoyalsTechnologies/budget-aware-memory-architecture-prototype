from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..costing import count_tokens
from ..llm import call_chat, parse_json_action
from ..models import Architecture, BudgetRegime, Task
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
    logs: list[AgentStepLog] = field(default_factory=list)


SYSTEM_PROMPT = """You are a tool-using agent with hierarchical memory retrieval.

Respond with ONLY valid JSON:
{
  "thought": "brief reasoning",
  "action": "<tool_name|finish>",
  "args": {},
  "final_answer": "required when action is finish"
}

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
        self.memory = MemoryStore()
        self.token_cost = 0
        self._sim = SimulatedAgent(self.architecture, self.budget_regime, self.budget)
        self._sim.memory = self.memory

    def _tool_catalog(self) -> str:
        lines = []
        for spec in self.tools.values():
            params = ", ".join(f"{k}: {spec.parameters[k]}" for k in spec.parameters)
            lines.append(f"- {spec.name}({params}): {spec.description}")
        return "\n".join(lines)

    def _retrieve_context(self, query: str) -> tuple[str, list[str]]:
        items = self._sim._retrieve(query)
        text = "\n".join(f"[{i.tier.value}] {i.content}" for i in items)
        return text, [i.id for i in items]

    def _store_observation(self, step: int, observation: str) -> None:
        task = Task(
            id=self.goal[:40].replace(" ", "_"),
            task_type="real_agent",
            horizon="long",
            stress="clean",
            description=self.goal,
            steps=[],
            final_required=[],
        )
        self._sim._write_memory(task, step, observation, plan=self.goal)

    def run(self, agent_type: str) -> AgentRunResult:
        logs: list[AgentStepLog] = []
        messages: list[dict[str, str]] = [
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
                final_answer = str(action_obj.get("final_answer", thought))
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
                self._store_observation(step, f"FINISH: {final_answer}")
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
            )
            messages.append(
                {
                    "role": "user",
                    "content": f"Tool `{action}` result:\n{observation[:4000]}",
                }
            )

        success = bool(final_answer)
        return AgentRunResult(
            agent_type=agent_type,
            goal=self.goal,
            architecture=self.architecture.value,
            budget_regime=self.budget_regime.value,
            success=success,
            final_answer=final_answer,
            steps=len(logs),
            token_cost=self.token_cost,
            logs=logs,
        )
