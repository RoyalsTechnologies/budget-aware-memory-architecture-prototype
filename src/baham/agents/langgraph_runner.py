"""LangGraph orchestration for real LLM agents.

BA-HAM memory read/write stays in ``RealMemoryAgent``; this module only
controls the retrieve -> llm -> tool/finish -> write_memory loop.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from ..llm import parse_json_action
from .base import (
    AgentRunResult,
    AgentStepLog,
    completed_useful_work,
    resolve_final_answer,
)

if TYPE_CHECKING:
    from .base import RealMemoryAgent

OrchestratorName = Literal["langgraph", "legacy"]


class AgentGraphState(TypedDict):
    step: int
    messages: list[dict[str, str]]
    logs: list[AgentStepLog]
    final_answer: str
    done: bool
    retrieved_ids: list[str]
    pending_action: str
    pending_args: dict[str, Any]
    pending_thought: str
    pending_observation: str
    step_tokens: int
    latency_ms: float
    parse_retries: int


def _route_after_retrieve(state: AgentGraphState) -> str:
    return "stop" if state["done"] else "llm"


def _route_after_llm(state: AgentGraphState) -> str:
    if state["done"]:
        return "finish"
    action = state.get("pending_action", "")
    if action == "parse_error":
        if state.get("parse_retries", 0) >= 2:
            return "advance"
        return "retry"
    if action == "internal":
        # A paper-faithful baseline handled the action itself (e.g. HiAgent's
        # retrieve(subgoal_id)); it consumes a step like a tool call.
        return "advance"
    if action in ("blocked_finish", "horizon_tick"):
        # A refused finish ADVANCES the step (re-prompting at the next step with
        # the blocker message in history), mirroring the legacy loop's `continue`.
        # Routing it back to "retry" (same step, no increment) could spin
        # llm->llm until the graph recursion limit when a weak model never
        # satisfies the blocker -- the "stuck on a task" hang. Advancing bounds
        # the work to max_steps.
        return "advance"
    if action == "finish":
        return "finish"
    return "tool"


def _route_after_tool(state: AgentGraphState) -> str:
    return "continue" if not state["done"] else "finish"


def build_agent_graph(agent: RealMemoryAgent) -> Any:
    """Compile the LangGraph loop bound to a ``RealMemoryAgent`` instance."""

    def retrieve_node(state: AgentGraphState) -> dict[str, Any]:
        step = state["step"] + 1
        if step > agent.max_steps:
            return {"step": step, "done": True}
        if agent._baham_should_hard_stop(step):
            return {"step": step, "done": True}

        if agent.paper_policy is not None:
            mem_text, retrieved_ids = agent.paper_policy.step_context(
                agent, step, list(state["logs"])
            )
        else:
            mem_query = agent._memory_query(step)
            mem_text, retrieved_ids = agent._retrieve_context(mem_query, step=step)
        agent._current_logs = list(state["logs"])
        user_turn = agent._step_user_turn(step, mem_text)
        return {
            "step": step,
            "messages": state["messages"] + [{"role": "user", "content": user_turn}],
            "retrieved_ids": retrieved_ids,
            "done": False,
            "parse_retries": 0,
        }

    def llm_node(state: AgentGraphState) -> dict[str, Any]:
        if state["done"]:
            return {}

        result = agent._call_llm(state["messages"])
        content = result["content"]
        usage = result.get("usage") or {}
        user_turn = state["messages"][-1]["content"]
        step_tokens = agent._charge_tokens(user_turn + content, usage)
        messages = state["messages"] + [{"role": "assistant", "content": content}]

        try:
            action_obj = parse_json_action(content)
        except json.JSONDecodeError:
            observation = "Invalid JSON from model. Respond with valid JSON only."
            parse_retries = state.get("parse_retries", 0) + 1
            logs = list(state["logs"]) + [
                AgentStepLog(
                    state["step"],
                    "",
                    "parse_error",
                    {},
                    observation,
                    state["retrieved_ids"],
                    step_tokens,
                    result["latency_ms"],
                )
            ]
            return {
                "messages": messages
                + [{"role": "user", "content": f"System: {observation}"}],
                "logs": logs,
                "pending_action": "parse_error",
                "pending_args": {},
                "pending_thought": "",
                "pending_observation": observation,
                "step_tokens": step_tokens,
                "latency_ms": result["latency_ms"],
                "done": False,
                "parse_retries": parse_retries,
            }

        thought = str(action_obj.get("thought", ""))
        if agent.paper_policy is not None:
            internal = agent.paper_policy.on_model_output(
                agent, state["step"], action_obj
            )
            if internal is not None:
                agent.paper_policy.on_observation(
                    agent,
                    state["step"],
                    internal.action,
                    internal.args,
                    internal.observation,
                    thought,
                )
                logs = list(state["logs"]) + [
                    AgentStepLog(
                        state["step"],
                        thought,
                        internal.action,
                        internal.args,
                        internal.observation[:4000],
                        state["retrieved_ids"],
                        step_tokens,
                        result["latency_ms"],
                    )
                ]
                return {
                    "messages": messages
                    + [
                        {
                            "role": "user",
                            "content": f"Action `{internal.action}` result:\n"
                            f"{internal.observation}",
                        }
                    ],
                    "logs": logs,
                    "pending_action": "internal",
                    "pending_args": internal.args,
                    "pending_thought": thought,
                    "pending_observation": internal.observation,
                    "step_tokens": step_tokens,
                    "latency_ms": result["latency_ms"],
                    "done": False,
                    "parse_retries": 0,
                }
        action = str(action_obj.get("action", "")).strip()
        args = action_obj.get("args") or {}
        if not isinstance(args, dict):
            args = {}
        logs_so_far = list(state["logs"])
        action, args, steer_note = agent._steer_repeated_pair_call(
            action, args, logs_so_far
        )
        action, args, phase_note = agent._steer_stalled_phase_call(
            action, args, logs_so_far
        )
        agent._pair_steer_note = phase_note or steer_note
        if action != "finish" and agent._phase_checklist_complete(logs_so_far):
            action = "finish"
            action_obj = dict(action_obj)
            action_obj["final_answer"] = ""

        if action == "finish":
            if agent.strict_comparison:
                # Strict comparison: the model's own answer, nothing appended.
                draft = str(action_obj.get("final_answer", "") or "").strip()
            else:
                draft = resolve_final_answer(
                    str(action_obj.get("final_answer", "")),
                    thought,
                    list(state["logs"]),
                    memory_facts=agent._fact_index_facts(),
                )
            decision = agent._finish_blocker(state["step"], list(state["logs"]), draft)
            if decision:
                kind, message = decision
                logs = list(state["logs"]) + [
                    AgentStepLog(
                        state["step"],
                        thought,
                        "blocked_finish",
                        args,
                        message,
                        state["retrieved_ids"],
                        step_tokens,
                        result["latency_ms"],
                    )
                ]
                return {
                    "messages": messages
                    + [{"role": "user", "content": f"System: {message}"}],
                    "logs": logs,
                    "pending_action": kind,
                    "pending_args": args,
                    "pending_thought": thought,
                    "pending_observation": message,
                    "step_tokens": step_tokens,
                    "latency_ms": result["latency_ms"],
                    "done": False,
                    "parse_retries": 0,
                }
            final_answer = draft
            if agent._phase_checklist_complete(list(state["logs"])):
                upper = final_answer.upper()
                if "HOLD" in agent.goal and not any(
                    word in upper
                    for word in ("HOLD", "ADJUST", "REJECT", "BUY", "SELL")
                ):
                    final_answer = final_answer.rstrip() + "\nPortfolio decision: HOLD"
            logs = list(state["logs"]) + [
                AgentStepLog(
                    state["step"],
                    thought,
                    action,
                    args,
                    final_answer,
                    state["retrieved_ids"],
                    step_tokens,
                    result["latency_ms"],
                )
            ]
            agent._store_observation(
                state["step"], f"FINISH: {final_answer}", plan="finish"
            )
            if agent.paper_policy is not None:
                agent.paper_policy.on_finish(agent, final_answer)
            return {
                "messages": messages,
                "logs": logs,
                "final_answer": final_answer,
                "pending_action": "finish",
                "pending_args": args,
                "pending_thought": thought,
                "pending_observation": final_answer,
                "step_tokens": step_tokens,
                "latency_ms": result["latency_ms"],
                "done": True,
                "parse_retries": 0,
            }

        return {
            "messages": messages,
            "pending_action": action,
            "pending_args": args,
            "pending_thought": thought,
            "step_tokens": step_tokens,
            "latency_ms": result["latency_ms"],
            "done": False,
            "parse_retries": 0,
        }

    def tool_node(state: AgentGraphState) -> dict[str, Any]:
        action = state["pending_action"]
        args = state["pending_args"]
        signature = json.dumps({"action": action, "args": args}, sort_keys=True)
        prior_repeats = sum(
            1
            for log in state["logs"]
            if json.dumps({"action": log.action, "args": log.args}, sort_keys=True)
            == signature
        )
        if prior_repeats >= 1 and action not in {"run_command"}:
            steered, steered_args, phase_note = agent._steer_stalled_phase_call(
                action, args, list(state["logs"])
            )
            if phase_note and steered != action:
                action, args = steered, steered_args
                agent._pair_steer_note = phase_note
                prior_repeats = 0
        spec = agent.tools.get(action)
        if (
            prior_repeats >= 2
            and agent.harness_steering
            and action not in {"run_command"}
        ):
            observation = (
                f"Rejected repeated action {action} with the same args after "
                f"{prior_repeats} prior attempts. Call the next unfinished "
                "phase, or finish if every required phase is complete."
            )
        elif spec is None:
            observation = (
                f"Unknown tool '{action}'. Available: {', '.join(agent.tools)}"
            )
        else:
            try:
                observation = spec.fn(args)
            except Exception as e:
                observation = f"Tool error ({action}): {e}"
        note = getattr(agent, "_pair_steer_note", "")
        agent._pair_steer_note = ""
        if note:
            observation = f"{note}\n{observation}"

        logs = list(state["logs"]) + [
            AgentStepLog(
                state["step"],
                state["pending_thought"],
                action,
                args,
                observation[:4000],
                state["retrieved_ids"],
                state["step_tokens"],
                state["latency_ms"],
            )
        ]
        agent._store_observation(
            state["step"],
            agent._stored_tool_observation(action, args, observation),
            plan=state["pending_thought"] or action,
        )
        if agent.paper_policy is not None:
            agent.paper_policy.on_observation(
                agent,
                state["step"],
                action,
                args,
                observation[:4000],
                state["pending_thought"],
            )
        prompt_obs = agent._prompt_observation(action, observation)
        return {
            "logs": logs,
            "pending_observation": prompt_obs,
            "messages": state["messages"]
            + [
                {
                    "role": "user",
                    "content": f"Tool `{action}` result:\n{prompt_obs}",
                }
            ],
            "done": False,
            "parse_retries": 0,
        }

    graph = StateGraph(AgentGraphState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("llm", llm_node)
    graph.add_node("tool", tool_node)

    graph.add_edge(START, "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        _route_after_retrieve,
        {"llm": "llm", "stop": END},
    )
    graph.add_conditional_edges(
        "llm",
        _route_after_llm,
        {"retry": "llm", "tool": "tool", "finish": END, "advance": "retrieve"},
    )
    graph.add_conditional_edges(
        "tool",
        _route_after_tool,
        {"continue": "retrieve", "finish": END},
    )

    return graph.compile()


def run_langgraph_agent(agent: RealMemoryAgent, agent_type: str) -> AgentRunResult:
    """Execute a real agent through the LangGraph orchestration loop."""
    app = build_agent_graph(agent)
    initial_state: AgentGraphState = {
        "step": 0,
        "messages": agent._initial_messages(),
        "logs": [],
        "final_answer": "",
        "done": False,
        "retrieved_ids": [],
        "pending_action": "",
        "pending_args": {},
        "pending_thought": "",
        "pending_observation": "",
        "step_tokens": 0,
        "latency_ms": 0.0,
        "parse_retries": 0,
    }
    # Each agent step traverses up to ~3 nodes (retrieve -> llm -> tool) plus
    # parse retries, so the LangGraph recursion limit must scale with max_steps
    # or long-horizon runs would raise GraphRecursionError before finishing.
    recursion_limit = agent.max_steps * 4 + 10
    final_state = app.invoke(initial_state, {"recursion_limit": recursion_limit})
    logs = final_state.get("logs", [])
    final_answer = final_state.get("final_answer", "")
    # Mirror the legacy loop: a run that exhausted its step budget without an
    # explicit `finish` still counts as success when it did useful tool work.
    explicitly_finished = bool(final_answer)
    if agent.strict_comparison:
        # Strict comparison: a run that never finished has no answer and does
        # not succeed; nothing is salvaged from the logs. (An explicit finish
        # with an empty answer still counts as finished, scored on "".)
        finished = any(log.action == "finish" for log in logs)
        return AgentRunResult(
            agent_type=agent_type,
            goal=agent.goal,
            architecture=agent.architecture.value,
            budget_regime=agent.budget_regime.value,
            success=finished,
            final_answer=final_answer if finished else "",
            steps=len(logs),
            token_cost=agent.token_cost,
            run_id=agent.run_id,
            logs=logs,
        )
    if not explicitly_finished:
        final_answer = resolve_final_answer(
            "", "", logs, memory_facts=agent._fact_index_facts()
        )
    return AgentRunResult(
        agent_type=agent_type,
        goal=agent.goal,
        architecture=agent.architecture.value,
        budget_regime=agent.budget_regime.value,
        success=explicitly_finished or completed_useful_work(logs),
        final_answer=final_answer,
        steps=len(logs),
        token_cost=agent.token_cost,
        run_id=agent.run_id,
        logs=logs,
    )
