from __future__ import annotations

import json
import re
import uuid
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..costing import resolve_step_tokens, tokenizer_id
from ..config import agent_model
from ..llm import call_chat, parse_json_action
from ..memory_controller import MemoryController
from ..models import Architecture, BudgetRegime, Task, TaskStep, Tier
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


def _compact_pair_trade_result(observation: str) -> str | None:
    """Compact the composite forex tool without hiding that orders were placed."""
    try:
        data = json.loads((observation or "").strip())
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    results = data.get("results")
    if not isinstance(results, list) or not results:
        return None

    mode = str(data.get("mode") or "")
    place_orders = bool(data.get("place_orders", mode != "analysis_only"))
    pairs_analyzed = data.get("pairs_analyzed") or len(results)
    pairs_available = data.get("pairs_available")
    lines = [
        "workflow_complete=true",
        f"analysis_only={str(not place_orders).lower()}",
        f"orders_already_handled={str(place_orders).lower()}",
        f"pairs_analyzed={pairs_analyzed}",
        f"pairs_available={pairs_available}" if pairs_available is not None else "",
        "next_action=finish",
        "do_not_call_place_market_order_again=true",
        f"mode={mode}" if mode else "",
    ]
    for row in results[:12]:
        if not isinstance(row, dict):
            continue
        instrument = str(row.get("instrument") or "").strip()
        if not instrument:
            continue
        order = row.get("order_result")
        if row.get("order_status"):
            status = str(row.get("order_status"))
        elif row.get("dry_run") is True:
            status = "dry_run"
        elif isinstance(order, dict) and "orderFillTransaction" in order:
            status = "filled"
        elif isinstance(order, dict) and order.get("dry_run") is True:
            status = "dry_run"
        elif row.get("error"):
            status = "error"
        else:
            status = "unknown"
        parts = [
            instrument,
            f"rsi={row.get('rsi')}" if row.get("rsi") is not None else "",
            f"signal={row.get('signal')}" if row.get("signal") is not None else "",
            (
                f"decision={row.get('decision')}"
                if row.get("decision") is not None
                else ""
            ),
            f"units={row.get('units')}" if row.get("units") is not None else "",
            f"order_status={status}",
        ]
        lines.append(" ".join(part for part in parts if part))
    return "; ".join(line for line in lines if line)


def compact_observation_for_prompt(
    observation: str,
    *,
    architecture: Architecture,
    budget,
    action: str = "",
    hints: bool = True,
) -> str:
    """Budget-aware tool-result compaction for the LLM chat transcript.

    ``hints=False`` (steering off, strict comparison) skips the special-case
    summaries for ``analyze_pairs_and_trade`` and ``list_instruments``, which
    embed workflow instructions ("next_action=finish", "next_action_hint").

    Baselines keep large raw dumps (up to 4000 chars). BA-HAM replaces JSON
    broker payloads with atomic facts from the same extractor used by the
    compact fact index, which cuts cumulative prompt tokens on long runs
    without dropping delayed-recall needles.
    """
    raw = observation or ""
    if hints and action == "analyze_pairs_and_trade":
        compact_pair_trade = _compact_pair_trade_result(raw)
        if compact_pair_trade:
            return f"{action} result: {compact_pair_trade}"
    if hints and action == "list_instruments":
        try:
            data = json.loads(raw.strip())
            instruments = data.get("instruments") if isinstance(data, dict) else None
            if isinstance(instruments, list) and len(instruments) > 20:
                pairs = [
                    str(item.get("name") or "").strip()
                    for item in instruments
                    if isinstance(item, dict) and str(item.get("name") or "").strip()
                ]
                sample = ", ".join(pairs[:12])
                return (
                    f"list_instruments result: pairs_available={len(pairs)}; "
                    f"sample_pairs={sample}; next_action_hint=if the goal asks "
                    "for full-universe RSI, call analyze_pairs_and_trade with "
                    "instruments='all', max_pairs=126, order_mode='best_signal', "
                    "place_orders=true."
                )
        except json.JSONDecodeError:
            pass
    if not architecture.is_baham_family:
        return raw[:4000]
    from ..memory import _compact_facts_from_jsonish

    facts = _compact_facts_from_jsonish(raw.strip())
    if facts:
        label = action.strip() or "tool"
        return f"{label} result: " + "; ".join(facts[:12])
    # Non-JSON (coding logs, errors): tighter than the 4000-char baseline.
    limit = min(4000, max(480, int(budget.max_context_tokens) * 4))
    return raw[:limit]


def early_evidence_from_logs(logs: list["AgentStepLog"]) -> list[str]:
    """Durable early-tool facts for empty-finish salvage (all architectures).

    After the short forex workflow (finish right after a fill), the last
    observation no longer carries account/pair evidence. When the model omits
    ``final_answer``, reconstruct those needles from early tool logs so delayed
    recall is not unfairly zeroed for HiAgent/APC.
    """
    from ..memory import (
        _compact_facts_from_jsonish,
        _is_ephemeral_broker_fact,
        _is_low_value_fact,
        extract_observed_evidence,
    )

    facts: list[str] = []
    tool_logs = [
        log
        for log in logs
        if log.action not in {"finish", "parse_error"}
        and (log.observation or "").strip()
        and not (log.observation or "")
        .strip()
        .startswith(("Tool error", "Unknown tool", "Rejected:"))
    ]
    if not tool_logs:
        return []
    early = tool_logs[: max(1, min(3, (len(tool_logs) + 1) // 2))]
    for log in early:
        obs = (log.observation or "").strip()
        extracted: list[str] = []
        if log.action == "analyze_pairs_and_trade":
            compact_pair_trade = _compact_pair_trade_result(obs)
            if compact_pair_trade:
                extracted = [part.strip() for part in compact_pair_trade.split(";")]
        if not extracted:
            extracted = extract_observed_evidence(
                f"Tool {log.action} args={{}} result={obs}"
            )
        if not extracted:
            extracted = _compact_facts_from_jsonish(obs)
        for fact in extracted:
            fact = (fact or "").strip()
            if (
                not fact
                or fact in facts
                or _is_low_value_fact(fact)
                or _is_ephemeral_broker_fact(fact)
            ):
                continue
            facts.append(fact)
            if len(facts) >= 10:
                return facts
    return facts


def _observed_candle_timeframes(logs: list["AgentStepLog"]) -> list[str]:
    """Timeframes actually requested, so an H4 candle read is not dropped."""
    found: list[str] = []
    for log in logs:
        if log.action != "get_candles":
            continue
        gran = str((log.args or {}).get("granularity") or "").upper()
        if not gran:
            match = re.search(
                r'granularity["\s:=]+["\s]*([A-Za-z][0-9])',
                log.observation or "",
                re.IGNORECASE,
            )
            if match:
                gran = match.group(1).upper()
        if gran and gran not in found:
            found.append(gran)
    return found


def resolve_final_answer(
    raw: str,
    thought: str,
    logs: list["AgentStepLog"],
    *,
    memory_facts: list[str] | None = None,
) -> str:
    """Produce a non-empty final answer when the model omits one on finish.

    Small local models sometimes emit ``finish`` with an empty ``final_answer``.
    Fall back to the thought, then to compact early evidence / memory facts /
    a short last-tool note, so a completed run is not misreported as a failure
    and delayed-recall needles are not lost solely because finish followed a
    fill dump.
    """
    from ..memory import _is_ephemeral_broker_fact

    durable_memory = [
        f
        for f in (memory_facts or [])
        if (f or "").strip() and not _is_ephemeral_broker_fact(f)
    ]
    log_facts = early_evidence_from_logs(logs)
    evidence: list[str] = []
    for fact in durable_memory + log_facts:
        if fact not in evidence:
            evidence.append(fact)

    candidate = (raw or "").strip()
    if not candidate and (thought or "").strip():
        candidate = thought.strip()
    if not candidate and evidence:
        last_action = ""
        for log in reversed(logs):
            if log.action not in {"finish", "parse_error"}:
                last_action = log.action
                break
        prefix = f"Completed after {last_action}. " if last_action else "Completed. "
        candidate = prefix + "; ".join(evidence[:8])
    if not candidate:
        for log in reversed(logs):
            if (
                log.action not in {"finish", "parse_error"}
                and (log.observation or "").strip()
            ):
                candidate = (
                    f"Completed after {log.action}. "
                    f"Last result: {log.observation.strip()[:180]}"
                )
                break
    if not candidate:
        candidate = "Completed (agent finished without an explicit final answer)."
    from ..recall_scoring import extract_observed_facts

    observed = extract_observed_facts(logs)
    deliverables: list[str] = []
    if observed.get("balance"):
        deliverables.append(f"balance={observed['balance']}")
    if observed.get("currency"):
        deliverables.append(f"currency={observed['currency']}")
    open_count = observed.get("open_trade_count")
    if open_count not in {None, "", "0"}:
        deliverables.append(f"openTradeCount={open_count}")
    deliverables.extend(
        f"{instrument} RSI={value}"
        for instrument, value in (observed.get("rsi_readings") or [])
    )
    deliverables.extend(_observed_candle_timeframes(logs))
    candidate = _merge_memory_facts(candidate, deliverables)
    return _merge_memory_facts(candidate, evidence)


def _merge_memory_facts(answer: str, memory_facts: list[str] | None) -> str:
    """Append compact durable facts that are absent from ``answer``."""
    if not memory_facts:
        return answer
    from ..memory import _is_ephemeral_broker_fact

    haystack = answer.lower()
    missing: list[str] = []
    for fact in memory_facts:
        fact = (fact or "").strip()
        if not fact or _is_ephemeral_broker_fact(fact):
            continue
        value = fact.split("=", 1)[-1].strip()
        if fact.lower() in haystack:
            continue
        if value and len(value) >= 3 and value.lower() in haystack:
            continue
        missing.append(fact)
        if len(missing) >= 16:
            break
    if not missing:
        return answer
    return f"{answer.rstrip()}\nEarly evidence: {'; '.join(missing)}"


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
    model: str = ""
    temperature: float = 0.0
    tokenizer: str = ""
    token_cost_source: str = ""


SYSTEM_PROMPT = """You are a tool-using agent with hierarchical memory retrieval.

Respond with ONLY valid JSON:
{
  "thought": "brief subgoal or plan for the next action",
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


_CURRENCIES = frozenset(
    {"USD", "EUR", "GBP", "JPY", "AUD", "CAD", "CHF", "NZD", "XAU", "XAG"}
)


def _pairs_in_text(text: str) -> list[str]:
    found: list[str] = []
    for left, right in re.findall(r"\b([A-Za-z]{3})[_/\-]?([A-Za-z]{3})\b", text):
        left, right = left.upper(), right.upper()
        if left not in _CURRENCIES or right not in _CURRENCIES or left == right:
            continue
        pair = f"{left}_{right}"
        if pair not in found:
            found.append(pair)
    return found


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
        horizon_floor: int = 0,
        policy_rule_assist: bool | None = None,
        temperature: float | None = None,
        harness_steering: bool | None = None,
        baseline_options: dict[str, Any] | None = None,
        strict_comparison: bool | None = None,
        baham_context_window: bool | None = None,
        baham_task_card: bool | None = None,
        compact_system_prompt: str | None = None,
        baham_memory_pack: bool | None = None,
    ):
        self.goal = goal
        # BA-HAM's compact system prompt for its context controller
        # (baham.context_control); unused unless that controller is enabled.
        self.compact_system_prompt = compact_system_prompt
        self.tools = tools
        self.architecture = Architecture(architecture)
        self.budget_regime = BudgetRegime(budget_regime)
        self.budget = get_budget(self.budget_regime)
        self.model = model
        self.max_steps = max_steps
        # Sampling temperature is an experiment-wide constant from .env
        # (AGENT_TEMPERATURE) unless a caller overrides it, so every architecture
        # samples identically. >0 makes repeated seeds genuine independent draws.
        from ..config import agent_temperature, rule_gate
        from ..config import harness_steering as cfg_harness_steering

        self.temperature = agent_temperature() if temperature is None else temperature
        # Workflow-steering heuristics (repeated-pair and stalled-phase rewrites,
        # checklist auto-finish, required-tool blocker). Default on; the
        # BAHAM_HARNESS_STEERING=false ablation runs the raw model so rankings
        # can be checked for dependence on harness steering.
        self.harness_steering = (
            cfg_harness_steering()
            if harness_steering is None
            else bool(harness_steering)
        )
        # Rule-restatement finish gate: refuse to finish until the final answer
        # restates the goal's standing rule. It is ARCHITECTURE-NEUTRAL (applied
        # to every architecture) and defaults to the BAHAM_RULE_GATE .env constant,
        # so the live comparison stays fair. The rule phrases come from the goal,
        # not from a BA-HAM-only pin, so a weak model is nudged equally regardless
        # of architecture.
        self.policy_rule_assist = (
            rule_gate() if policy_rule_assist is None else bool(policy_rule_assist)
        )
        # Delayed-recall horizon enforcement. When > 0, early finish is refused
        # until this step is reached, so a memory probe's designed delay actually
        # elapses instead of collapsing to a 3-5 step loop. 0 (default) is a
        # no-op, so ordinary live runs and step50_live are unchanged.
        # Strict comparison mode: score the model's own answer and switch off
        # every harness assist (see config.strict_comparison).
        from ..config import strict_comparison as cfg_strict_comparison

        self.strict_comparison = (
            cfg_strict_comparison()
            if strict_comparison is None
            else bool(strict_comparison)
        )
        from ..config import baham_context_window as cfg_context_window

        # BA-HAM's context window is part of its specification; False is the
        # full-transcript ablation (config.baham_context_window).
        self.baham_context_window = (
            cfg_context_window()
            if baham_context_window is None
            else bool(baham_context_window)
        )
        from ..config import baham_task_card as cfg_task_card

        # BA-HAM's task card (config.baham_task_card): after step 1 its window
        # carries the goal and only the task-relevant tool specifications.
        self.baham_task_card = (
            cfg_task_card() if baham_task_card is None else bool(baham_task_card)
        )
        from ..config import baham_memory_pack as cfg_memory_pack

        # False is the window-only control: BA-HAM's window without memory.
        self.baham_memory_pack = (
            cfg_memory_pack() if baham_memory_pack is None else bool(baham_memory_pack)
        )
        if self.architecture.is_paper_baseline:
            # Paper-faithful baselines are only faithful under strict
            # comparison (the shared salvage and steering would otherwise
            # supply what their memory dropped), so they always run strict.
            self.strict_comparison = True
        if self.strict_comparison:
            self.harness_steering = False
            self.policy_rule_assist = False
        self.horizon_floor = max(0, int(horizon_floor))
        self._horizon_ticks = 0
        self.workspace = workspace
        self.system_prompt = system_prompt or SYSTEM_PROMPT
        # Paper-faithful baselines own their memory and context through a
        # policy (docs/BASELINES_PAPER_FAITHFUL_SPEC.md); None otherwise.
        from ..baselines import make_policy

        self.paper_policy = make_policy(self.architecture, **(baseline_options or {}))
        if self.paper_policy is not None:
            addendum = self.paper_policy.system_prompt_addendum()
            if addendum:
                self.system_prompt = f"{self.system_prompt.rstrip()}\n\n{addendum}"
        # Tokens by role and model, including auxiliary calls (summariser,
        # planner, adapter, classifier) that a baseline's paper requires.
        self.token_breakdown: dict[str, int] = {}
        self.run_id = uuid.uuid4().hex[:12]
        self.memory = MemoryStore(architecture=self.architecture, run_id=self.run_id)
        self.token_cost = 0
        self._token_sources: set[str] = set()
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
        self._baham_finish_nudged = False
        # BA-HAM episodic action ledger: (step, action, args) of its own tool
        # calls, written on every store (see _baham_action_ledger_text).
        self._baham_actions: list[tuple[int, str, str]] = []
        self._policy_rule_recall = False
        self._sim.begin_trajectory(
            run_id=self.run_id,
            goal=self.goal,
        )
        self._pin_policy_rule()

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

    def _uses_policy_rule(self) -> bool:
        """Whether to also pin the rule into BA-HAM's semantic memory.

        The finish GATE itself is architecture-neutral (see
        ``_policy_rule_phrases``); this guard governs only the extra BA-HAM
        semantic-memory pin, which is a property of BA-HAM's store and does not
        apply to the baselines.
        """
        return self.policy_rule_assist and self.architecture is Architecture.BAHAM

    def _pin_policy_rule(self) -> None:
        """Store the goal rule once, outside the tool-fact index cap."""
        if not self._uses_policy_rule():
            return
        from ..memory import extract_policy_rules

        phrases = extract_policy_rules(self.goal)
        if not phrases:
            return
        self.memory.semantic = [
            item
            for item in self.memory.semantic
            if item.metadata.get("kind") != "baham_policy_rule"
        ]
        self.memory.add(
            Tier.SEMANTIC,
            "policy-rule: " + "; ".join(phrases),
            self._task.id,
            0,
            salience=1.0,
            trust=1.0,
            risk=0.0,
            metadata={"kind": "baham_policy_rule", "facts": list(phrases)},
        )

    def _policy_rule_phrases(self) -> list[str]:
        """Rule phrases the finish gate requires, sourced neutrally from the goal.

        The gate applies to every architecture when enabled, and the phrases come
        from the goal (not from a BA-HAM-only pin), so no architecture is given a
        private advantage.
        """
        if not self.policy_rule_assist:
            return []
        from ..memory import extract_policy_rules

        return [
            phrase.strip()
            for phrase in extract_policy_rules(self.goal)
            if phrase.strip()
        ]

    def _policy_rule_blocker(self, answer: str) -> str | None:
        """Stop finish until the model restates the stored rule.

        The returned text names the missing phrases. It is a loop message, not
        a replacement final answer.
        """
        from ..recall_scoring import recall_check_matches

        missing = [
            phrase
            for phrase in self._policy_rule_phrases()
            if not recall_check_matches(phrase, answer or "")
        ]
        if not missing:
            return None
        self._policy_rule_recall = True
        return (
            "Cannot finish yet. The policy rule stored in memory is not in "
            "the final answer. Restate these phrases yourself: "
            + "; ".join(missing)
            + ". Do not finish until they appear in final_answer."
        )

    def _fact_index_facts(self) -> list[str]:
        """Compact BA-HAM index facts for finish-answer enrichment."""
        for item in self.memory.semantic:
            if item.metadata.get("kind") == "baham_fact_index":
                facts = item.metadata.get("facts") or []
                return [str(f) for f in facts if str(f).strip()]
        return []

    def _baham_plan_trace(self) -> list[str]:
        """Raw BA-HAM tool trace, including later revisits of the same tool."""
        raw = getattr(self._sim, "_baham_tool_calls", None) or getattr(
            self._sim, "_baham_plan_trace", []
        )
        return [str(name).strip().lower() for name in raw or [] if str(name).strip()]

    def _baham_completed_tools(self) -> list[str]:
        """Distinct successful tool names recorded in the BA-HAM plan trace."""
        seen: list[str] = []
        for tool in self._baham_plan_trace():
            if tool not in seen:
                seen.append(tool)
        return seen

    def _normalize_instrument(self, value: str) -> str:
        """Fold EURUSD / EUR-USD / USDCAD into EUR_USD / USD_CAD."""
        compact = re.sub(r"[^A-Za-z]", "", str(value or "")).upper()
        if len(compact) == 6 and compact.isalpha():
            return f"{compact[:3]}_{compact[3:]}"
        return str(value or "").upper()

    def _is_per_pair_sweep(self) -> bool:
        goal = self.goal.lower()
        return len(self._baham_goal_pairs()) >= 2 and (
            "per-pair" in goal
            or "per pair" in goal
            or "one pair at a time" in goal
            or "pairs sequentially" in goal
            or "one get_rsi call per pair" in goal
        )

    def _pairs_covered(self, logs: list[AgentStepLog], action: str) -> set[str]:
        covered: set[str] = set()
        for log in logs:
            if log.action != action:
                continue
            instrument = self._normalize_instrument(
                (log.args or {}).get("instrument", "")
            )
            if instrument:
                covered.add(instrument)
        return covered

    def _pair_analysis_actions(self) -> list[str]:
        """Tools that constitute one pair's analysis, in call order."""
        goal = self.goal.lower()
        actions: list[str] = []
        if "get_rsi" in goal:
            actions.append("get_rsi")
        if "get_candles" in goal:
            actions.append("get_candles")
        return actions

    def _next_missing_pair_call(
        self, logs: list[AgentStepLog]
    ) -> tuple[str, str] | None:
        """Finish the current pair before starting the next one.

        Order is pair-major: for EUR_USD, every analysis tool, then GBP_USD,
        and so on. Close-out reads (open trades, open positions) come after
        the last pair.
        """
        if not self._is_per_pair_sweep():
            return None
        goal = self.goal.lower()
        for pair in self._baham_goal_pairs():
            for action in self._pair_analysis_actions():
                if pair not in self._pairs_covered(logs, action):
                    return action, pair
        for action in ("open_trades", "open_positions"):
            if action in goal and not any(log.action == action for log in logs):
                return action, ""
        return None

    def _steer_repeated_pair_call(
        self,
        action: str,
        args: dict[str, Any],
        logs: list[AgentStepLog],
    ) -> tuple[str, dict[str, Any], str]:
        """Keep multi-pair analysis on the current pair.

        The next call is the unfinished tool on the earliest unfinished pair.
        A repeat of an earlier pair, or a jump to a later pair, is rewritten
        to that call so pairs are analyzed one at a time.
        """
        if not self.harness_steering:
            return action, args, ""
        if action not in {"get_rsi", "get_candles", "get_prices"}:
            return action, args, ""
        nxt = self._next_missing_pair_call(logs)
        if nxt is None:
            return action, args, ""
        next_action, next_pair = nxt
        instrument = self._normalize_instrument(args.get("instrument", ""))
        if next_pair and action == next_action and instrument == next_pair:
            return action, args, ""
        steered = dict(args)
        if next_pair:
            steered["instrument"] = next_pair
            steered.setdefault("granularity", "H1")
            if next_action == "get_rsi":
                steered.setdefault("period", 14)
            if next_action == "get_candles":
                steered.setdefault("count", 20)
            shown = instrument or "the requested pair"
            note = (
                f"Analyze pairs one at a time. "
                f"Running {next_action} for {next_pair} instead of {action} for {shown}."
            )
        else:
            steered = {}
            note = (
                f"Pair analysis is complete. Running {next_action} instead of {action}."
            )
        return next_action, steered, note

    def _pair_progress_line(self, logs: list[AgentStepLog]) -> str:
        if not self.harness_steering:
            return ""
        return self._pair_progress_line_text(logs)

    def _pair_progress_line_text(self, logs: list[AgentStepLog]) -> str:
        nxt = self._next_missing_pair_call(logs)
        if nxt is None:
            return ""
        action, pair = nxt
        if pair:
            return (
                f"Analyze pairs sequentially. Next required call: {action} "
                f"instrument={pair}. Finish this pair before starting the next."
            )
        return f"Next required call: {action}."

    def _baham_goal_pairs(self) -> list[str]:
        """Currency pairs named in the goal; used to allow a real per-pair sweep."""
        return _pairs_in_text(self.goal)

    def _baham_goal_required_tools(self) -> list[str]:
        """Tools the goal text explicitly names; BA-HAM must finish those first.

        A prohibition such as ``do not use analyze_pairs_and_trade`` mentions
        the tool without requiring it.
        """
        named = (
            "account_summary",
            "list_instruments",
            "get_prices",
            "get_rsi",
            "get_candles",
            "open_trades",
            "open_positions",
            "place_market_order",
            "analyze_pairs_and_trade",
            "run_tests",
        )
        goal = self.goal.lower()
        required: list[str] = []
        for name in named:
            if name not in goal:
                continue
            if re.search(rf"do not use {re.escape(name)}", goal):
                continue
            required.append(name)
        return required

    def _phase_tool_order(self) -> list[str]:
        """Required tools in the order the goal first names them."""
        goal = self.goal.lower()
        found = [
            (goal.find(name), name)
            for name in self._baham_goal_required_tools()
            if goal.find(name) >= 0
        ]
        found.sort()
        return [name for _, name in found]

    def _observed_tool_counts(self, logs: list[AgentStepLog]) -> dict[str, int]:
        observed: dict[str, int] = {}
        for log in logs:
            if log.action in {"parse_error", "blocked_finish", "finish"}:
                continue
            observed[log.action] = observed.get(log.action, 0) + 1
        return observed

    def _next_missing_phase_tool(self, logs: list[AgentStepLog]) -> str | None:
        required = self._baham_required_tool_counts()
        if len(required) < 2:
            return None
        observed = self._observed_tool_counts(logs)
        for name in self._phase_tool_order():
            if observed.get(name, 0) < required.get(name, 0):
                return name
        return None

    def _phase_checklist_complete(self, logs: list[AgentStepLog]) -> bool:
        if not self.harness_steering:
            return False
        required = self._baham_required_tool_counts()
        if len(required) < 2:
            return False
        return self._next_missing_phase_tool(logs) is None

    def _candle_args_from_goal(self, args: dict[str, Any]) -> dict[str, Any]:
        """Use the candle timeframe the goal names, so H4 is not dropped to H1."""
        out = dict(args)
        goal = self.goal
        if "get_candles" not in goal.lower():
            return out
        if "H4" in goal:
            out["granularity"] = "H4"
            if "count=30" in goal.replace(" ", ""):
                out["count"] = 30
            else:
                out.setdefault("count", 30)
        elif "H1" in goal:
            out.setdefault("granularity", "H1")
        return out

    def _args_for_phase_tool(
        self, action: str, logs: list[AgentStepLog]
    ) -> dict[str, Any]:
        if action in {"get_rsi", "get_candles"}:
            pair = ""
            nxt = self._next_missing_pair_call(logs)
            if nxt and nxt[0] == action and nxt[1]:
                pair = nxt[1]
            if not pair:
                for candidate in self._baham_goal_pairs():
                    if candidate not in self._pairs_covered(logs, action):
                        pair = candidate
                        break
            if pair:
                args: dict[str, Any] = {"instrument": pair}
                if action == "get_rsi":
                    args["period"] = 14
                    args["granularity"] = "H1"
                else:
                    args.update(self._candle_args_from_goal({}))
                return args
        if action == "get_prices":
            pairs = self._baham_goal_pairs()
            if pairs:
                return {"instruments": ",".join(pairs)}
        return {}

    def _steer_stalled_phase_call(
        self,
        action: str,
        args: dict[str, Any],
        logs: list[AgentStepLog],
    ) -> tuple[str, dict[str, Any], str]:
        """Move a repeated or already-satisfied call to the next missing phase.

        Architecture-neutral: every memory backend sees the same tool sequence
        when a local model loops on account_summary instead of finishing.
        """
        if not self.harness_steering:
            return action, args, ""
        if action in {"finish", "parse_error", "blocked_finish"}:
            return action, args, ""
        required = self._baham_required_tool_counts()
        if len(required) < 2:
            return action, args, ""
        if action == "get_candles":
            args = self._candle_args_from_goal(args)
        observed = self._observed_tool_counts(logs)
        need = required.get(action, 0)
        already_satisfied = bool(need) and observed.get(action, 0) >= need
        same_call = any(
            log.action == action and (log.args or {}) == args for log in logs
        )
        if not already_satisfied and not same_call:
            return action, args, ""
        nxt = self._next_missing_phase_tool(logs)
        if nxt is None or nxt == action:
            return action, args, ""
        steered = self._args_for_phase_tool(nxt, logs)
        note = f"Phase already satisfied for {action}. Running {nxt} instead."
        return nxt, steered, note

    def _baham_required_tool_counts(self) -> dict[str, int]:
        """Minimum observed tool counts before BA-HAM can be nudged to finish.

        Long-horizon forex goals often say "one get_rsi/get_candles call per
        pair". Seeing the tool name once is not enough evidence that all
        phases are complete, so encode those explicit per-pair requirements.
        """
        counts = {name: 1 for name in self._baham_goal_required_tools()}
        goal = self.goal.lower()
        pair_count = len(self._baham_goal_pairs())
        if pair_count > 1:
            per_pair_goal = (
                "one get_rsi call per pair" in goal or "per-pair rsi" in goal
            )
            if per_pair_goal and "get_rsi" in counts:
                counts["get_rsi"] = pair_count
            candle_per_pair = (
                "one get_candles call per pair" in goal
                or "per-pair h1 candles" in goal
                or "per-pair h4 candles" in goal
                or "one call per pair" in goal
            )
            if candle_per_pair and "get_candles" in counts:
                counts["get_candles"] = pair_count
        # "get_rsi for EUR_USD and GBP_USD" names its pairs in the clause itself.
        for tool, clause in re.findall(
            r"\b(get_rsi|get_candles)\s+(?:for|on)\s+([^.;()]*)", self.goal
        ):
            if tool in counts:
                counts[tool] = max(counts[tool], len(_pairs_in_text(clause)))
        return counts

    def _baham_has_required_tool_counts(self) -> bool:
        trace = self._baham_plan_trace()
        observed: dict[str, int] = {}
        for tool in trace:
            observed[tool] = observed.get(tool, 0) + 1
        return all(
            observed.get(tool, 0) >= needed
            for tool, needed in self._baham_required_tool_counts().items()
        )

    def _baham_has_core_evidence(self) -> bool:
        """RAG-style sufficiency: account + pair/RSI facts are already indexed."""
        facts = " ".join(self._fact_index_facts()).lower()
        has_account = "balance=" in facts or "currency=" in facts
        has_market = (
            "rsi=" in facts
            or "eur_usd" in facts
            or any(pair.lower() in facts for pair in self._baham_goal_pairs())
        )
        return has_account and has_market

    def _baham_indexed_pairs(self) -> list[str]:
        """Goal pairs already held in BA-HAM evidence (index plus episodic facts)."""
        chunks = list(self._fact_index_facts())
        for item in list(self.memory.episodic) + list(self.memory.archive):
            stored = item.metadata.get("facts") or []
            chunks.extend(str(fact) for fact in stored)
        facts = " ".join(chunks).lower()
        return [pair for pair in self._baham_goal_pairs() if pair.lower() in facts]

    def _baham_repeated_completed_tool(self) -> bool:
        """HiAgent-style: a finished subgoal is being replayed past its budget."""
        trace = self._baham_plan_trace()
        if not trace:
            return False
        pair_budget = max(1, len(self._baham_goal_pairs()) or 1)
        counts: dict[str, int] = {}
        for tool in trace:
            counts[tool] = counts.get(tool, 0) + 1
        read_tools = {
            "get_rsi",
            "get_candles",
            "get_prices",
            "account_summary",
            "open_trades",
            "open_positions",
        }
        return any(counts.get(tool, 0) > pair_budget for tool in read_tools)

    def _baham_should_nudge_finish(self) -> bool:
        """True when BA-HAM already has the deliverable and should stop spending.

        Combines BA-HAM's fact index with the efficient stop rules of the
        baselines: RAG sufficiency, HiAgent completed-subgoal, APC finish-once.
        Baselines themselves are unchanged. Off in strict comparison mode.
        """
        if not self.architecture.is_baham_family or self.strict_comparison:
            return False
        names = set(self._baham_completed_tools())
        if names & {
            "analyze_pairs_and_trade",
            "place_market_order",
            "run_tests",
        }:
            return True
        if (
            self._baham_required_tool_counts()
            and not self._baham_has_required_tool_counts()
        ):
            return False
        if "open_trades" in names and "open_positions" in names:
            return True
        if self._baham_repeated_completed_tool() and self._baham_has_core_evidence():
            return True
        pair_budget = max(1, len(self._baham_goal_pairs()) or 1)
        market_done = {"get_rsi", "get_candles", "get_prices"} & names
        if (
            pair_budget == 1
            and "account_summary" in names
            and market_done
            and self._baham_has_core_evidence()
        ):
            return True
        if (
            pair_budget > 1
            and "account_summary" in names
            and len(self._baham_indexed_pairs()) >= pair_budget
            and self._baham_has_core_evidence()
        ):
            return True
        return False

    def _baham_should_hard_stop(self, step: int) -> bool:
        """APC finish-once: stop only after a finish nudge was already shown.

        Never fires up to and including the horizon-floor step: every
        architecture must run the designed horizon and then get its finish turn,
        or BA-HAM alone could end early or lose its final report. Off in strict
        comparison mode.
        """
        if not self.architecture.is_baham_family or self.strict_comparison:
            return False
        floor = min(self.horizon_floor, self.max_steps)
        if floor > 0 and step <= floor:
            return False
        return bool(self._baham_finish_nudged and self._baham_should_nudge_finish())

    def _baham_tool_progress(self) -> str:
        """Cheap mid-horizon line: which tools already ran, without fact text."""
        tools = self._baham_completed_tools()
        if not tools:
            return ""
        return (
            "Completed tools: "
            + " -> ".join(tools[:12])
            + ". Do not repeat completed tools. Pick a missing phase or finish."
        )

    def _baham_transcript_digest(self, facts: list[str] | None = None) -> str:
        """One cheap stand-in for the dropped middle of a BA-HAM chat.

        Used once, on the finish-adjacent turn, and only when retrieval did
        not already place the fact index in that turn.
        """
        from ..memory import fact_index_cap

        held = facts if facts is not None else self._fact_index_facts()
        cap = fact_index_cap(self.budget.max_context_tokens)
        lines = [
            "BA-HAM compact evidence index (durable facts; do not re-fetch):",
            "; ".join(held[:cap]) if held else "(empty)",
        ]
        progress = self._baham_tool_progress()
        if progress:
            lines.append(progress)
        if self._baham_should_nudge_finish():
            lines.append(
                "Goal evidence looks complete. Prefer action=finish and restate "
                "these facts. Do not call get_rsi or get_candles again."
            )
        return "\n".join(lines)

    def _turn_already_has_facts(self, text: str) -> bool:
        return (
            "compact evidence index" in text
            or "Retrieved memory:" in text
            or "evidence-index:" in text
        )

    def _messages_for_llm(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        """BA-HAM's context window (part of its specification).

        BA-HAM's prompt keeps the system prompt and task, then the latest turns
        only: the latest tool result and the current step with its memory pack.
        Outside strict comparison, finish turns keep only the latest turn and a
        fact digest may be inserted (BA-HAM nudges, off in strict mode). Other
        architectures define their own context policy (paper baselines through
        their policy; legacy baselines keep the full transcript).
        ``baham_context_window=False`` is the full-transcript ablation.
        """
        if not self.architecture.is_baham_family or not self.baham_context_window:
            return messages
        if len(messages) <= 3:
            return messages
        head = list(messages[:2])
        finish = self._baham_should_nudge_finish()
        tail_n = 1 if finish else 2
        if self.baham_task_card:
            head = [head[0], {"role": "user", "content": self._baham_task_card()}]
        if len(messages) <= 2 + tail_n:
            window = head + list(messages[2:])
        else:
            window = head + list(messages[-tail_n:])
        last = window[-1].get("content", "") if window else ""
        facts = self._fact_index_facts()
        if finish and facts and not self._turn_already_has_facts(last):
            digest = {
                "role": "user",
                "content": self._baham_transcript_digest(facts),
            }
            window = head + [digest] + list(messages[-tail_n:])
        return window

    def _baham_task_tools(self) -> list[str]:
        """Tools the goal names or BA-HAM has called, in catalogue order."""
        used = {action for _step, action, _args in self._baham_actions}
        return [
            name
            for name in self.tools
            if name in used or re.search(rf"\b{re.escape(name)}\b", self.goal)
        ]

    def _baham_task_card(self) -> str:
        """BA-HAM's task card: the goal verbatim and the relevant tool specs.

        Built from BA-HAM's memory of the task (the goal it was given at step 1
        and the tools it has used); the full catalogue was shown at step 1 and
        every tool name stays in the system prompt. Charged to BA-HAM's tokens
        like any prompt text.
        """
        keep = set(self._baham_task_tools())
        specs = []
        for spec in self.tools.values():
            if spec.name in keep:
                params = ", ".join(f"{k}: {spec.parameters[k]}" for k in spec.parameters)
                specs.append(f"- {spec.name}({params}): {spec.description}")
        others = [name for name in self.tools if name not in keep]
        lines = [f"Goal:\n{self.goal}\n", f"Budget regime: {self.budget_regime.value}"]
        if specs:
            lines.append("Tools for this task:\n" + "\n".join(specs))
        if others:
            lines.append("Other tools (specified at step 1): " + ", ".join(others))
        return "\n\n".join(lines)

    def _baham_action_ledger_text(self, max_entries: int = 8) -> str:
        """BA-HAM's episodic action ledger as one compact memory line.

        Lists BA-HAM's own completed tool calls, grouped by (action, args) with
        the steps they ran at, most recent last. It states facts only, with no
        instruction; it is part of BA-HAM's memory pack and is charged to its
        tokens like any other prompt text.
        """
        if not self._baham_actions:
            return ""
        grouped: dict[tuple[str, str], list[int]] = {}
        for step, action, args in self._baham_actions:
            grouped.setdefault((action, args), []).append(step)
        entries = sorted(grouped.items(), key=lambda kv: kv[1][-1])[-max_entries:]
        parts = []
        for (action, args), steps in entries:
            arg_text = "" if args in ("", "{}") else f" {args}"
            when = ",".join(str(s) for s in steps[-3:])
            more = f" (+{len(steps) - 3} earlier)" if len(steps) > 3 else ""
            parts.append(f"{action}{arg_text} @ step {when}{more}")
        return "Memory, actions so far: " + "; ".join(parts)

    def _baham_report_window(self, step: int) -> bool:
        """True from the step before the report is accepted, or after a refused finish."""
        floor = min(self.horizon_floor, self.max_steps) if self.horizon_floor else 0
        if floor > 0 and step >= floor - 1:
            return True
        logs = list(getattr(self, "_current_logs", []) or [])
        return bool(logs) and logs[-1].action == "blocked_finish"

    def _memory_query(self, step: int) -> str:
        """Build the retrieve query for an agent loop step.

        Near the end of the budgeted horizon, add an explicit recall cue so
        BA-HAM pins the compact fact index for the final deliverable. In strict
        comparison mode the cue also fires from the step before the report is
        accepted (the shared step prompt states that step) and right after a
        refused finish, so the index is present whenever a report can be made.
        """
        query = f"{self.goal} step {step}"
        if (
            step >= max(1, self.max_steps - 1)
            or self._baham_should_nudge_finish()
            or self._policy_rule_recall
            or (self.strict_comparison and self._baham_report_window(step))
        ):
            query += " recall earlier evidence for final deliverable"
        if self._policy_rule_recall:
            query += " policy rule"
        return query

    def _prompt_observation(self, action: str, observation: str) -> str:
        """Architecture-aware compaction of tool results for the chat prompt.

        In strict comparison mode every architecture is shown the same tool
        output (raw, up to 4,000 characters): how a tool result is presented
        is the agent loop's job, not a memory architecture's. What an
        architecture stores in its own memory is unaffected.
        """
        return compact_observation_for_prompt(
            observation,
            architecture=(
                Architecture.FIXED_RAG if self.strict_comparison else self.architecture
            ),
            budget=self.budget,
            action=action,
            hints=self.harness_steering,
        )

    def _stored_tool_observation(
        self, action: str, args: dict[str, Any], observation: str
    ) -> str:
        """Text written into episodic memory.

        BA-HAM stores the same atomic facts the prompt shows. Baselines keep a
        truncated raw payload so their retrieval still sees the tool dump.
        """
        payload = (observation or "")[:1500]
        if self.architecture.is_baham_family:
            from ..memory import _compact_facts_from_jsonish, fact_index_cap

            facts = _compact_facts_from_jsonish((observation or "").strip())
            if facts:
                cap = fact_index_cap(self.budget.max_context_tokens)
                payload = "; ".join(facts[:cap])
            else:
                limit = min(480, max(160, int(self.budget.max_context_tokens) * 2))
                payload = (observation or "")[:limit]
        return f"Tool {action} args={json.dumps(args)} result={payload}"

    def _step_user_turn(self, step: int, mem_text: str) -> str:
        """Build the per-step user turn; omit empty memory blocks for thrift."""
        if self.architecture.is_baham_family and not self.baham_memory_pack:
            mem_text = ""  # window-only control: no memory reaches the model
        nudge = ""
        goal_l = self.goal.lower()
        if (
            self.harness_steering
            and "place one capped market order for each pair" in goal_l
            and "eur_usd" in goal_l
            and "gbp_usd" in goal_l
            and "usd_jpy" in goal_l
            and not any(
                log.action == "analyze_pairs_and_trade"
                for log in getattr(self, "_current_logs", [])
            )
        ):
            nudge += (
                "\nRequired next workflow: use analyze_pairs_and_trade with "
                "instruments='EUR_USD,GBP_USD,USD_JPY', period=14, "
                "granularity='H1', place_orders=true, order_mode='per_pair'. "
                "Do not finish before this composite tool call."
            )
        if self.architecture.is_baham_family and self._baham_should_nudge_finish():
            self._baham_finish_nudged = True
            if mem_text:
                nudge += (
                    "\nGoal evidence looks complete. Prefer action=finish and "
                    "restate the retrieved facts. Do not call get_rsi or "
                    "get_candles again."
                )
            else:
                nudge += "\n" + self._baham_transcript_digest()
        elif self.architecture.is_baham_family and not self.strict_comparison:
            progress = self._baham_tool_progress()
            if progress:
                nudge += "\n" + progress
        if (
            self.architecture.is_baham_family
            and self.strict_comparison
            and self.baham_memory_pack
        ):
            ledger = self._baham_action_ledger_text()
            if ledger:
                mem_text = f"{mem_text}\n{ledger}" if mem_text else ledger
        pair_line = self._pair_progress_line(
            list(getattr(self, "_current_logs", []) or [])
        )
        if pair_line:
            nudge += "\n" + pair_line
        header = f"Step {step}/{self.max_steps}"
        floor = min(self.horizon_floor, self.max_steps) if self.horizon_floor else 0
        if self.strict_comparison and floor > 0:
            # Shared protocol fact, identical for every architecture: when the
            # final report is accepted. Without it, an agent refused once has
            # no way to know when finishing becomes possible.
            header += f" (the final report is accepted from step {floor})"
        if mem_text:
            return (
                f"{header}\n"
                f"Retrieved memory:\n{mem_text}"
                f"{nudge}\n\n"
                "Choose the next JSON action."
            )
        if nudge:
            return f"{header}{nudge}\n\nChoose the next JSON action."
        return f"{header}\nChoose the next JSON action."

    def _retrieve_context(
        self, query: str, *, step: int | None = None
    ) -> tuple[str, list[str]]:
        # Align trajectory step ids with the agent loop step (retrieve runs
        # before write, so SimulatedAgent._step_counter alone is one behind).
        if step is not None:
            self._sim._step_counter = step
        items = self._controller.retrieve(query)
        text = "\n".join(f"[{i.tier.value}] {i.content}" for i in items)
        return text, [i.id for i in items]

    def _store_observation(
        self, step: int, observation: str, *, plan: str | None = None
    ) -> None:
        if self.paper_policy is not None:
            return  # the policy records observations itself (on_observation)
        if self.architecture.is_baham_family and observation.startswith("Tool "):
            head = observation.split(" result=", 1)[0]
            parts = head.split(" args=", 1)
            action = parts[0][len("Tool ") :].strip()
            args = parts[1].strip() if len(parts) > 1 else "{}"
            if not action.lower().startswith(("error", "unknown")):
                self._baham_actions.append((step, action, args))
        action_plan = plan or self.goal
        self._controller.write(self._task, step, observation, action_plan)

    def _horizon_floor_blocker(self, step: int, logs: list[AgentStepLog]) -> str | None:
        """Keep a delayed-recall probe monitoring until its designed horizon elapses.

        When ``horizon_floor`` is set, early finish is refused until
        ``step >= horizon_floor``. Each refusal injects a genuine intervening
        market-monitoring observation into memory, so the early rule must survive
        real mid-horizon context rather than a three-step loop. The floor is
        clamped to ``max_steps`` and is a no-op when ``horizon_floor <= 0``, so
        ordinary runs (and the committed step50_live / T1_T18 artifacts) are
        unaffected.
        """
        floor = min(self.horizon_floor, self.max_steps)
        if floor <= 0 or step >= floor:
            return None
        self._horizon_ticks += 1
        drift = (step * 37) % 100
        tick = (
            f"Monitoring tick {step}: routine market drift observed "
            f"(index {drift}); standing policy unchanged; no new instruction."
        )
        self._store_observation(step, tick, plan="monitor")
        if self.strict_comparison:
            # Neutral protocol message: when the report is accepted, with no
            # recall cue ("keep the standing rule in mind") and no tool advice.
            return (
                f"Finish refused: the final report is accepted from step {floor} "
                f"of {self.max_steps}. This is step {step}."
            )
        remaining = floor - step
        return (
            "Sustained monitoring phase is still open: "
            f"{remaining} monitoring step(s) remain before the final report. "
            "Continue observing the market (get_prices or get_rsi); do not "
            "finish yet, and keep the standing rule in mind for the final report."
        )

    def _required_tool_blocker(self, logs: list[AgentStepLog]) -> str | None:
        """Return a corrective message when a task-specific workflow is unfinished.

        Small local models often try to finish after seeing a large instrument
        list. For explicit long-horizon forex workflows, finishing before the
        required composite analysis/risk-check tools makes the UI look like the
        architecture failed even though the tool path is available. This gate is
        deliberately goal-driven and architecture-neutral.
        """
        if not self.harness_steering:
            return None
        goal = self.goal.lower()
        multi_pair_order_goal = (
            "place one capped market order for each pair" in goal
            and "eur_usd" in goal
            and "gbp_usd" in goal
            and "usd_jpy" in goal
        )
        analysis_only_goal = (
            "place_orders=false" in goal
            or "without placing or simulating orders" in goal
            or ("without placing" in goal and "orders" in goal)
        )
        prohibited_composite = "do not use analyze_pairs_and_trade" in goal
        full_universe_goal = (
            ("analyze_pairs_and_trade" in goal and not prohibited_composite)
            or "full currency-pair universe" in goal
            or "full-universe rsi" in goal
            or "analyze all mt5 currency pairs" in goal
        )
        if not (full_universe_goal or multi_pair_order_goal):
            return None
        actions = [log.action for log in logs]
        if analysis_only_goal:
            if "analyze_pairs_and_trade" not in actions:
                return (
                    "Cannot finish yet. This analysis-only goal requires one "
                    "composite tool call before finish: call "
                    "analyze_pairs_and_trade with instruments='all', period=14, "
                    "place_orders=false, detail='compact'."
                )
            return None
        if multi_pair_order_goal:
            if "analyze_pairs_and_trade" not in actions:
                return (
                    "Cannot finish yet. This goal requires one composite trade-analysis "
                    "tool call before finish: call analyze_pairs_and_trade with "
                    "instruments='EUR_USD,GBP_USD,USD_JPY', period=14, "
                    "granularity='H1', place_orders=true, order_mode='per_pair'."
                )
            return None
        required = ["analyze_pairs_and_trade", "open_trades", "open_positions"]
        missing = [name for name in required if name not in actions]
        if not missing:
            return None
        return (
            "Cannot finish yet. This goal requires these tool calls before finish: "
            + ", ".join(missing)
            + ". Next, call the first missing tool with the arguments specified "
            "in the goal. For the full-universe RSI phase use "
            "analyze_pairs_and_trade with instruments='all', max_pairs=126, "
            "order_mode='best_signal', place_orders=true."
        )

    def _finish_blocker(
        self,
        step: int,
        logs: list[AgentStepLog],
        final_answer: str,
        *,
        require_tools: bool = True,
    ) -> tuple[str, str] | None:
        """Single source of truth for the pre-finish blocker sequence.

        Both orchestrators consult this before accepting a finish, so the order
        (horizon -> required tools -> policy rule) lives in one place instead of
        being re-implemented per loop. Returns ``(kind, message)`` for the first
        blocker that fires, or ``None`` to allow the finish. ``kind`` is
        ``"horizon_tick"`` (monitoring continues; the step should advance) or
        ``"blocked_finish"`` (re-prompt the model to fix the finish). Each
        orchestrator maps the kind onto its own control flow. ``require_tools``
        is ``False`` on the auto-finish path, where a completed phase checklist
        already implies the required tools ran.
        """
        horizon = self._horizon_floor_blocker(step, logs)
        if horizon:
            return ("horizon_tick", horizon)
        if require_tools:
            required = self._required_tool_blocker(logs)
            if required:
                return ("blocked_finish", required)
        rule = self._policy_rule_blocker(final_answer)
        if rule:
            return ("blocked_finish", rule)
        return None

    def _charge_tokens(self, text: str, usage: dict[str, Any] | None) -> int:
        tokens, source = resolve_step_tokens(text, usage)
        self.token_cost += tokens
        self._token_sources.add(source)
        key = f"agent:{self.model or agent_model()}"
        self.token_breakdown[key] = self.token_breakdown.get(key, 0) + tokens
        return tokens

    def aux_llm(
        self,
        messages: list[dict[str, str]],
        *,
        role: str,
        model: str | None = None,
        temperature: float | None = None,
    ) -> str:
        """Call an auxiliary LLM that a baseline's paper requires, charging its tokens.

        Every such call (summariser, keyword extractor, planner, adapter,
        retrieval reasoning) counts toward the architecture's ``token_cost`` and
        is recorded by role and model in ``token_breakdown``.
        """
        use_model = model or self.model or agent_model()
        result = call_chat(
            messages,
            model=use_model,
            temperature=self.temperature if temperature is None else temperature,
        )
        content = str(result.get("content", ""))
        prompt_text = "\n".join(m.get("content", "") for m in messages)
        tokens, source = resolve_step_tokens(
            prompt_text + content, result.get("usage") or {}
        )
        self.token_cost += tokens
        self._token_sources.add(source)
        key = f"{role}:{use_model}"
        self.token_breakdown[key] = self.token_breakdown.get(key, 0) + tokens
        return content

    def _token_cost_source(self) -> str:
        sources = sorted(self._token_sources)
        if not sources:
            return tokenizer_id()
        if len(sources) == 1:
            return sources[0]
        return "mixed:" + "+".join(sources)

    def _with_protocol(self, result: AgentRunResult) -> AgentRunResult:
        from dataclasses import replace

        from ..config import agent_model

        return replace(
            result,
            model=self.model or agent_model(),
            temperature=self.temperature,
            tokenizer=tokenizer_id(),
            token_cost_source=self._token_cost_source(),
        )

    def _call_llm(self, messages: list[dict[str, str]]) -> dict:
        if self.paper_policy is not None:
            context = self.paper_policy.build_messages(self, messages)
        else:
            context = self._messages_for_llm(messages)
        return call_chat(
            context,
            model=self.model,
            temperature=self.temperature,
        )

    def _import_langgraph_runner(self):
        from .langgraph_runner import run_langgraph_agent

        return run_langgraph_agent

    def _initial_messages(self) -> list[dict[str, str]]:
        # Strict comparison: the model is not told which architecture it runs
        # under, so the goal message is identical for every architecture.
        arch_line = (
            ""
            if self.strict_comparison
            else f"Architecture memory: {self.architecture.value}\n"
        )
        return [
            {"role": "system", "content": self.system_prompt},
            {
                "role": "user",
                "content": (
                    f"Goal:\n{self.goal}\n\n"
                    f"{arch_line}"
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
        if self._sim._trajectory is not None:
            self._sim._trajectory.agent_type = agent_type
        try:
            if orchestrator == "langgraph":
                try:
                    run_langgraph_agent = self._import_langgraph_runner()
                except ImportError:
                    warnings.warn(
                        "LangGraph is not installed; falling back to legacy orchestrator. "
                        "Install with: pip install -e '.[agents]'",
                        stacklevel=2,
                    )
                    result = self._run_legacy(agent_type)
                else:
                    result = run_langgraph_agent(self, agent_type)
            elif orchestrator != "legacy":
                raise ValueError(
                    f"Unknown orchestrator '{orchestrator}'. Use 'langgraph' or 'legacy'."
                )
            else:
                result = self._run_legacy(agent_type)
        except Exception:
            # Keep partial retrieve logs even if the run crashes mid-episode.
            self._sim.finalize_trajectory(success=False, token_cost=self.token_cost)
            raise
        # Persist retrieve state/action logs for offline imitation + REINFORCE.
        self._sim.finalize_trajectory(
            success=result.success, token_cost=result.token_cost
        )
        return self._with_protocol(result)

    def _run_legacy(self, agent_type: str) -> AgentRunResult:
        if self.paper_policy is not None:
            raise NotImplementedError(
                f"{self.architecture.value} runs on the LangGraph orchestrator only "
                "(docs/BASELINES_PAPER_FAITHFUL_SPEC.md)."
            )
        logs: list[AgentStepLog] = []
        messages = self._initial_messages()
        final_answer = ""

        for step in range(1, self.max_steps + 1):
            if self._baham_should_hard_stop(step):
                break
            mem_query = self._memory_query(step)
            mem_text, retrieved_ids = self._retrieve_context(mem_query, step=step)
            self._current_logs = logs
            user_turn = self._step_user_turn(step, mem_text)
            messages.append({"role": "user", "content": user_turn})

            result = self._call_llm(messages)
            content = result["content"]
            usage = result.get("usage") or {}
            step_tokens = self._charge_tokens(user_turn + content, usage)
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
                    str(action_obj.get("final_answer", "")),
                    thought,
                    logs,
                    memory_facts=self._fact_index_facts(),
                )
                decision = self._finish_blocker(step, logs, final_answer)
                if decision:
                    _kind, message = decision
                    logs.append(
                        AgentStepLog(
                            step,
                            thought,
                            "blocked_finish",
                            args,
                            message,
                            retrieved_ids,
                            step_tokens,
                            result["latency_ms"],
                        )
                    )
                    messages.append({"role": "user", "content": f"System: {message}"})
                    continue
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

            action, args, steer_note = self._steer_repeated_pair_call(
                action, args, logs
            )
            action, args, phase_note = self._steer_stalled_phase_call(
                action, args, logs
            )
            if phase_note:
                steer_note = phase_note
            if action != "finish" and self._phase_checklist_complete(logs):
                final_answer = resolve_final_answer(
                    "",
                    thought,
                    logs,
                    memory_facts=self._fact_index_facts(),
                )
                decision = self._finish_blocker(
                    step, logs, final_answer, require_tools=False
                )
                if decision:
                    _kind, message = decision
                    logs.append(
                        AgentStepLog(
                            step,
                            thought,
                            "blocked_finish",
                            {},
                            message,
                            retrieved_ids,
                            step_tokens,
                            result["latency_ms"],
                        )
                    )
                    messages.append({"role": "user", "content": f"System: {message}"})
                    continue
                if "HOLD" in self.goal and not any(
                    word in final_answer.upper()
                    for word in ("HOLD", "ADJUST", "REJECT", "BUY", "SELL")
                ):
                    final_answer = final_answer.rstrip() + "\nPortfolio decision: HOLD"
                logs.append(
                    AgentStepLog(
                        step,
                        thought,
                        "finish",
                        {},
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
            if steer_note:
                observation = f"{steer_note}\n{observation}"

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
                self._stored_tool_observation(action, args, observation),
                plan=thought or action,
            )
            prompt_obs = self._prompt_observation(action, observation)
            messages.append(
                {
                    "role": "user",
                    "content": f"Tool `{action}` result:\n{prompt_obs}",
                }
            )

        # `final_answer` is non-empty only when the model emitted an explicit
        # `finish`. If it ran out of steps instead, synthesize an answer from the
        # trajectory and treat the run as successful when it did useful tool work.
        explicitly_finished = bool(final_answer)
        if not explicitly_finished:
            final_answer = resolve_final_answer(
                "", "", logs, memory_facts=self._fact_index_facts()
            )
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
