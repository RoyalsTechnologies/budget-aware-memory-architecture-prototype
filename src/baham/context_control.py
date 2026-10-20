"""BA-HAM context controller: budget-aware control over the whole prompt.

BA-HAM's memory controller decides what to *retrieve*. In a tool-using agent
that is a small share of the bill: an offline profile put the memory pack at
about 5 per cent of BA-HAM's prompt and the repeated system prompt and goal
message at about 83 per cent (docs/BAHAM_DEVELOPMENT_LOG.md). The context
controller extends the same idea -- an interpretable utility teacher, a
learned policy trained from it, hard constraints and a safe fallback -- to
everything BA-HAM's prompt contains at each step.

Each step chooses one option per block:

* system prompt: ``full`` or ``compact`` (the same rules and response format,
  without the role prose and workflow sections);
* goal block: ``full`` (goal and the whole tool catalogue), ``card`` (goal and
  the tools the goal names or BA-HAM has used) or ``min`` (goal and tool names);
* memory: ``none``, ``ledger`` (BA-HAM's action ledger) or ``full`` (memory
  pack and ledger).

The goal text is present under every option. Hard constraints (``mask``) force
the full prompt at step 1, the full system prompt after an unparseable reply,
a tool catalogue after a tool error, and the full memory pack from the step
before the report is accepted. The utility teacher scores each option as a
fixed value minus the regime's cost weight times its actual token count; the
learned policy is a linear softmax over the same 18 actions and falls back to
the teacher whenever its choice is masked or fails.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .costing import count_tokens

SYSTEM_OPTIONS = ("full", "compact")
GOAL_OPTIONS = ("full", "card", "min")
MEMORY_OPTIONS = ("none", "ledger", "full")
ACTIONS: list[tuple[str, str, str]] = list(
    itertools.product(SYSTEM_OPTIONS, GOAL_OPTIONS, MEMORY_OPTIONS)
)
N_ACTIONS = len(ACTIONS)
FEATURES = (
    "bias",
    "progress",
    "report_window",
    "steps_to_report",
    "parse_error",
    "tool_error",
    "blocked_finish",
    "repeated_call",
    "facts_available",
    "tools_used",
)
STATE_DIM = len(FEATURES)

# Regime cost weights (Table 3.2), applied per 1,000 tokens.
COST_WEIGHT = {"strict": 1.30, "balanced": 0.95, "generous": 0.65}

# Fixed option values of the utility teacher. Recorded here, not tuned per task.
VALUE = {
    ("system", "full"): 0.15,
    ("system", "compact"): 0.0,
    ("goal", "full"): 0.10,
    ("goal", "card"): 0.50,
    ("goal", "min"): 0.30,
    ("memory", "none"): 0.0,
    ("memory", "ledger"): 0.30,
    ("memory", "full"): 0.10,
}
# Extra value when the state calls for the option (the teacher's rules).
REPAIR_VALUE = 1.0  # full system prompt after an unparseable reply
REPORT_MEMORY_VALUE = 1.0  # memory pack in the report window


@dataclass(frozen=True)
class ContextState:
    step: int
    max_steps: int
    report_from: int
    report_window: bool
    parse_error: bool
    tool_error: bool
    blocked_finish: bool
    repeated_call: bool
    facts_available: bool
    tools_used: int
    n_tools: int

    def features(self) -> list[float]:
        horizon = max(1, self.max_steps)
        to_report = max(0, self.report_from - self.step) if self.report_from else 0
        return [
            1.0,
            self.step / horizon,
            float(self.report_window),
            to_report / horizon,
            float(self.parse_error),
            float(self.tool_error),
            float(self.blocked_finish),
            float(self.repeated_call),
            float(self.facts_available),
            self.tools_used / max(1, self.n_tools),
        ]


def mask(state: ContextState, *, compact_available: bool = True) -> list[bool]:
    """Hard constraints: actions a policy may not take in this state."""
    ok = []
    for system, goal, memory in ACTIONS:
        allowed = True
        if state.step <= 1:
            allowed = (system, goal, memory) == ("full", "full", "none")
        else:
            if system == "compact" and (state.parse_error or not compact_available):
                allowed = False
            if goal == "min" and state.tool_error:
                allowed = False
            if state.report_window and memory != "full":
                allowed = False
        ok.append(allowed)
    return ok


def teacher(
    state: ContextState,
    costs: dict[tuple[str, str], int],
    *,
    regime: str = "balanced",
    allowed: list[bool] | None = None,
) -> int:
    """Utility teacher: the allowed action with the highest value minus cost."""
    allowed = allowed if allowed is not None else mask(state)
    weight = COST_WEIGHT.get(regime, COST_WEIGHT["balanced"]) / 1000.0
    best, best_u = -1, float("-inf")
    for index, (system, goal, memory) in enumerate(ACTIONS):
        if not allowed[index]:
            continue
        u = 0.0
        for block, option in (("system", system), ("goal", goal), ("memory", memory)):
            value = VALUE[(block, option)]
            if block == "system" and option == "full" and state.parse_error:
                value += REPAIR_VALUE
            if block == "memory" and option == "full" and state.report_window:
                value += REPORT_MEMORY_VALUE
            u += value - weight * costs.get((block, option), 0)
        if u > best_u:
            best, best_u = index, u
    if best < 0:
        raise RuntimeError("no allowed context action")
    return best


def block_costs(
    *,
    system_full: str,
    system_compact: str,
    goal_full: str,
    goal_card: str,
    goal_min: str,
    pack: str,
    ledger: str,
) -> dict[tuple[str, str], int]:
    """Actual token cost of every option at this step."""
    return {
        ("system", "full"): count_tokens(system_full),
        ("system", "compact"): count_tokens(system_compact or system_full),
        ("goal", "full"): count_tokens(goal_full),
        ("goal", "card"): count_tokens(goal_card),
        ("goal", "min"): count_tokens(goal_min),
        ("memory", "none"): 0,
        ("memory", "ledger"): count_tokens(ledger),
        ("memory", "full"): count_tokens(pack) + count_tokens(ledger),
    }


@dataclass
class ContextController:
    """Chooses BA-HAM's prompt blocks each step; teacher or learned policy."""

    mode: str = "teacher"  # "teacher" | "learned"
    regime: str = "balanced"
    policy: Any | None = None  # LinearSoftmaxPolicy over STATE_DIM x N_ACTIONS
    explore: bool = False
    seed: int = 0
    trace: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_env(cls, regime: str) -> ContextController | None:
        from .config import context_controller_settings

        mode, policy_path, explore = context_controller_settings()
        if mode == "off":
            return None
        policy = None
        if mode == "learned":
            policy = load_policy(Path(policy_path)) if policy_path else None
        return cls(mode=mode, regime=regime, policy=policy, explore=explore)

    def decide(
        self,
        state: ContextState,
        costs: dict[tuple[str, str], int],
        *,
        compact_available: bool,
    ) -> tuple[str, str, str]:
        allowed = mask(state, compact_available=compact_available)
        taught = teacher(state, costs, regime=self.regime, allowed=allowed)
        chosen, source = taught, "teacher"
        if self.mode == "learned" and self.policy is not None:
            try:
                feats = state.features()
                if self.explore:
                    from random import Random

                    rng = Random(f"{self.seed}|{state.step}|{len(self.trace)}")
                    index = self.policy.sample(feats, allowed, rng)
                else:
                    index = self.policy.greedy(feats, allowed)
                if allowed[index]:
                    chosen, source = index, "learned"
            except Exception:  # noqa: BLE001 - the teacher is the safe fallback
                chosen, source = taught, "fallback"
        self.trace.append(
            {
                "step": state.step,
                "features": state.features(),
                "mask": allowed,
                "action": chosen,
                "teacher_action": taught,
                "source": source,
                "tokens": sum(
                    costs.get((b, o), 0)
                    for b, o in zip(("system", "goal", "memory"), ACTIONS[chosen])
                ),
            }
        )
        return ACTIONS[chosen]


def new_policy(seed: int = 0):
    from random import Random

    from .rl.policy import LinearSoftmaxPolicy

    rng = Random(seed)
    return LinearSoftmaxPolicy(
        weights=[
            [rng.uniform(-0.05, 0.05) for _ in range(STATE_DIM)]
            for _ in range(N_ACTIONS)
        ],
        bias=[0.0] * N_ACTIONS,
        state_dim=STATE_DIM,
        n_actions=N_ACTIONS,
    )


def load_policy(path: Path):
    import json

    from .rl.policy import LinearSoftmaxPolicy

    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("kind") != "baham_context_policy_v1":
        raise ValueError(f"not a context-controller checkpoint: {path}")
    return LinearSoftmaxPolicy(
        weights=data["weights"],
        bias=data["bias"],
        state_dim=STATE_DIM,
        n_actions=N_ACTIONS,
    )


def save_policy(policy, path: Path, *, meta: dict[str, Any] | None = None) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "baham_context_policy_v1",
        "features": list(FEATURES),
        "actions": [list(a) for a in ACTIONS],
        "weights": policy.weights,
        "bias": policy.bias,
        "meta": meta or {},
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
