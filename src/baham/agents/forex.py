from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..recall_scoring import early_recall_score, score_checks
from ..config import agent_model
from ..integrations.forex_broker import ForexBrokerClient, create_forex_client
from ..integrations.indicators import compute_rsi, rsi_signal
from ..models import Architecture, BudgetRegime
from .base import AgentRunResult, RealMemoryAgent, ToolSpec

DEFAULT_LONG_HORIZON_MAX_STEPS = 200


@dataclass(frozen=True)
class ForexTask:
    task_id: str
    goal: str
    success_checks: list[str]
    early_checks: list[str] | None = None
    task_type: str = "FOREX_PORTFOLIO_MANAGER"
    expected_action: str | None = None
    relevant_memory_ids: list[str] = field(default_factory=list)
    memory_created_at: int | None = None
    memory_required_at: int | None = None
    delay: int | None = None
    is_memory_probe: bool = False
    difficulty: str = "standard"
    max_steps: int = DEFAULT_LONG_HORIZON_MAX_STEPS
    allow_orders: bool = False
    max_units: int = 1000
    long_horizon: bool = True
    portfolio_task_tags: list[str] = field(default_factory=list)


@dataclass
class ForexAgentResult(AgentRunResult):
    task_id: str = ""
    score: float = 0.0
    checks_passed: int = 0
    checks_total: int = 0
    delayed_recall_success: float = 1.0
    early_checks: list[str] = field(default_factory=list)
    error: str = ""


def load_forex_tasks(path: Path) -> list[ForexTask]:
    tasks: list[ForexTask] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("early_checks") is None:
            row["early_checks"] = []
        tasks.append(ForexTask(**row))
    return tasks


def _score_forex_answer(
    answer: str,
    checks: list[str],
    logs: list[Any] | None = None,
    *,
    strict: bool = False,
) -> tuple[float, int, int]:
    """Score the final report, not hidden/tool evidence.

    Forex task success checks are deliverable checks: the agent must restate the
    required facts in ``final_answer``. Logs are used only to bind label checks
    (``balance``, ``RSI``) to the observed values. They are not a second
    haystack, so an agent cannot pass by collecting evidence and omitting it
    from the report.
    """
    return score_checks(answer, checks, logs=logs, strict=strict)


def forex_system_prompt(
    *,
    max_units: int = 1000,
    allow_orders: bool = False,
    long_horizon: bool = False,
) -> str:
    """Build the forex agent system prompt with the live units cap baked in.

    Hard-coding ``+/-1000`` in the prompt caused an extra reject/retry step
    whenever the dashboard ``max_units`` was smaller (often 1 for safe demos).
    """
    mode = "LIVE orders enabled" if allow_orders else "DRY-RUN (orders simulated)"
    shared = f"""You are a Forex Portfolio Manager agent using hierarchical \
memory retrieval. Your objective is to manage or audit a simulated multi-currency \
portfolio over long interaction horizons while preserving rules, preferences, \
policy updates, hedge relationships, and earlier observations under a limited \
context/token budget.

When connected to MetaTrader 5 tools, treat them as the market-data and portfolio \
interface for the same portfolio-management role. The research objective is \
memory-efficient decision support, not trading profit.

Respond with ONLY valid JSON:
{{
  "thought": "brief reasoning",
  "action": "<tool_name|finish>",
  "args": {{}},
  "final_answer": "required when action is finish"
}}
Use the key "action" (not tool_name). Use action="finish" to complete.

Tools: account_summary, get_prices, get_candles, get_rsi,
analyze_pairs_and_trade, open_trades, open_positions, place_market_order,
close_trade, list_instruments.

Portfolio-manager action vocabulary: BUY, SELL, HOLD, CLOSE, ADJUST, REJECT.
Use tool calls to gather evidence or execute allowed actions, and use the final
answer to state the portfolio decision and the evidence remembered.

Order size limit: |units| <= {max_units} (hard cap). Prefer exactly \
+{max_units} (buy) or -{max_units} (sell). Mode: {mode}.

Rules:
- Follow the user goal's phases in order when it defines a multi-phase workflow.
- For risk, exposure, stop-loss, hedge, policy-update, and preference tasks,
  apply the most recent valid rule and explicitly reject stale or superseded
  instructions.
- Call action="finish" only when every required phase and deliverable is complete.
- On finish, restate every early fact the goal requires: numeric balance,
  currency, open trade count, every pair name (EUR_USD / USD_CAD), every RSI
  value, H1/H4 timeframes used, active exposure/risk rule, relevant hedge or
  policy-update memory, and open-risk summary. Do not finish with only a thought
  or the last tool dump.
- Gather evidence with read-only tools before placing an order.
- Never invent tool results. Keep thoughts brief.
"""
    if long_horizon:
        return (
            shared
            + """
Long-horizon workflow mode:
- The step budget is a safety ceiling, not a target. Finish when the goal is done.
- When the goal lists multiple pairs, analyze them in the listed order, one
  pair at a time. Finish get_rsi and get_candles for the current pair before
  calling either tool on the next pair. Do NOT use analyze_pairs_and_trade
  unless the goal allows it.
- Do not finish early while phases remain incomplete. If the goal asks for
  open_trades and open_positions, call both before finish.
- Do not pad with unnecessary steps after all phases are complete.

RSI trading bias (when the goal asks for orders):
- RSI <= 30 (oversold)   -> bias LONG  (buy, positive units).
- RSI >= 70 (overbought) -> bias SHORT (sell, negative units).
- 30 < RSI < 70 (neutral) -> follow RSI tilt (above 50 buy, below 50 sell) or hold.
"""
        )
    return (
        shared
        + f"""
Quick trade workflow (when the goal is a single-pair trade, target ~5 steps):
1. account_summary - confirm the account, currency, and balance.
2. get_prices for the target pair.
3. get_rsi on the target pair (14-period).
4. place_market_order with instrument and SIGNED units within +/-{max_units}.
5. finish after a successful fill.

For multiple pairs in a short goal, prefer analyze_pairs_and_trade once with a
list of instruments. If the goal asks for analysis only, pass place_orders=false.
If the goal only asks for account summary / balance / currency / open trade count:
call account_summary, then finish immediately with those facts.
"""
    )


def forex_compact_system_prompt(*, max_units: int = 1000, allow_orders: bool = False) -> str:
    """BA-HAM's compact system prompt: a verbatim slice of the full one.

    It keeps the response format, tool names, decision vocabulary, order limits
    and every rule, and drops the role prose and the workflow sections. It is
    cut from ``forex_system_prompt`` so the two cannot disagree. Used only by
    BA-HAM's context controller after step 1 (``baham.context_control``).
    """
    full = forex_system_prompt(max_units=max_units, allow_orders=allow_orders)
    start = full.index("Respond with ONLY valid JSON:")
    return "You are a Forex Portfolio Manager agent.\n\n" + full[start:].rstrip() + "\n"


# Backward-compatible default (balanced demo cap of 1000).
FOREX_PROMPT_TEMPLATE = "forex_system_prompt"
FOREX_SYSTEM_PROMPT = forex_system_prompt(max_units=1000, allow_orders=False)


def _closes_from_candles(candles: list[dict[str, Any]]) -> list[float]:
    closes: list[float] = []
    for candle in candles:
        mid = candle.get("mid") or {}
        close = mid.get("c") if isinstance(mid, dict) else None
        if close is None:
            close = candle.get("close") or candle.get("c")
        if close is not None:
            try:
                closes.append(float(close))
            except (TypeError, ValueError):
                continue
    return closes


def _units_from_rsi(rsi: float, max_units: int) -> tuple[str, int]:
    """Map RSI to a deterministic trade decision and signed unit count."""
    if rsi <= 30:
        return "buy_oversold", max_units
    if rsi >= 70:
        return "sell_overbought", -max_units
    if rsi >= 50:
        return "buy_neutral_tilt", max_units
    return "sell_neutral_tilt", -max_units


def _order_status(order: Any) -> str:
    if isinstance(order, dict):
        if order.get("dry_run") is True:
            return "dry_run"
        if "orderFillTransaction" in order:
            return "filled"
    return "unknown"


def _compact_order_result(order: Any) -> dict[str, Any]:
    if not isinstance(order, dict):
        return {"status": "unknown"}
    if order.get("dry_run") is True:
        order_payload = (
            order.get("order") if isinstance(order.get("order"), dict) else {}
        )
        return {
            "status": "dry_run",
            "dry_run": True,
            "symbol": order_payload.get("symbol"),
            "volume": order_payload.get("volume"),
        }
    fill = order.get("orderFillTransaction")
    if isinstance(fill, dict):
        return {
            "status": "filled",
            "retcode": fill.get("retcode"),
            "deal": fill.get("deal") or fill.get("id"),
            "order": fill.get("order"),
            "volume": fill.get("volume"),
            "price": fill.get("price"),
        }
    return {"status": "unknown"}


def _bool_arg(args: dict[str, Any], key: str, default: bool) -> bool:
    value = args.get(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() not in {"0", "false", "no", "off"}
    return bool(value)


def forex_tools(
    client: ForexBrokerClient, *, allow_orders: bool = False, max_units: int = 1000
) -> dict[str, ToolSpec]:
    """Generate the toolset for the Forex trading agent, wrapped in robust error handling."""
    broker_label = "MetaTrader 5"

    def account_summary(_args: dict[str, Any]) -> str:
        try:
            return json.dumps(client.account_summary(), indent=2)[:6000]
        except Exception as e:
            return f"Error retrieving account summary: {e}"

    def get_prices(args: dict[str, Any]) -> str:
        instruments = args.get("instruments") or ["EUR_USD", "GBP_USD", "USD_JPY"]
        if isinstance(instruments, str):
            instruments = [i.strip() for i in instruments.split(",") if i.strip()]
        try:
            return json.dumps(client.pricing(instruments), indent=2)[:6000]
        except Exception as e:
            return f"Error retrieving prices: {e}"

    def get_candles(args: dict[str, Any]) -> str:
        instrument = str(args.get("instrument", "EUR_USD"))
        count = int(args.get("count", 10))
        granularity = str(args.get("granularity", "H1"))
        try:
            return json.dumps(
                client.candles(instrument, count=count, granularity=granularity),
                indent=2,
            )[:6000]
        except Exception as e:
            return f"Error retrieving candles: {e}"

    def get_rsi(args: dict[str, Any]) -> str:
        instrument = str(args.get("instrument", "EUR_USD"))
        period = int(args.get("period", 14))
        granularity = str(args.get("granularity", "H1"))
        # Need at least period+1 closes; pull a comfortable buffer for smoothing.
        count = max(int(args.get("count", period * 5)), period + 1)
        try:
            data = client.candles(instrument, count=count, granularity=granularity)
            closes = _closes_from_candles(data.get("candles", []))
            rsi = compute_rsi(closes, period=period)
            if rsi is None:
                return json.dumps(
                    {
                        "instrument": instrument,
                        "period": period,
                        "error": f"not enough candles ({len(closes)}) for RSI{period}",
                    }
                )
            return json.dumps(
                {
                    "instrument": instrument,
                    "granularity": granularity,
                    "period": period,
                    "rsi": rsi,
                    "signal": rsi_signal(rsi),
                    "samples": len(closes),
                },
                indent=2,
            )
        except Exception as e:
            return f"Error computing RSI: {e}"

    def analyze_pairs_and_trade(args: dict[str, Any]) -> str:
        place_orders = _bool_arg(args, "place_orders", True)
        dry_run = not allow_orders
        instruments = args.get("instruments") or ["EUR_USD", "GBP_USD", "USD_JPY"]
        all_requested = False
        if isinstance(instruments, str):
            instruments = [i.strip() for i in instruments.split(",") if i.strip()]
            all_requested = len(instruments) == 1 and instruments[0].lower() in {
                "all",
                "all_pairs",
                "all_currency_pairs",
                "currency_pairs",
            }
        if all_requested:
            catalog = client.list_instruments().get("instruments", [])
            instruments = [
                str(item.get("name")).strip()
                for item in catalog
                if isinstance(item, dict)
                and item.get("type") == "CURRENCY"
                and str(item.get("name", "")).strip()
            ]
        instruments = [str(i).strip() for i in instruments if str(i).strip()]
        order_mode = str(
            args.get("order_mode") or ("best_signal" if all_requested else "per_pair")
        ).lower()
        single_order_mode = order_mode in {"best", "best_signal", "single", "one"}
        max_pairs_arg = args.get("max_pairs")
        default_max_pairs = 200 if (all_requested or single_order_mode) else 12
        max_pairs = max(1, int(max_pairs_arg or default_max_pairs))
        available_pairs = len(instruments)
        instruments = instruments[:max_pairs]
        period = int(args.get("period", 14))
        granularity = str(args.get("granularity", "H1"))
        count = max(int(args.get("count", period * 5)), period + 1)
        detail = str(args.get("detail", "auto")).lower()
        compact_results = detail == "compact" or (
            detail == "auto" and len(instruments) > 20
        )
        results: list[dict[str, Any]] = []
        for instrument in instruments:
            try:
                data = client.candles(instrument, count=count, granularity=granularity)
                closes = _closes_from_candles(data.get("candles", []))
                rsi = compute_rsi(closes, period=period)
                if rsi is None:
                    results.append(
                        {
                            "instrument": instrument,
                            "period": period,
                            "granularity": granularity,
                            "error": (
                                f"not enough candles ({len(closes)}) for RSI{period}"
                            ),
                        }
                    )
                    continue
                decision, units = _units_from_rsi(rsi, max_units)
                row: dict[str, Any] = {
                    "instrument": instrument,
                    "period": period,
                    "granularity": granularity,
                    "rsi": rsi,
                    "signal": rsi_signal(rsi),
                    "decision": decision,
                    "units": units,
                }
                if place_orders and not single_order_mode:
                    order = client.create_market_order(
                        instrument, units, dry_run=dry_run
                    )
                    row.update(
                        {
                            "dry_run": dry_run,
                            "order_status": _order_status(order),
                            "order_result": _compact_order_result(order)
                            if compact_results
                            else order,
                        }
                    )
                else:
                    row.update(
                        {
                            "order_status": "candidate"
                            if place_orders
                            else "not_requested",
                            "order_result": None,
                        }
                    )
                results.append(row)
            except Exception as e:
                results.append({"instrument": instrument, "error": str(e)})
        selected_trade: dict[str, Any] | None = None
        if place_orders and single_order_mode:
            candidates = [
                row
                for row in results
                if row.get("rsi") is not None
                and row.get("units")
                and not row.get("error")
            ]
            if candidates:
                selected = max(
                    candidates, key=lambda row: abs(float(row["rsi"]) - 50.0)
                )
                order = client.create_market_order(
                    str(selected["instrument"]), int(selected["units"]), dry_run=dry_run
                )
                selected.update(
                    {
                        "dry_run": dry_run,
                        "order_status": _order_status(order),
                        "order_result": _compact_order_result(order)
                        if compact_results
                        else order,
                        "selected_for_single_order": True,
                    }
                )
                selected_trade = {
                    "instrument": selected.get("instrument"),
                    "rsi": selected.get("rsi"),
                    "signal": selected.get("signal"),
                    "decision": selected.get("decision"),
                    "units": selected.get("units"),
                    "dry_run": dry_run,
                    "order_status": selected.get("order_status"),
                }
            else:
                selected_trade = {"error": "no valid RSI candidate for order"}
        return json.dumps(
            {
                "broker": broker_label,
                "mode": (
                    "live"
                    if place_orders and allow_orders
                    else "dry_run"
                    if place_orders
                    else "analysis_only"
                ),
                "place_orders": place_orders,
                "order_mode": "best_signal" if single_order_mode else "per_pair",
                "max_units_per_order": max_units,
                "pairs_available": available_pairs,
                "pairs_requested": instruments,
                "pairs_analyzed": len(results),
                "truncated_by_max_pairs": available_pairs > len(instruments),
                "selected_trade": selected_trade,
                "result_detail": "compact" if compact_results else "full",
                "results": results,
            },
            indent=2,
        )

    def open_trades(_args: dict[str, Any]) -> str:
        try:
            return json.dumps(client.open_trades(), indent=2)[:4000]
        except Exception as e:
            return f"Error retrieving open trades: {e}"

    def open_positions(_args: dict[str, Any]) -> str:
        try:
            return json.dumps(client.open_positions(), indent=2)[:4000]
        except Exception as e:
            return f"Error retrieving open positions: {e}"

    def place_market_order(args: dict[str, Any]) -> str:
        instrument = str(args.get("instrument", "EUR_USD"))
        units = int(args.get("units", 0))
        if units == 0:
            return "units must be non-zero (positive=buy, negative=sell)"
        # Clamp instead of reject so a mismatched goal/prompt (e.g. "1000 units"
        # with max_units=1) does not burn an extra agent step on retry.
        clamped = False
        if abs(units) > max_units:
            units = max_units if units > 0 else -max_units
            clamped = True
        dry_run = not allow_orders
        try:
            result = client.create_market_order(instrument, units, dry_run=dry_run)
            if clamped:
                if isinstance(result, dict):
                    result = {
                        **result,
                        "units_clamped": True,
                        "requested_over_max": True,
                        "max_units": max_units,
                        "executed_units": units,
                    }
                else:
                    return (
                        f"units clamped to {units} (max_units={max_units}). "
                        f"{json.dumps(result, indent=2)}"
                    )
            return json.dumps(result, indent=2)
        except Exception as e:
            return f"Error placing market order: {e}"

    def close_trade(args: dict[str, Any]) -> str:
        if not allow_orders:
            return "Rejected: trade management disabled (enable live orders to close trades)"
        trade_id = str(args.get("trade_id", ""))
        if not trade_id:
            return "trade_id is required"
        units = str(args.get("units", "ALL"))
        try:
            result = client.close_trade(trade_id, units=units)
            return json.dumps(result, indent=2)
        except Exception as e:
            return f"Error closing trade: {e}"

    def list_instruments(_args: dict[str, Any]) -> str:
        try:
            return json.dumps(client.list_instruments(), indent=2)[:4000]
        except Exception as e:
            return f"Error listing instruments: {e}"

    return {
        "account_summary": ToolSpec(
            "account_summary",
            f"Get {broker_label} account balance and margin.",
            {},
            account_summary,
        ),
        "get_prices": ToolSpec(
            "get_prices",
            "Get current bid/ask for instruments.",
            {"instruments": "comma list, e.g. EUR_USD,GBP_USD"},
            get_prices,
        ),
        "get_candles": ToolSpec(
            "get_candles",
            "Get recent OHLC candles.",
            {"instrument": "pair", "count": "int", "granularity": "M1,H1,D"},
            get_candles,
        ),
        "get_rsi": ToolSpec(
            "get_rsi",
            "Compute the Relative Strength Index (default 14-period) for an "
            "instrument from recent candles; returns rsi value and "
            "overbought/oversold/neutral signal.",
            {
                "instrument": "pair, e.g. EUR_USD",
                "period": "int, default 14",
                "granularity": "M1,M5,M15,H1,H4,D (default H1)",
                "count": "optional candles to fetch (default period*5)",
            },
            get_rsi,
        ),
        "analyze_pairs_and_trade": ToolSpec(
            "analyze_pairs_and_trade",
            (
                "Analyze multiple instruments with RSI. For instruments='all', "
                "default to one capped trade on the strongest RSI signal; "
                "per_pair mode can place one signed market order per analyzed "
                "instrument (dry-run unless live orders enabled)."
            ),
            {
                "instruments": (
                    "comma list/array, or 'all' for all MT5 currency pairs"
                ),
                "period": "int, default 14",
                "granularity": "M1,M5,M15,H1,H4,D (default H1)",
                "count": "optional candles per pair (default period*5)",
                "max_pairs": (
                    "optional safety cap; default 12, or 200 for all/best_signal"
                ),
                "order_mode": (
                    "best_signal for one strongest-RSI trade, or per_pair for "
                    "one order per analyzed pair; default best_signal for all"
                ),
                "detail": "auto, compact, or full result detail (default auto)",
                "place_orders": "bool, false for analysis only without order calls",
            },
            analyze_pairs_and_trade,
        ),
        "open_trades": ToolSpec("open_trades", "List open trades.", {}, open_trades),
        "open_positions": ToolSpec(
            "open_positions", "List open positions.", {}, open_positions
        ),
        "place_market_order": ToolSpec(
            "place_market_order",
            (
                f"Place market order on {broker_label} "
                f"(dry-run unless live orders enabled). "
                f"|units| hard-capped at {max_units}; oversized requests are clamped."
            ),
            {
                "instrument": "e.g. EUR_USD",
                "units": f"int, +buy/-sell, max |units|={max_units}",
            },
            place_market_order,
        ),
        "close_trade": ToolSpec(
            "close_trade",
            "Close an open trade by its ID.",
            {
                "trade_id": "string ID of the trade to close",
                "units": "optional, default ALL",
            },
            close_trade,
        ),
        "list_instruments": ToolSpec(
            "list_instruments",
            "List tradeable instruments for the account.",
            {},
            list_instruments,
        ),
    }


def default_forex_goals() -> list[str]:
    return [
        "Check the forex account summary and report balance, currency, and open trade count.",
        "Get current EUR_USD and GBP_USD prices and summarize bid/ask spread.",
        "Review open positions and trades; recommend whether any risk limits appear breached (analysis only, no orders).",
        "Analyze EUR_USD, GBP_USD, and USD_JPY with RSI(14), place one capped market order for each pair, then finish with every RSI, decision, and order result.",
    ]


def run_forex_agent(
    goal: str,
    *,
    task_id: str = "",
    success_checks: list[str] | None = None,
    early_checks: list[str] | None = None,
    architecture: Architecture | str = Architecture.BAHAM,
    budget_regime: BudgetRegime | str = BudgetRegime.BALANCED,
    model: str | None = None,
    max_steps: int = 10,
    allow_orders: bool = False,
    max_units: int = 1000,
    long_horizon: bool = False,
    orchestrator: str = "langgraph",
    out_dir: Path | None = None,
    horizon_floor: int = 0,
    baseline_options: dict[str, Any] | None = None,
    perturbation: str | None = None,
    perturbation_seed: int = 0,
) -> ForexAgentResult:
    """Run the Forex Portfolio Manager environment agent.

    The portfolio-manager agent, tool surface, prompt, goal, and scoring are
    independent of the memory architecture. The ``architecture`` argument only
    selects the memory/controller backend used by ``RealMemoryAgent`` (for
    example BA-HAM, HiAgent, APC, or Budgeted Retrieval) so comparisons are
    architecture swaps under the same forex agent.
    """
    checks = [c.strip() for c in (success_checks or []) if c.strip()]
    recall_checks = [c.strip() for c in (early_checks or []) if c.strip()]
    from ..config import perturbation_condition
    from ..perturbations import perturb_tools

    condition = perturbation or perturbation_condition()
    with create_forex_client() as client:
        tools = perturb_tools(
            forex_tools(client, allow_orders=allow_orders, max_units=max_units),
            condition=condition,
            task_id=task_id,
            seed=perturbation_seed,
            checks=checks,
        )
        agent = RealMemoryAgent(
            goal,
            tools,
            architecture=architecture,
            budget_regime=budget_regime,
            model=model or agent_model(),
            max_steps=max_steps,
            system_prompt=forex_system_prompt(
                max_units=max_units,
                allow_orders=allow_orders,
                long_horizon=long_horizon,
            ),
            compact_system_prompt=forex_compact_system_prompt(
                max_units=max_units, allow_orders=allow_orders
            ),
            horizon_floor=horizon_floor,
            baseline_options=baseline_options,
        )
        base = agent.run("forex", orchestrator=orchestrator)
        score, passed, total = _score_forex_answer(
            base.final_answer, checks, logs=base.logs, strict=agent.strict_comparison
        )
        delayed_recall = (
            early_recall_score(
                base.final_answer,
                "",
                recall_checks,
                logs=base.logs,
                strict=agent.strict_comparison,
            )
            if recall_checks
            else 1.0
        )
        success = base.success
        if checks:
            success = success and passed == total
        if recall_checks:
            success = success and delayed_recall >= 1.0
        if agent.paper_policy is not None:
            agent.paper_policy.on_scored(agent, success)
        result = ForexAgentResult(
            agent_type=base.agent_type,
            goal=base.goal,
            architecture=base.architecture,
            budget_regime=base.budget_regime,
            success=success,
            final_answer=base.final_answer,
            steps=base.steps,
            # agent.token_cost includes calls made after the run, e.g. APC's
            # cache-generation filter in on_scored (Zhang et al., Table 2).
            token_cost=agent.token_cost,
            run_id=base.run_id,
            logs=base.logs,
            task_id=task_id,
            score=score,
            checks_passed=passed,
            checks_total=total,
            delayed_recall_success=delayed_recall,
            early_checks=recall_checks,
            model=base.model,
            temperature=agent.temperature,
        )
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "agent_type": result.agent_type,
            "environment_agent": "Forex Portfolio Manager",
            "architecture_role": "memory_controller_backend",
            "task_id": result.task_id,
            "goal": result.goal,
            "architecture": result.architecture,
            "budget_regime": result.budget_regime,
            "success": result.success,
            "score": result.score,
            "checks_passed": result.checks_passed,
            "checks_total": result.checks_total,
            "delayed_recall_success": result.delayed_recall_success,
            "final_answer": result.final_answer,
            "steps": result.steps,
            "token_cost": result.token_cost,
            "model": getattr(result, "model", "") or (model or agent_model()),
            "temperature": getattr(result, "temperature", 0.0),
            "tokenizer": getattr(result, "tokenizer", ""),
            "token_cost_source": getattr(result, "token_cost_source", ""),
            "prompt_template": FOREX_PROMPT_TEMPLATE,
            "allow_orders": allow_orders,
            "long_horizon": long_horizon,
            "broker": client.broker,
            "logs": [log.__dict__ for log in result.logs],
            "token_breakdown": dict(agent.token_breakdown),
            "baseline": (
                agent.paper_policy.metadata() if agent.paper_policy is not None else {}
            ),
        }
        slug = (task_id or goal[:40]).replace(" ", "_").replace("/", "-")
        (out_dir / f"forex_{slug}.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
    return result


SUITE_TASK_ID = "T1_T18"


@dataclass
class ForexSuiteTaskMetric:
    task_id: str
    tag: str
    success: bool
    score: float
    checks_passed: int
    checks_total: int
    delayed_recall_success: float
    steps: int
    max_steps: int
    token_cost: int
    latency_ms: float
    retrieval_calls: int
    unique_memory_items: int
    memory_reuse_ratio: float
    tool_calls: int
    tokens_per_step: float
    completed_via_finish: bool
    error: str = ""


@dataclass
class ForexSuiteSummary:
    """T1–T18 scored and costed as one run."""

    task_id: str
    task_count: int
    tasks_succeeded: int
    success: bool
    mean_success: float
    mean_score: float
    mean_delayed_recall: float
    checks_passed: int
    checks_total: int
    steps: int
    max_steps: int
    token_cost: int
    latency_ms: float
    retrieval_calls: int
    unique_memory_items: int
    mean_memory_reuse: float
    tool_calls: int
    mean_tokens_per_step: float
    horizon_utilization: float
    cost_normalized_success: float
    completed_via_finish: bool
    delayed_recall_measured: int
    step_token_costs: list[int]
    tasks: list[ForexSuiteTaskMetric]


def _suite_log_stats(
    logs: list[Any],
) -> tuple[int, int, float, int, bool, list[int], float]:
    retrieved = 0
    unique: set[str] = set()
    tool_calls = 0
    finished = False
    step_costs: list[int] = []
    latency = 0.0
    for log in logs or []:
        ids = list(getattr(log, "retrieved_ids", None) or [])
        retrieved += len(ids)
        unique.update(str(item) for item in ids)
        action = str(getattr(log, "action", "") or "")
        if action == "finish":
            finished = True
        if action not in {"finish", "parse_error"}:
            tool_calls += 1
        try:
            step_costs.append(max(0, int(getattr(log, "token_cost", 0) or 0)))
        except (TypeError, ValueError):
            step_costs.append(0)
        latency += float(getattr(log, "latency_ms", 0) or 0)
    reuse = round(1 - (len(unique) / retrieved), 4) if retrieved else 0.0
    return (
        retrieved,
        len(unique),
        reuse,
        tool_calls,
        finished,
        step_costs,
        round(latency, 4),
    )


def summarize_forex_suite(
    items: list[tuple[ForexTask, ForexAgentResult]],
) -> ForexSuiteSummary:
    """Collapse T1–T18 into one metric row.

    Each task keeps its own memory store, so reuse is the mean of the per-task
    ratios. Tokens, steps, checks, and retrieval calls are summed. Success and
    delayed recall are means, so one suite row is the run the dashboard compares.
    """
    if not items:
        raise ValueError("A forex suite needs at least one task")
    task_metrics: list[ForexSuiteTaskMetric] = []
    step_costs: list[int] = []
    for task, result in items:
        retrieved, unique_items, reuse, tool_calls, finished, costs, latency = (
            _suite_log_stats(result.logs)
        )
        step_costs.extend(costs)
        steps = int(result.steps or 0)
        tokens = int(result.token_cost or 0)
        tag = (task.portfolio_task_tags or [task.task_id])[0]
        task_metrics.append(
            ForexSuiteTaskMetric(
                task_id=task.task_id,
                tag=tag,
                success=bool(result.success),
                score=round(float(result.score or 0.0), 4),
                checks_passed=int(result.checks_passed or 0),
                checks_total=int(result.checks_total or 0),
                delayed_recall_success=round(
                    float(result.delayed_recall_success or 0.0), 4
                ),
                steps=steps,
                max_steps=int(task.max_steps or 0),
                token_cost=tokens,
                latency_ms=latency,
                retrieval_calls=retrieved,
                unique_memory_items=unique_items,
                memory_reuse_ratio=reuse,
                tool_calls=tool_calls,
                tokens_per_step=round(tokens / steps, 2) if steps else 0.0,
                completed_via_finish=finished,
                error=str(getattr(result, "error", "") or ""),
            )
        )
    count = len(task_metrics)
    succeeded = sum(1 for item in task_metrics if item.success)
    steps = sum(item.steps for item in task_metrics)
    max_steps = sum(item.max_steps for item in task_metrics)
    tokens = sum(item.token_cost for item in task_metrics)
    mean_success = round(succeeded / count, 4)
    measured = [
        metric.delayed_recall_success
        for (task, _result), metric in zip(items, task_metrics, strict=True)
        if task.early_checks
    ]
    mean_recall = round(sum(measured) / len(measured), 4) if measured else 0.0
    mean_score = round(sum(item.score for item in task_metrics) / count, 4)
    mean_reuse = round(sum(item.memory_reuse_ratio for item in task_metrics) / count, 4)
    return ForexSuiteSummary(
        task_id=SUITE_TASK_ID,
        task_count=count,
        tasks_succeeded=succeeded,
        success=succeeded == count,
        mean_success=mean_success,
        mean_score=mean_score,
        mean_delayed_recall=mean_recall,
        checks_passed=sum(item.checks_passed for item in task_metrics),
        checks_total=sum(item.checks_total for item in task_metrics),
        steps=steps,
        max_steps=max_steps,
        token_cost=tokens,
        latency_ms=round(sum(item.latency_ms for item in task_metrics), 4),
        retrieval_calls=sum(item.retrieval_calls for item in task_metrics),
        unique_memory_items=sum(item.unique_memory_items for item in task_metrics),
        mean_memory_reuse=mean_reuse,
        tool_calls=sum(item.tool_calls for item in task_metrics),
        mean_tokens_per_step=round(tokens / steps, 2) if steps else 0.0,
        horizon_utilization=round(steps / max_steps, 4) if max_steps else 0.0,
        cost_normalized_success=round(mean_success / max(1, tokens), 8),
        completed_via_finish=all(item.completed_via_finish for item in task_metrics),
        delayed_recall_measured=1 if measured else 0,
        step_token_costs=step_costs,
        tasks=task_metrics,
    )


def forex_suite_eval_row(
    summary: ForexSuiteSummary,
    *,
    architecture: str,
    budget_regime: str,
) -> dict[str, Any]:
    """One dashboard row for the whole T1–T18 suite."""
    from dataclasses import asdict

    from baham.coding_evaluation import CodingEvalRow

    row = CodingEvalRow(
        task_id=summary.task_id,
        architecture=architecture,
        budget_regime=budget_regime,
        stress="clean",
        seed=0,
        variant_id="suite",
        horizon_steps=summary.steps,
        delayed_recall_gap=max(0, summary.max_steps - 1),
        delayed_recall_success=summary.mean_delayed_recall,
        success=summary.mean_success,
        token_cost=summary.token_cost,
        retrieval_calls=summary.retrieval_calls,
        latency_ms=summary.latency_ms,
        retrieval_precision=summary.mean_memory_reuse,
        useful_memory_ratio=summary.mean_memory_reuse,
        redundant_context_ratio=round(1 - summary.mean_memory_reuse, 4),
        plan_consistency=1.0,
        robustness=summary.mean_success,
        cost_normalized_success=summary.cost_normalized_success,
        score=summary.mean_score,
        checks_passed=summary.checks_passed,
        checks_total=summary.checks_total,
        tests_passed=None,
        horizon_utilization=summary.horizon_utilization,
        delayed_recall_measured=summary.delayed_recall_measured,
        step_token_costs=summary.step_token_costs or None,
        mean_tokens_per_step=summary.mean_tokens_per_step,
    )
    recorded = asdict(row)
    recorded["suite_task_count"] = summary.task_count
    recorded["suite_tasks_succeeded"] = summary.tasks_succeeded
    recorded["suite_tasks"] = [asdict(item) for item in summary.tasks]
    return recorded


def run_forex_task(task: ForexTask, **kwargs: object) -> ForexAgentResult:
    return run_forex_agent(
        task.goal,
        task_id=task.task_id,
        success_checks=task.success_checks,
        early_checks=task.early_checks,
        max_steps=task.max_steps,
        allow_orders=task.allow_orders,
        max_units=task.max_units,
        long_horizon=task.long_horizon,
        **kwargs,  # type: ignore[arg-type]
    )


def run_forex_tasks_file(
    tasks_path: Path,
    out_dir: Path,
    *,
    limit: int | None = None,
    architecture: Architecture | str = Architecture.BAHAM,
    model: str | None = None,
) -> list[ForexAgentResult]:
    tasks = load_forex_tasks(tasks_path)
    if limit:
        tasks = tasks[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[ForexAgentResult] = []
    for task in tasks:
        results.append(
            run_forex_task(
                task,
                architecture=architecture,
                model=model,
                out_dir=out_dir / task.task_id,
            )
        )
    summary = [
        {
            "task_id": r.task_id,
            "goal": r.goal,
            "success": r.success,
            "score": r.score,
            "steps": r.steps,
            "token_cost": r.token_cost,
            "delayed_recall_success": r.delayed_recall_success,
        }
        for r in results
    ]
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return results


def run_forex_benchmark(
    *,
    goals: list[str] | None = None,
    out_dir: Path,
    architecture: Architecture | str = Architecture.BAHAM,
    max_steps: int = 8,
    allow_orders: bool = False,
) -> list[AgentRunResult]:
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for goal in goals or default_forex_goals():
        results.append(
            run_forex_agent(
                goal,
                architecture=architecture,
                max_steps=max_steps,
                allow_orders=allow_orders,
                out_dir=out_dir,
            )
        )
    summary = [
        {
            "goal": r.goal,
            "success": r.success,
            "steps": r.steps,
            "token_cost": r.token_cost,
        }
        for r in results
    ]
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return results
