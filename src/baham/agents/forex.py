from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import agent_model
from ..integrations.forex_broker import ForexBrokerClient, create_forex_client
from ..integrations.indicators import compute_rsi, rsi_signal
from ..models import Architecture, BudgetRegime
from .base import AgentRunResult, RealMemoryAgent, ToolSpec


def forex_system_prompt(*, max_units: int = 1000, allow_orders: bool = False) -> str:
    """Build the forex agent system prompt with the live units cap baked in.

    Hard-coding ``+/-1000`` in the prompt caused an extra reject/retry step
    whenever the dashboard ``max_units`` was smaller (often 1 for safe demos).
    """
    mode = "LIVE orders enabled" if allow_orders else "DRY-RUN (orders simulated)"
    return f"""You are an autonomous forex trading agent using MetaTrader 5 \
with hierarchical memory retrieval.

Respond with ONLY valid JSON:
{{
  "thought": "brief reasoning",
  "action": "<tool_name|finish>",
  "args": {{}},
  "final_answer": "required when action is finish"
}}
Use the key "action" (not tool_name). Use action="finish" to complete.

Tools: account_summary, get_prices, get_candles, get_rsi, open_trades,
open_positions, place_market_order, close_trade, list_instruments.

Order size limit: |units| <= {max_units} (hard cap). Prefer exactly \
+{max_units} (buy) or -{max_units} (sell). Mode: {mode}.

To analyze a pair and place a trade, keep the loop short (target 5 steps):
1. account_summary - confirm the account, currency, and balance.
2. get_prices for the target pair.
3. get_rsi on the target pair (14-period):
   - RSI <= 30 (oversold)   -> bias LONG  (buy, positive units).
   - RSI >= 70 (overbought) -> bias SHORT (sell, negative units).
   - 30 < RSI < 70 (neutral) -> if the goal demands a trade, follow the RSI tilt
     (above 50 buy, below 50 sell); otherwise hold and explain.
4. place_market_order with instrument and SIGNED units within +/-{max_units}.
   Do NOT request more than {max_units} units (the tool clamps oversized requests).
5. finish immediately after a successful fill. open_trades is optional only if
   the fill result is unclear. Do not add extra verification steps.

Rules:
- Match tools to the goal. If the goal only asks for account summary / balance /
  currency / open trade count: call account_summary, then finish immediately
  with those facts. Do NOT call get_prices, get_rsi, or place orders unless the
  goal explicitly asks to analyze a pair or trade.
- On finish, restate every early fact the goal requires (e.g. numeric balance,
  currency, open trade count, RSI, decision). Do not finish with only the last
  tool dump.
- Gather evidence with read-only tools before placing an order.
- Never invent tool results. Keep thoughts brief. Minimize steps.
"""


# Backward-compatible default (balanced demo cap of 1000).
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
    ]


def run_forex_agent(
    goal: str,
    *,
    architecture: Architecture | str = Architecture.BAHAM,
    budget_regime: BudgetRegime | str = BudgetRegime.BALANCED,
    model: str | None = None,
    max_steps: int = 10,
    allow_orders: bool = False,
    max_units: int = 1000,
    orchestrator: str = "langgraph",
    out_dir: Path | None = None,
) -> AgentRunResult:
    with create_forex_client() as client:
        agent = RealMemoryAgent(
            goal,
            forex_tools(client, allow_orders=allow_orders, max_units=max_units),
            architecture=architecture,
            budget_regime=budget_regime,
            model=model or agent_model(),
            max_steps=max_steps,
            system_prompt=forex_system_prompt(
                max_units=max_units, allow_orders=allow_orders
            ),
        )
        result = agent.run("forex", orchestrator=orchestrator)
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "agent_type": result.agent_type,
            "goal": result.goal,
            "architecture": result.architecture,
            "budget_regime": result.budget_regime,
            "success": result.success,
            "final_answer": result.final_answer,
            "steps": result.steps,
            "token_cost": result.token_cost,
            "allow_orders": allow_orders,
            "broker": client.broker,
            "logs": [log.__dict__ for log in result.logs],
        }
        slug = goal[:40].replace(" ", "_").replace("/", "-")
        (out_dir / f"forex_{slug}.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
    return result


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
