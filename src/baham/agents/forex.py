from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import agent_model
from ..integrations.oanda import OandaClient
from ..models import Architecture, BudgetRegime
from .base import AgentRunResult, RealMemoryAgent, ToolSpec


def forex_tools(
    client: OandaClient, *, allow_orders: bool = False, max_units: int = 1000
) -> dict[str, ToolSpec]:
    """Generate the toolset for the Forex trading agent, wrapped in robust error handling."""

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
        if abs(units) > max_units:
            return f"Rejected: |units|={abs(units)} exceeds max_units={max_units}"
        dry_run = not allow_orders
        try:
            result = client.create_market_order(instrument, units, dry_run=dry_run)
            return json.dumps(result, indent=2)
        except Exception as e:
            return f"Error placing market order: {e}"

    def close_trade(args: dict[str, Any]) -> str:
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
            "Get OANDA account balance and margin.",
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
        "open_trades": ToolSpec("open_trades", "List open trades.", {}, open_trades),
        "open_positions": ToolSpec(
            "open_positions", "List open positions.", {}, open_positions
        ),
        "place_market_order": ToolSpec(
            "place_market_order",
            "Place market order on practice account (dry-run unless --live-orders).",
            {"instrument": "e.g. EUR_USD", "units": "int, +buy/-sell"},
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
        "Check the OANDA practice account summary and report balance, currency, and open trade count.",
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
    out_dir: Path | None = None,
) -> AgentRunResult:
    with OandaClient() as client:
        agent = RealMemoryAgent(
            goal,
            forex_tools(client, allow_orders=allow_orders, max_units=max_units),
            architecture=architecture,
            budget_regime=budget_regime,
            model=model or agent_model(),
            max_steps=max_steps,
        )
        result = agent.run("forex")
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
