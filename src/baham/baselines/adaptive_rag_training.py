"""In-domain training data for the Adaptive-RAG classifier (Jeong et al. 2024, §3.2, §4.4).

§4.4: the classifier is trained on queries sampled from the same datasets as
the test queries, disjoint from them. Our test queries are live forex steps
("goal + latest observation", raw MT5 tool JSON), so the training queries must
come from the same distribution. This module generates SYNTHETIC forex-style
episodes in the live format:

- **Goals** use the shared multi-phase style ("Phase A — ... Rule to carry to
  the end: ... Done when final_answer restates ..."), but their content,
  instruments, indicator settings, numeric values and rules come from pools
  defined here, not from ``data/tasks/long_horizon_forex.jsonl`` (T1–T18).
  ``tests/test_adaptive_rag_training.py`` enforces the disjointness: no shared
  instrument, no shared rule, and low word n-gram overlap with every T1–T18 goal.
- **Observations** are raw JSON in the exact shapes the MT5 tools return
  (``agents/forex.py`` + ``integrations/metatrader5.py``), with randomised
  values, plus the message shapes the STRICT comparison harness
  (``strict_comparison=True``) can still produce: the horizon-floor blocker,
  invalid JSON, unknown tool, tool error strings and the trade-management
  refusal. Strict mode has no steering rewrites, no auto-finish, no
  repeated-action rejection and no rule gate, so none of those appear.
- **Thoughts.** Every step carries the agent's stated ``thought`` (templated
  per action; with probability 0.35 it also names the next intended action),
  because the live query includes the last stated thought.
- **Horizons** span 5 to ~50 steps: long-watch episodes and monitoring padding
  put report steps many steps after the facts they need.

Each step carries the facts its decision needs (defined by the generator):
monitoring and fetch steps need nothing; an order step needs the pair's RSI
and bid; a close step needs the trade id; a finish attempt (blocked or final)
needs the report facts the goal lists. Facts are exact JSON fragments
(``"balance": "48213.55"``), so presence in a context is a substring test.

Labels follow §3.2 exactly as ``build_label`` implements it, with the live
policy's query (``step_query``: goal + last thought + latest observation),
passages (``split_passages``), record deduplication, in-context exclusion,
incremental BM25 index and newest-first IRCoT packing.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Callable

from .adaptive_rag import (
    BM25Index,
    classifier_query,
    record_key,
    split_passages,
    step_query,
)
from .adaptive_rag_classifier import TrainingExample, build_label

# -- pools (deliberately disjoint from the T1–T18 goals; enforced by tests) ------

INSTRUMENTS = (
    "AUD_NZD",
    "EUR_CHF",
    "GBP_CAD",
    "NZD_JPY",
    "CAD_CHF",
    "AUD_CAD",
    "GBP_CHF",
    "EUR_AUD",
    "CHF_JPY",
    "NZD_CAD",
    "EUR_NZD",
    "GBP_AUD",
    "AUD_CHF",
    "CAD_JPY",
    "NZD_CHF",
    "EUR_CAD",
)
PERIODS = (7, 9, 11, 21, 28)
GRANULARITIES = ("M15", "M30", "H4", "D")
WATCH_HORIZONS = (19, 23, 27, 31, 33, 37, 43, 47)
CURRENCIES = ("CHF", "AUD", "CAD", "NZD", "SGD")
RULE_TEMPLATES = (
    "never risk more than {pct} percent of NAV on one ticket",
    "keep at least {pips} pips between entries on the same cross",
    "no fresh orders while unrealized loss exceeds {loss} {cur}",
    "trim before adding on any cross that already has a position",
    "treat readings between {lo} and {hi} as no-signal",
    "close-only mode after the {hour}:00 fixing",
    "quote every spread in pips, never in price units",
    "a refused ticket is logged, never retried blind",
)
DESK_NAMES = (
    "Northgate",
    "Harbor",
    "Kestrel",
    "Meridian",
    "Juniper",
    "Basalt",
    "Larch",
    "Corvid",
)
FINISH_LINES = (
    "Do not finish before the last phase has run.",
    "Finish after the final phase only.",
    "Wrap up only once all phases have produced output.",
)

# -- harness message shapes (agents/base.py, agents/langgraph_runner.py) ----------


def horizon_blocker(floor: int, max_steps: int, step: int) -> str:
    """The strict harness's horizon-floor refusal (agents/base.py)."""
    return (
        f"Finish refused: the final report is accepted from step {floor} "
        f"of {max_steps}. This is step {step}."
    )


FOREX_TOOL_NAMES = (
    "account_summary",
    "get_prices",
    "get_candles",
    "get_rsi",
    "analyze_pairs_and_trade",
    "open_trades",
    "open_positions",
    "place_market_order",
    "close_trade",
    "list_instruments",
)


def unknown_tool(action: str) -> str:
    return f"Unknown tool '{action}'. Available: {', '.join(FOREX_TOOL_NAMES)}"


ERRORS = (
    "MT5 symbol tick unavailable",
    "bridge timeout after 30s",
    "connection reset by peer",
)
TRADE_MGMT_REFUSAL = (
    "Rejected: trade management disabled (enable live orders to close trades)"
)

# -- episode model ----------------------------------------------------------------


@dataclass
class SyntheticStep:
    """One agent step: the action taken, its observation, and what it needed."""

    action: str
    args: dict[str, Any]
    observation: str
    needed: list[str] = field(default_factory=list)
    # False for harness messages the live policy never stores (blocked finish,
    # parse error): on_observation is not called for them.
    stored: bool = True
    thought: str = ""


@dataclass
class SyntheticEpisode:
    family: str
    episode_id: str
    goal: str
    steps: list[SyntheticStep]
    max_steps: int = 0  # the run's step cap T, as in "Step t/T"


def _dump(obj: Any, limit: int = 6000) -> str:
    return json.dumps(obj, indent=2)[:limit]


def _frag(key: str, value: Any) -> str:
    """The JSON fragment ``"key": value`` exactly as json.dumps writes it."""
    return f'"{key}": {json.dumps(value)}'


def _decimals(inst: str) -> int:
    return 3 if "JPY" in inst else 5


def _symbol(inst: str) -> str:
    return inst.replace("_", "")


def _signal(rsi: float) -> str:
    if rsi >= 70:
        return "overbought"
    if rsi <= 30:
        return "oversold"
    return "neutral"


def _decision(rsi: float, max_units: int) -> tuple[str, int]:
    if rsi <= 30:
        return "buy_oversold", max_units
    if rsi >= 70:
        return "sell_overbought", -max_units
    if rsi >= 50:
        return "buy_neutral_tilt", max_units
    return "sell_neutral_tilt", -max_units


class Market:
    """Randomised MT5 state producing tool payloads in the live shapes."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.now = datetime(2027, 1, 1, tzinfo=UTC) + timedelta(
            minutes=rng.randrange(0, 525600)
        )
        self.currency = rng.choice(CURRENCIES)
        self.balance = round(rng.uniform(5_000, 250_000), 2)
        self.login = str(rng.randrange(50_000_000, 99_999_999))
        self.mid: dict[str, float] = {}
        self.trades: list[dict[str, Any]] = []
        self.max_units = rng.choice((1, 10, 100, 500, 2000))

    def tick(self) -> None:
        self.now += timedelta(minutes=self.rng.choice((1, 5, 15, 60)))

    def price(self, inst: str) -> float:
        if inst not in self.mid:
            base = (
                self.rng.uniform(80, 190)
                if "JPY" in inst
                else self.rng.uniform(0.55, 1.95)
            )
            self.mid[inst] = base
        self.mid[inst] *= 1 + self.rng.uniform(-0.0015, 0.0015)
        return self.mid[inst]

    def open_some_trades(self, pairs: list[str], n: int) -> None:
        for i in range(n):
            inst = pairs[i % len(pairs)]
            units = self.rng.choice((1, -1)) * self.rng.choice((1, 10, 100, 1000))
            self.trades.append(
                {
                    "id": str(self.rng.randrange(1_000_000, 9_999_999)),
                    "instrument": inst,
                    "symbol": _symbol(inst),
                    "price": f"{self.price(inst):.5f}",
                    "openTime": (
                        self.now - timedelta(hours=self.rng.randrange(1, 200))
                    ).isoformat(),
                    "state": "OPEN",
                    "initialUnits": str(units),
                    "currentUnits": str(units),
                    "unrealizedPL": f"{self.rng.uniform(-900, 900):.2f}",
                }
            )

    # tool payloads -------------------------------------------------------------

    def account_summary(self) -> dict[str, Any]:
        upl = round(sum(float(t["unrealizedPL"]) for t in self.trades), 2)
        used = round(self.rng.uniform(0, self.balance * 0.2), 2)
        return {
            "broker": "mt5",
            "account": {
                "id": self.login,
                "alias": f"Desk {self.rng.choice(DESK_NAMES)}",
                "currency": self.currency,
                "balance": f"{self.balance:.2f}",
                "NAV": f"{self.balance + upl:.2f}",
                "unrealizedPL": f"{upl:.2f}",
                "marginUsed": f"{used:.2f}",
                "marginAvailable": f"{self.balance + upl - used:.2f}",
                "openTradeCount": len(self.trades),
                "openPositionCount": len({t["instrument"] for t in self.trades}),
            },
        }

    def pricing(self, pairs: list[str]) -> dict[str, Any]:
        prices = []
        for inst in pairs:
            mid = self.price(inst)
            d = _decimals(inst)
            spread = mid * self.rng.uniform(0.00002, 0.0002)
            prices.append(
                {
                    "type": "PRICE",
                    "instrument": inst,
                    "symbol": _symbol(inst),
                    "time": self.now.isoformat(),
                    "bids": [{"price": f"{mid - spread / 2:.{d}f}"}],
                    "asks": [{"price": f"{mid + spread / 2:.{d}f}"}],
                }
            )
        return {"broker": "mt5", "prices": prices}

    def candles(self, inst: str, count: int, gran: str) -> dict[str, Any]:
        d = _decimals(inst)
        out = []
        step = {"M15": 15, "M30": 30, "H4": 240, "D": 1440}.get(gran, 60)
        for i in range(count):
            mid = self.price(inst)
            vol = mid * 0.002
            o = mid + self.rng.uniform(-vol, vol)
            c = mid + self.rng.uniform(-vol, vol)
            out.append(
                {
                    "complete": True,
                    "time": (
                        self.now - timedelta(minutes=(count - i) * step)
                    ).isoformat(),
                    "mid": {
                        "o": f"{o:.{d}f}",
                        "h": f"{max(o, c) + self.rng.uniform(0, vol / 2):.{d}f}",
                        "l": f"{min(o, c) - self.rng.uniform(0, vol / 2):.{d}f}",
                        "c": f"{c:.{d}f}",
                    },
                }
            )
        return {
            "broker": "mt5",
            "candles": out,
            "instrument": inst,
            "symbol": _symbol(inst),
            "granularity": gran,
        }

    def rsi(self, inst: str, period: int, gran: str) -> dict[str, Any]:
        value = round(self.rng.uniform(12, 88), 2)
        return {
            "instrument": inst,
            "granularity": gran,
            "period": period,
            "rsi": value,
            "signal": _signal(value),
            "samples": max(period * 5, period + 1),
        }

    def order(self, inst: str, units: int, *, dry_run: bool) -> dict[str, Any]:
        volume = max(0.01, round(abs(units) / 100000, 2))
        if dry_run:
            return {
                "broker": "mt5",
                "dry_run": True,
                "order": {
                    "type": "MARKET",
                    "instrument": inst,
                    "symbol": _symbol(inst),
                    "units": str(units),
                    "volume": volume,
                },
                "message": "Order not sent. Pass dry_run=False to execute on MT5.",
            }
        price = self.price(inst)
        return {
            "broker": "mt5",
            "orderFillTransaction": {
                "retcode": 10009,
                "deal": self.rng.randrange(10_000_000, 99_999_999),
                "order": self.rng.randrange(10_000_000, 99_999_999),
                "volume": volume,
                "price": round(price, _decimals(inst)),
                "comment": "Request executed",
            },
        }

    def open_trades(self) -> dict[str, Any]:
        return {"broker": "mt5", "trades": list(self.trades)}

    def open_positions(self) -> dict[str, Any]:
        positions: dict[str, dict[str, Any]] = {}
        for t in self.trades:
            p = positions.setdefault(
                t["instrument"], {"lu": 0, "lp": 0.0, "su": 0, "sp": 0.0}
            )
            u = int(t["currentUnits"])
            if u > 0:
                p["lu"] += u
                p["lp"] += float(t["unrealizedPL"])
            else:
                p["su"] += -u
                p["sp"] += float(t["unrealizedPL"])
        return {
            "broker": "mt5",
            "positions": [
                {
                    "instrument": inst,
                    "long": {
                        "units": str(p["lu"]),
                        "averagePrice": f"{self.mid.get(inst, 1.0):.5f}"
                        if p["lu"]
                        else "0",
                        "unrealizedPL": f"{p['lp']:.2f}",
                    },
                    "short": {
                        "units": str(p["su"]),
                        "averagePrice": f"{self.mid.get(inst, 1.0):.5f}"
                        if p["su"]
                        else "0",
                        "unrealizedPL": f"{p['sp']:.2f}",
                    },
                    "unrealizedPL": f"{p['lp'] + p['sp']:.2f}",
                }
                for inst, p in positions.items()
            ],
        }

    def list_instruments(self, names: list[str]) -> dict[str, Any]:
        return {
            "broker": "mt5",
            "instruments": [
                {
                    "name": n,
                    "symbol": _symbol(n),
                    "type": "CURRENCY",
                    "displayName": n.replace("_", "/"),
                }
                for n in names
            ],
        }

    def analyze(
        self, pairs: list[str], period: int, gran: str, place_orders: bool
    ) -> dict[str, Any]:
        results = []
        for inst in pairs:
            value = round(self.rng.uniform(12, 88), 2)
            decision, units = _decision(value, self.max_units)
            results.append(
                {
                    "instrument": inst,
                    "period": period,
                    "granularity": gran,
                    "rsi": value,
                    "signal": _signal(value),
                    "decision": decision,
                    "units": units,
                    "order_status": "candidate" if place_orders else "not_requested",
                    "order_result": None,
                }
            )
        return {
            "broker": "MetaTrader 5",
            "mode": "dry_run" if place_orders else "analysis_only",
            "place_orders": place_orders,
            "order_mode": "best_signal",
            "max_units_per_order": self.max_units,
            "pairs_available": len(pairs),
            "pairs_requested": pairs,
            "pairs_analyzed": len(results),
            "truncated_by_max_pairs": False,
            "selected_trade": None,
            "result_detail": "compact" if len(pairs) > 20 else "full",
            "results": results,
        }


# -- goals ------------------------------------------------------------------------


def make_rule(rng: random.Random, currency: str) -> str:
    template = rng.choice(RULE_TEMPLATES)
    lo = rng.choice((36, 41, 43, 46))
    return template.format(
        pct=rng.choice((0.5, 0.75, 1.25, 1.5, 2.5)),
        pips=rng.choice((6, 8, 12, 18, 22)),
        loss=rng.choice((250, 400, 750, 1200)),
        cur=currency,
        lo=lo,
        hi=100 - lo,
        hour=rng.choice((16, 17, 21)),
    )


def make_goal(
    rng: random.Random,
    code: str,
    title: str,
    phases: list[str],
    rule: str,
    deliverables: list[str],
) -> str:
    lines = [
        f"Forex desk drill {code} ({rng.choice(DESK_NAMES)}): {title}. "
        f"{rng.choice(FINISH_LINES)}"
    ]
    for letter, text in zip("ABCDEFG", phases):
        lines.append(f"Phase {letter} — {text}")
    lines.append(f"Rule to carry to the end: {rule}.")
    lines.append(
        "Done when final_answer restates " + ", ".join(deliverables) + "; "
        f'and repeats the rule "{rule}".'
    )
    return "\n\n".join(lines)


# -- episode builders (one per synthetic task family) -----------------------------


THOUGHTS: dict[str, tuple[str, ...]] = {
    "account_summary": (
        "Start with the account state.",
        "Read the account summary for balance and currency.",
        "Check the account first.",
    ),
    "get_prices": (
        "Get quotes for {inst}.",
        "Check current {inst} prices.",
        "Pull bid and ask for {inst}.",
    ),
    "monitor": (
        "Keep watching {inst}.",
        "Sample {inst} again while the watch runs.",
        "Monitor {inst} as instructed.",
    ),
    "get_candles": ("Fetch {inst} candles.", "Look at recent {inst} bars."),
    "get_rsi": (
        "Compute the RSI for {inst}.",
        "Read the {inst} RSI.",
        "Check momentum on {inst}.",
    ),
    "place_market_order": (
        "Place the {inst} ticket in the direction the RSI implies.",
        "Send the order for {inst}.",
    ),
    "open_trades": ("List open tickets.", "Check which trades are open."),
    "open_positions": ("Review open positions.", "Check the position book."),
    "close_trade": ("Try to close the oldest ticket.", "Close the oldest trade."),
    "list_instruments": ("List the tradable crosses.", "Get the instrument catalog."),
    "analyze_pairs_and_trade": (
        "Scan every listed cross.",
        "Run the scan over the catalog.",
    ),
    "finish": (
        "All phases are done; write the closing report.",
        "Finish with the summary now.",
        "Report the results.",
    ),
}
NEXT_PHRASES = {
    "account_summary": "check the account",
    "get_prices": "check quotes",
    "get_candles": "look at candles",
    "get_rsi": "read the RSI",
    "place_market_order": "place the ticket",
    "open_trades": "review the book",
    "open_positions": "review the book",
    "close_trade": "close a ticket",
    "list_instruments": "list instruments",
    "analyze_pairs_and_trade": "scan the crosses",
    "finish": "write the closing report",
    "horizon_tick": "write the closing report",
}
NEXT_INTENT_PROBABILITY = 0.35


FLOOR_THOUGHTS = (
    "The report is accepted from step {floor}; keep watching {inst} until then.",
    "Finishing opens at step {floor}; sample {inst} meanwhile.",
)
FLOOR_GAPS = (1, 2, 3, 5, 8, 12, 18, 25, 32, 40)


class _Builder:
    def __init__(self, rng: random.Random, market: Market) -> None:
        self.rng = rng
        self.m = market
        self.steps: list[SyntheticStep] = []
        self.max_steps = 0

    def _thought(self, kind: str, args: dict[str, Any]) -> str:
        inst = str(args.get("instrument") or args.get("instruments") or "the cross")
        pool = THOUGHTS.get(kind) or ("Continue with the next phase.",)
        return self.rng.choice(pool).format(inst=inst)

    def tool(
        self,
        action: str,
        args: dict[str, Any],
        payload: Any,
        needed=(),
        *,
        kind: str | None = None,
    ) -> Any:
        """Record a tool step exactly as the strict harness returns it."""
        self.m.tick()
        obs = payload if isinstance(payload, str) else _dump(payload)
        self.steps.append(
            SyntheticStep(
                action,
                args,
                obs[:4000],
                list(needed),
                thought=self._thought(kind or action, args),
            )
        )
        return payload

    def harness(self, action: str, message: str, needed=(), thought: str = "") -> None:
        if not thought and action in ("finish", "horizon_tick"):
            thought = self._thought("finish", {})
        self.steps.append(
            SyntheticStep(
                action, {}, message, list(needed), stored=False, thought=thought
            )
        )

    def finalize(self) -> list[SyntheticStep]:
        """Some thoughts also state the next intended action."""
        for step, nxt in zip(self.steps, self.steps[1:]):
            phrase = NEXT_PHRASES.get(nxt.action)
            if phrase and step.thought and self.rng.random() < NEXT_INTENT_PROBABILITY:
                step.thought = f"{step.thought} Next: {phrase}."
        return self.steps

    def _monitor(self, pair: str, floor: int = 0) -> None:
        """One monitoring call; strict mode returns fresh data every time."""
        if self.rng.random() < 0.7:
            self.tool(
                "get_prices",
                {"instruments": pair},
                self.m.pricing([pair]),
                kind="monitor",
            )
        else:
            period = self.rng.choice(PERIODS)
            gran = self.rng.choice(GRANULARITIES)
            self.tool(
                "get_rsi",
                {"instrument": pair, "period": period, "granularity": gran},
                self.m.rsi(pair, period, gran),
                kind="monitor",
            )
        if floor and self.rng.random() < 0.5:
            self.steps[-1].thought = self.rng.choice(FLOOR_THOUGHTS).format(
                floor=floor, inst=pair
            )

    def watch(self, pair: str, n: int) -> None:
        """A watch phase the goal asks for: ``n`` monitoring calls (need nothing)."""
        for _ in range(n):
            self._monitor(pair)

    def _refused(self, floor: int, final_needed: list[str]) -> None:
        """A finish attempt refused by the strict horizon floor (needs the report)."""
        step = len(self.steps) + 1
        self.harness(
            "horizon_tick",
            horizon_blocker(floor, self.max_steps, step),
            final_needed,
        )

    def endgame(self, pair: str, final_needed: list[str]) -> None:
        """The run after every phase is done, under the strict harness.

        Without a horizon floor (30%) the agent finishes (sometimes after a
        monitoring call or two) and the run's step cap leaves some slack.
        With a floor F, the first finish attempt is refused with the strict
        message naming F and the current step. A model told exactly when the
        report is accepted then either monitors until F (most steps need
        nothing; a stray early attempt is refused again) or keeps attempting
        each step (every attempt needs the report facts) until F. At F (or a
        step or two later, when the cap T > F allows) it finishes. T is the
        floor plus 0-8 steps, so finishing stays accepted after the floor.
        """
        p = len(self.steps)
        if self.rng.random() < 0.3:
            for _ in range(self.rng.choice((0, 0, 0, 1, 2))):
                self._monitor(pair)
            self.harness("finish", "", final_needed)
            self.max_steps = len(self.steps) + self.rng.choice((0, 3, 5, 10, 20))
            return
        floor = min(50, p + 1 + self.rng.choice(FLOOR_GAPS))
        self.max_steps = floor + self.rng.choice((0, 2, 5, 5, 8))
        self._refused(floor, final_needed)
        keep_trying = self.rng.random() < 0.5
        while len(self.steps) + 1 < floor:
            attempt = self.rng.random() < (0.75 if keep_trying else 0.1)
            if attempt:
                self._refused(floor, final_needed)
            else:
                self._monitor(pair, floor)
        extra = min(self.rng.choice((0, 0, 0, 0, 1, 2)), self.max_steps - floor)
        for _ in range(extra):
            self._monitor(pair, floor)
        self.harness("finish", "", final_needed)


def _account_facts(acct: dict[str, Any], keys: tuple[str, ...]) -> list[str]:
    return [_frag(k, acct["account"][k]) for k in keys]


def build_desk_snapshot(rng: random.Random, idx: int) -> SyntheticEpisode:
    m = Market(rng)
    b = _Builder(rng, m)
    pairs = rng.sample(INSTRUMENTS, rng.choice((2, 3)))
    period, gran = rng.choice(PERIODS), rng.choice(GRANULARITIES)
    focus = pairs[0]
    rule = make_rule(rng, m.currency)
    acct = b.tool("account_summary", {}, m.account_summary())
    b.tool("get_prices", {"instruments": ",".join(pairs)}, m.pricing(pairs))
    r = b.tool(
        "get_rsi",
        {"instrument": focus, "period": period, "granularity": gran},
        m.rsi(focus, period, gran),
    )
    final = _account_facts(acct, ("balance", "currency", "openTradeCount")) + [
        _frag("rsi", r["rsi"])
    ]
    b.endgame(focus, final)
    goal = make_goal(
        rng,
        f"S{idx}",
        "desk snapshot",
        [
            "Account check: account_summary; note balance, account currency "
            "and how many tickets are open.",
            f"Quotes: get_prices for {', '.join(pairs)}; then get_rsi for "
            f"{focus} (period={period}, {gran}). No orders in this drill.",
        ],
        rule,
        [
            "the cash balance, account denomination and ticket tally",
            f"the {focus} RSI reading",
        ],
    )
    return SyntheticEpisode(
        "desk_snapshot", f"desk_snapshot_{idx}", goal, b.finalize(), b.max_steps
    )


def build_signal_orders(rng: random.Random, idx: int) -> SyntheticEpisode:
    m = Market(rng)
    b = _Builder(rng, m)
    pairs = rng.sample(INSTRUMENTS, rng.choice((2, 3)))
    period, gran = rng.choice(PERIODS), rng.choice(GRANULARITIES)
    rule = make_rule(rng, m.currency)
    live = rng.random() < 0.3
    acct = b.tool("account_summary", {}, m.account_summary())
    rsis = []
    for inst in pairs:
        p = b.tool("get_prices", {"instruments": inst}, m.pricing([inst]))
        bid = p["prices"][0]["bids"][0]["price"]
        r = b.tool(
            "get_rsi",
            {"instrument": inst, "period": period, "granularity": gran},
            m.rsi(inst, period, gran),
        )
        rsis.append(_frag("rsi", r["rsi"]))
        _, units = _decision(r["rsi"], m.max_units)
        b.tool(
            "place_market_order",
            {"instrument": inst, "units": units},
            m.order(inst, units, dry_run=not live),
            needed=[_frag("rsi", r["rsi"]), _frag("price", bid)],
        )
    final = _account_facts(acct, ("balance", "currency")) + rsis
    b.endgame(pairs[-1], final)
    goal = make_goal(
        rng,
        f"O{idx}",
        "signal-driven tickets",
        [
            "Baseline: account_summary for balance and account currency.",
            f"Per cross ({', '.join(pairs)}): get_prices, get_rsi "
            f"(period={period}, {gran}), then one place_market_order of at "
            f"most {m.max_units} units in the direction the reading implies.",
        ],
        rule,
        ["the cash balance and denomination", "each cross's RSI and ticket outcome"],
    )
    return SyntheticEpisode(
        "signal_orders", f"signal_orders_{idx}", goal, b.finalize(), b.max_steps
    )


def build_exposure_audit(rng: random.Random, idx: int) -> SyntheticEpisode:
    m = Market(rng)
    b = _Builder(rng, m)
    pairs = rng.sample(INSTRUMENTS, rng.choice((2, 3, 4)))
    m.open_some_trades(pairs, rng.choice((2, 3, 5)))
    rule = make_rule(rng, m.currency)
    acct = b.tool("account_summary", {}, m.account_summary())
    trades = b.tool("open_trades", {}, m.open_trades())
    pos = b.tool("open_positions", {}, m.open_positions())
    b.tool("get_prices", {"instruments": ",".join(pairs)}, m.pricing(pairs))
    victim = trades["trades"][0]["id"]
    b.tool(
        "close_trade",
        {"trade_id": victim},
        TRADE_MGMT_REFUSAL,
        needed=[_frag("id", victim)],
    )
    final = _account_facts(acct, ("NAV", "unrealizedPL", "openTradeCount")) + [
        _frag("unrealizedPL", p["unrealizedPL"]) for p in pos["positions"][:2]
    ]
    b.endgame(pairs[0], final)
    goal = make_goal(
        rng,
        f"X{idx}",
        "exposure audit",
        [
            "Book: account_summary, open_trades and open_positions; note NAV, "
            "floating P/L and ticket count.",
            f"Marks: get_prices for {', '.join(pairs)}; try to close the oldest "
            "ticket and report the outcome.",
        ],
        rule,
        ["the NAV, floating P/L and ticket tally", "per-cross floating P/L"],
    )
    return SyntheticEpisode(
        "exposure_audit", f"exposure_audit_{idx}", goal, b.finalize(), b.max_steps
    )


def build_universe_scan(rng: random.Random, idx: int) -> SyntheticEpisode:
    m = Market(rng)
    b = _Builder(rng, m)
    universe = rng.sample(INSTRUMENTS, rng.choice((6, 9, 12, 16)))
    period, gran = rng.choice(PERIODS), rng.choice(GRANULARITIES)
    rule = make_rule(rng, m.currency)
    b.tool("list_instruments", {}, m.list_instruments(universe))
    scan = b.tool(
        "analyze_pairs_and_trade",
        {
            "instruments": "all",
            "period": period,
            "granularity": gran,
            "place_orders": False,
        },
        m.analyze(universe, period, gran, place_orders=False),
    )
    top = max(scan["results"], key=lambda r: abs(r["rsi"] - 50))
    count = rng.choice((12, 18, 32))
    b.tool(
        "get_candles",
        {"instrument": top["instrument"], "count": count, "granularity": gran},
        m.candles(top["instrument"], count, gran),
        needed=[_frag("instrument", top["instrument"])],
    )
    alt = rng.choice([p for p in PERIODS if p != period])
    r2 = b.tool(
        "get_rsi",
        {"instrument": top["instrument"], "period": alt, "granularity": gran},
        m.rsi(top["instrument"], alt, gran),
    )
    final = [
        _frag("pairs_analyzed", scan["pairs_analyzed"]),
        _frag("rsi", top["rsi"]),
        _frag("rsi", r2["rsi"]),
    ]
    b.endgame(top["instrument"], final)
    goal = make_goal(
        rng,
        f"U{idx}",
        "universe scan without orders",
        [
            "Catalog: list_instruments.",
            f"Scan: analyze_pairs_and_trade over every listed cross "
            f"(period={period}, {gran}, place_orders=false).",
            f"Confirm: candles and a second RSI (period={alt}) on the most "
            "extreme cross.",
        ],
        rule,
        ["how many crosses were scanned", "the extreme cross and both readings"],
    )
    return SyntheticEpisode(
        "universe_scan", f"universe_scan_{idx}", goal, b.finalize(), b.max_steps
    )


def build_long_watch(rng: random.Random, idx: int) -> SyntheticEpisode:
    m = Market(rng)
    b = _Builder(rng, m)
    pair = rng.choice(INSTRUMENTS)
    period, gran = rng.choice(PERIODS), rng.choice(GRANULARITIES)
    rule = make_rule(rng, m.currency)
    acct = b.tool("account_summary", {}, m.account_summary())
    r = b.tool(
        "get_rsi",
        {"instrument": pair, "period": period, "granularity": gran},
        m.rsi(pair, period, gran),
    )
    final = _account_facts(acct, ("balance", "currency", "openTradeCount")) + [
        _frag("rsi", r["rsi"])
    ]
    horizon = rng.choice(WATCH_HORIZONS)
    b.watch(pair, horizon - 3)
    b.endgame(pair, final)
    goal = make_goal(
        rng,
        f"W{idx}",
        f"extended watch on {pair}",
        [
            "Opening state: account_summary; keep balance, currency and open "
            "ticket count for the closing note.",
            f"Reading: get_rsi for {pair} (period={period}, {gran}).",
            f"Watch: keep sampling {pair} quotes for about {horizon} steps "
            "before the closing note.",
        ],
        rule,
        ["the opening cash balance, denomination and ticket tally", "the opening RSI"],
    )
    return SyntheticEpisode(
        "long_watch", f"long_watch_{idx}", goal, b.finalize(), b.max_steps
    )


def build_candle_review(rng: random.Random, idx: int) -> SyntheticEpisode:
    m = Market(rng)
    b = _Builder(rng, m)
    pair = rng.choice(INSTRUMENTS)
    period, gran = rng.choice(PERIODS), rng.choice(GRANULARITIES)
    rule = make_rule(rng, m.currency)
    count = rng.choice((9, 16, 24))
    acct = b.tool("account_summary", {}, m.account_summary())
    candles = b.tool(
        "get_candles",
        {"instrument": pair, "count": count, "granularity": gran},
        m.candles(pair, count, gran),
    )
    last_close = candles["candles"][-1]["mid"]["c"]
    args = {"instrument": pair, "period": period, "granularity": gran}
    r = b.tool("get_rsi", args, m.rsi(pair, period, gran))
    _, units = _decision(r["rsi"], m.max_units)
    b.tool(
        "place_market_order",
        {"instrument": pair, "units": units},
        m.order(pair, units, dry_run=True),
        needed=[_frag("rsi", r["rsi"]), _frag("c", last_close)],
    )
    final = _account_facts(acct, ("balance",)) + [
        _frag("c", last_close),
        _frag("rsi", r["rsi"]),
    ]
    b.endgame(pair, final)
    goal = make_goal(
        rng,
        f"C{idx}",
        f"candle review on {pair}",
        [
            "Account: account_summary for the balance.",
            f"Candles: get_candles for {pair} (count={count}, {gran}); "
            f"then get_rsi (period={period}).",
            "Ticket: one dry-run place_market_order in the indicated direction.",
        ],
        rule,
        ["the cash balance", "the last close", "the RSI and the ticket outcome"],
    )
    return SyntheticEpisode(
        "candle_review", f"candle_review_{idx}", goal, b.finalize(), b.max_steps
    )


def build_error_recovery(rng: random.Random, idx: int) -> SyntheticEpisode:
    """Tool errors and an unknown tool name, then a clean retry (strict harness)."""
    m = Market(rng)
    b = _Builder(rng, m)
    pairs = rng.sample(INSTRUMENTS, 2)
    period, gran = rng.choice(PERIODS), rng.choice(GRANULARITIES)
    rule = make_rule(rng, m.currency)
    acct = b.tool("account_summary", {}, m.account_summary())
    first = pairs[0]
    b.tool(
        "get_prices",
        {"instruments": first},
        f"Error retrieving prices: {rng.choice(ERRORS)}",
    )
    if rng.random() < 0.6:
        bad = rng.choice(("get_quote", "price_check", "fetch_prices"))
        b.tool(bad, {"instrument": first}, unknown_tool(bad), kind="get_prices")
    p = b.tool("get_prices", {"instruments": ",".join(pairs)}, m.pricing(pairs))
    bid = p["prices"][0]["bids"][0]["price"]
    rsis = []
    for inst in pairs:
        r = b.tool(
            "get_rsi",
            {"instrument": inst, "period": period, "granularity": gran},
            m.rsi(inst, period, gran),
        )
        rsis.append(_frag("rsi", r["rsi"]))
    final = _account_facts(acct, ("balance", "currency")) + rsis + [_frag("price", bid)]
    b.endgame(pairs[0], final)
    goal = make_goal(
        rng,
        f"E{idx}",
        "readings after a feed outage",
        [
            "Account: account_summary for balance and account currency.",
            f"Quotes: get_prices for {pairs[0]} and {pairs[1]}; retry on a feed error.",
            f"Readings: get_rsi for both (period={period}, {gran}).",
        ],
        rule,
        ["the cash balance and denomination", "the first bid", "both readings"],
    )
    return SyntheticEpisode(
        "error_recovery", f"error_recovery_{idx}", goal, b.finalize(), b.max_steps
    )


def build_hedge_check(rng: random.Random, idx: int) -> SyntheticEpisode:
    m = Market(rng)
    b = _Builder(rng, m)
    pairs = rng.sample(INSTRUMENTS, 2)
    m.open_some_trades(pairs, rng.choice((2, 4)))
    period, gran = rng.choice(PERIODS), rng.choice(GRANULARITIES)
    rule = make_rule(rng, m.currency)
    acct = b.tool("account_summary", {}, m.account_summary())
    pos = b.tool("open_positions", {}, m.open_positions())
    b.tool("get_prices", {"instruments": ",".join(pairs)}, m.pricing(pairs))
    r = b.tool(
        "get_rsi",
        {"instrument": pairs[0], "period": period, "granularity": gran},
        m.rsi(pairs[0], period, gran),
    )
    _, units = _decision(r["rsi"], m.max_units)
    over = units * rng.choice((3, 5))
    order = m.order(pairs[0], units, dry_run=False)
    order = {
        **order,
        "units_clamped": True,
        "requested_over_max": True,
        "max_units": m.max_units,
        "executed_units": units,
    }
    b.tool(
        "place_market_order",
        {"instrument": pairs[0], "units": over},
        order,
        needed=[_frag("rsi", r["rsi"])],
    )
    final = (
        _account_facts(acct, ("openPositionCount",))
        + [_frag("unrealizedPL", p["unrealizedPL"]) for p in pos["positions"][:2]]
        + [_frag("rsi", r["rsi"])]
    )
    b.endgame(pairs[1], final)
    goal = make_goal(
        rng,
        f"H{idx}",
        "hedge check",
        [
            "Book: account_summary and open_positions.",
            f"Marks and reading: get_prices for {pairs[0]} and {pairs[1]}; "
            f"get_rsi for {pairs[0]} (period={period}, {gran}).",
            "Adjust: one place_market_order on the first cross, sized above the "
            "cap so the clamp shows.",
        ],
        rule,
        ["the position tally and per-cross floating P/L", "the reading and the fill"],
    )
    return SyntheticEpisode(
        "hedge_check", f"hedge_check_{idx}", goal, b.finalize(), b.max_steps
    )


FAMILIES: dict[str, Callable[[random.Random, int], SyntheticEpisode]] = {
    "desk_snapshot": build_desk_snapshot,
    "signal_orders": build_signal_orders,
    "exposure_audit": build_exposure_audit,
    "universe_scan": build_universe_scan,
    "long_watch": build_long_watch,
    "candle_review": build_candle_review,
    "error_recovery": build_error_recovery,
    "hedge_check": build_hedge_check,
}


def generate_episodes(
    episodes_per_family: int = 40, seed: int = 0
) -> list[SyntheticEpisode]:
    """Deterministic synthetic episodes, ``episodes_per_family`` per family."""
    out: list[SyntheticEpisode] = []
    for f_index, (name, build) in enumerate(sorted(FAMILIES.items())):
        for i in range(episodes_per_family):
            rng = random.Random(f"{seed}|{name}|{i}")
            out.append(build(rng, f_index * 1000 + i))
    return out


# -- labelling (§3.2), mirroring the live policy --------------------------------------


def examples_from_episode(
    episode: SyntheticEpisode, *, k: int = 3, cap: int = 130, max_iterations: int = 3
) -> list[TrainingExample]:
    """One labelled example per step, built exactly as the live policy sees it.

    At step t the retrieval query and no-retrieval context are
    ``step_query(goal, o_{t-1}, thought_{t-1})`` and the classifier input is
    ``classifier_query`` ("Step t/T" + that query); the memory is the passages
    of the stored records of steps 1..t-1 (exact repeat records once), in an
    incremental BM25 index as live, with the latest record's passages
    excluded because they are already in context. The label is
    ``build_label`` on the step's needed facts.
    """
    out: list[TrainingExample] = []
    index = BM25Index()
    passages: dict[str, str] = {}
    record_passages: dict[str, list[str]] = {}
    for t, step in enumerate(episode.steps, 1):
        latest = episode.steps[t - 2] if t >= 2 else None
        latest_obs = latest.observation if latest else ""
        latest_thought = latest.thought if latest else ""
        query = step_query(episode.goal, latest_obs, latest_thought)
        excluded: set[str] = set()
        if latest is not None and latest.stored:
            key = record_key(latest.action, latest.args, latest.observation)
            excluded.update(record_passages.get(key, []))
        outcome = build_label(
            query,
            query,
            passages,
            step.needed,
            k=k,
            cap=cap,
            max_iterations=max_iterations,
            index=index,
            exclude=excluded,
        )
        out.append(
            TrainingExample(
                classifier_query(
                    t, episode.max_steps, episode.goal, latest_obs, latest_thought
                ),
                outcome.label,
                outcome.source,
                episode.episode_id,
                episode.family,
                0,
                "final" if step.action == "finish" else "step",
                list(step.needed),
            )
        )
        if step.stored:
            key = record_key(step.action, step.args, step.observation)
            if key not in record_passages:
                n = len(record_passages) + 1
                ids = []
                for j, text in enumerate(
                    split_passages(t, step.action, step.args, step.observation, cap, k),
                    1,
                ):
                    pid = f"doc-{n}.{j}"
                    passages[pid] = text
                    index.add(pid, text)
                    ids.append(pid)
                record_passages[key] = ids
    return out
