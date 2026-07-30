#!/usr/bin/env python3
"""Analyze major FX pairs via the silicon-metatrader5 bridge, compute a
14-period RSI for each, and place ONE market order on a demo account.

Prereqs:
  1. silicon-metatrader5 container running (bridge on localhost:8001).
  2. You are logged in to a *demo* broker account inside the MT5 GUI (VNC).
  3. Historical bars have synced (wait 5-10 min after login).

Run (from the repo root):
  MT5_BRIDGE=true MT5_MOCK=false \\
    python scripts/mt5_analyze_rsi_trade.py --live --volume-units 1000

By default it is a DRY RUN (no order sent). Pass --live to actually send the
order to the connected demo account.
"""

from __future__ import annotations

import argparse
import json
import os

from baham.integrations.indicators import compute_rsi, rsi_signal
from baham.integrations.metatrader5 import MT5Client, to_mt5_symbol

MAJOR_PAIRS = [
    "EUR_USD",
    "GBP_USD",
    "USD_JPY",
    "USD_CHF",
    "AUD_USD",
    "USD_CAD",
    "NZD_USD",
]


def _closes(candles: list[dict]) -> list[float]:
    out: list[float] = []
    for c in candles:
        mid = c.get("mid") or {}
        val = mid.get("c")
        if val is not None:
            out.append(float(val))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--granularity", default="H1")
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--period", type=int, default=14)
    parser.add_argument(
        "--volume-units",
        type=int,
        default=1000,
        help="Order size in units (1000 units = 0.01 lot).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Actually send the order (otherwise dry run).",
    )
    args = parser.parse_args()

    # Force bridge mode unless the caller already configured the environment.
    os.environ.setdefault("MT5_BRIDGE", "true")
    os.environ.setdefault("MT5_MOCK", "false")

    client = MT5Client()
    mode = "MOCK" if client.mock else ("BRIDGE" if client.bridge else "LOCAL")
    print(f"# MT5Client mode: {mode}")
    if client.mock:
        print(
            "! Client resolved to MOCK. Set MT5_BRIDGE=true and MT5_MOCK=false, "
            "and ensure the container is running + logged in."
        )

    try:
        summary = client.account_summary()
        acct = summary.get("account", {})
        print(
            f"# Account {acct.get('id')} | {acct.get('currency')} | "
            f"balance={acct.get('balance')} NAV={acct.get('NAV')}"
        )

        analysis: list[dict] = []
        print(
            "\n=== Market data structure + RSI(%d) on %s ==="
            % (args.period, args.granularity)
        )
        for pair in MAJOR_PAIRS:
            symbol = to_mt5_symbol(pair)
            try:
                data = client.candles(
                    pair, count=args.count, granularity=args.granularity
                )
            except Exception as e:  # noqa: BLE001 - report and continue
                print(f"{pair:9s} -> candle error: {e}")
                continue
            candles = data.get("candles", [])
            closes = _closes(candles)
            rsi = compute_rsi(closes, period=args.period)
            if not candles:
                print(f"{pair:9s} -> No data (broker may still be syncing).")
                continue
            latest = candles[-1]["mid"]
            row = {
                "pair": pair,
                "symbol": symbol,
                "bars": len(candles),
                "last_ohlc": latest,
                "rsi": rsi,
                "signal": rsi_signal(rsi) if rsi is not None else "n/a",
            }
            analysis.append(row)
            print(
                f"{pair:9s} bars={len(candles):3d} "
                f"O={latest['o']} H={latest['h']} L={latest['l']} C={latest['c']} "
                f"RSI={rsi} [{row['signal']}]"
            )

        tradable = [a for a in analysis if a["rsi"] is not None]
        if not tradable:
            print(
                "\n! No pair has enough synced data to compute RSI yet. "
                "Wait for the broker history to load and rerun."
            )
            return 1

        # Mean-reversion pick: strongest oversold -> BUY, strongest overbought -> SELL.
        oversold = min(tradable, key=lambda a: a["rsi"])
        overbought = max(tradable, key=lambda a: a["rsi"])
        if (50 - oversold["rsi"]) >= (overbought["rsi"] - 50):
            pick, side, units = oversold, "BUY", abs(args.volume_units)
        else:
            pick, side, units = overbought, "SELL", -abs(args.volume_units)

        print(
            f"\n=== Trade decision ===\n"
            f"{side} {pick['pair']} (RSI={pick['rsi']}, {pick['signal']}) "
            f"units={units}  [{'LIVE' if args.live else 'DRY RUN'}]"
        )

        order = client.create_market_order(pick["pair"], units, dry_run=not args.live)
        print(json.dumps(order, indent=2))

        if args.live and "orderFillTransaction" in order:
            print("\n=== Open trades after order ===")
            print(json.dumps(client.open_trades(), indent=2)[:2000])
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
