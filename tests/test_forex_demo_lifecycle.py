"""End-to-end demo lifecycle: analyze -> execute -> manage trades."""

from __future__ import annotations

import unittest

from baham.integrations.metatrader5 import (
    MT5Client,
    _bridge_error_auth,
    _bridge_error_code,
    _bridge_error_retryable,
    _bridge_init_kwargs,
)


def _run_demo_lifecycle(client) -> dict[str, object]:
    """Exercise read, order, and close paths on a broker client."""
    summary = client.account_summary()
    assert "account" in summary

    prices = client.pricing(["EUR_USD", "GBP_USD"])
    assert prices.get("prices")

    candles = client.candles("EUR_USD", count=5, granularity="H1")
    assert len(candles.get("candles", [])) == 5

    positions_before = client.open_positions()
    trades_before = client.open_trades()
    assert "positions" in positions_before
    assert "trades" in trades_before

    dry = client.create_market_order("EUR_USD", 100, dry_run=True)
    assert dry.get("dry_run") is True

    before_ids = {t["id"] for t in trades_before["trades"]}

    live = client.create_market_order("EUR_USD", 100, dry_run=False)
    assert "orderFillTransaction" in live

    trades_after = client.open_trades()
    after_ids = {t["id"] for t in trades_after["trades"]}
    assert after_ids - before_ids, (
        f"expected new trade after live order; before={before_ids} after={after_ids}"
    )
    trade_id = trades_after["trades"][-1]["id"]

    positions_after = client.open_positions()
    assert positions_after["positions"]

    closed = client.close_trade(trade_id)
    assert "orderFillTransaction" in closed
    assert len(client.open_trades()["trades"]) == len(trades_before["trades"])

    return {
        "broker": client.broker,
        "mock": client.mock,
        "balance": summary["account"].get("balance"),
        "trade_id": trade_id,
    }


class ForexDemoLifecycleTest(unittest.TestCase):
    def test_mt5_mock_lifecycle(self):
        client = MT5Client(mock=True)
        try:
            self.assertTrue(client.mock)
            result = _run_demo_lifecycle(client)
            self.assertEqual(result["broker"], "mt5")
        finally:
            client.close()


class BridgeRetryTest(unittest.TestCase):
    def test_ipc_timeout_is_retryable(self):
        self.assertEqual(_bridge_error_code((-10005, "IPC timeout")), -10005)
        self.assertTrue(_bridge_error_retryable((-10005, "IPC timeout")))

    def test_login_failure_is_not_retryable(self):
        self.assertFalse(_bridge_error_retryable((-10004, "No IPC connection")))

    def test_authorization_failed_is_auth_not_retryable(self):
        err = (-6, "Terminal: Authorization failed")
        self.assertTrue(_bridge_error_auth(err))
        self.assertFalse(_bridge_error_retryable(err))

    def test_init_kwargs_include_broker_credentials(self):
        kwargs = _bridge_init_kwargs("5053111833", "secret", "MetaQuotes-Demo")
        self.assertEqual(kwargs["login"], 5053111833)
        self.assertEqual(kwargs["server"], "MetaQuotes-Demo")
        self.assertEqual(_bridge_init_kwargs("", "", ""), {})


if __name__ == "__main__":
    unittest.main()
