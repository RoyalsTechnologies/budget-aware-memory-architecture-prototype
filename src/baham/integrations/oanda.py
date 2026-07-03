from __future__ import annotations

import json
from typing import Any

import httpx

from ..config import OandaConfig


class OandaClient:
    """Minimal OANDA v20 REST client for practice/live accounts."""

    def __init__(self, config: OandaConfig | None = None):
        self.config = config or OandaConfig.from_env()
        self._client = httpx.Client(
            base_url=f"{self.config.base_url}/v3",
            headers={
                "Authorization": f"Bearer {self.config.token}",
                "Content-Type": "application/json",
            },
            timeout=30.0,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OandaClient:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = self._client.get(path, params=params)
        resp.raise_for_status()
        return resp.json()

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        resp = self._client.post(path, json=body)
        resp.raise_for_status()
        return resp.json()

    def list_accounts(self) -> dict[str, Any]:
        return self._get("/accounts")

    def account_summary(self, account_id: str | None = None) -> dict[str, Any]:
        aid = account_id or self.config.active_account
        return self._get(f"/accounts/{aid}/summary")

    def pricing(
        self, instruments: list[str], account_id: str | None = None
    ) -> dict[str, Any]:
        aid = account_id or self.config.active_account
        return self._get(
            f"/accounts/{aid}/pricing", params={"instruments": ",".join(instruments)}
        )

    def candles(
        self, instrument: str, count: int = 10, granularity: str = "H1"
    ) -> dict[str, Any]:
        return self._get(
            f"/instruments/{instrument}/candles",
            params={"count": count, "granularity": granularity, "price": "M"},
        )

    def open_trades(self, account_id: str | None = None) -> dict[str, Any]:
        aid = account_id or self.config.active_account
        return self._get(f"/accounts/{aid}/openTrades")

    def open_positions(self, account_id: str | None = None) -> dict[str, Any]:
        aid = account_id or self.config.active_account
        return self._get(f"/accounts/{aid}/openPositions")

    def create_market_order(
        self,
        instrument: str,
        units: int,
        *,
        account_id: str | None = None,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        """Place a market order. Defaults to dry_run=True for safety."""
        aid = account_id or self.config.active_account
        order = {
            "order": {
                "type": "MARKET",
                "instrument": instrument,
                "units": str(units),
                "timeInForce": "FOC",
                "positionFill": "DEFAULT",
            }
        }
        if dry_run:
            return {
                "dry_run": True,
                "account_id": aid,
                "order": order["order"],
                "message": "Order not sent. Pass dry_run=False to execute on practice account.",
            }
        return self._post(f"/accounts/{aid}/orders", order)

    def smoke_test(self) -> dict[str, Any]:
        accounts = self.list_accounts()
        summary = self.account_summary()
        prices = self.pricing(["EUR_USD", "GBP_USD"])
        return {
            "hostname": self.config.hostname,
            "active_account": self.config.active_account,
            "accounts": accounts,
            "summary": summary,
            "sample_prices": prices,
        }


def smoke_test_json() -> str:
    with OandaClient() as client:
        return json.dumps(client.smoke_test(), indent=2)
