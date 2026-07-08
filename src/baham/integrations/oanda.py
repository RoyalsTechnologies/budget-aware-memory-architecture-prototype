from __future__ import annotations

import json
import os
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from ..config import OandaConfig, load_dotenv


class OandaClient:
    """Minimal OANDA v20 REST client with integrated high-fidelity simulation."""

    def __init__(self, config: OandaConfig | None = None, *, mock: bool | None = None):
        load_dotenv()
        env_token = os.getenv("OANDA_TOKEN", "")
        is_mock_env = os.getenv("OANDA_MOCK", "").lower() in {"1", "true", "yes"}

        if mock is None:
            # Auto-enable mock if OANDA_TOKEN is missing, placeholder, or OANDA_MOCK is set
            if is_mock_env or not env_token or env_token == "your-practice-token-here":
                mock = True
            else:
                mock = False

        self.mock = mock

        if self.mock:
            if config is None:
                try:
                    self.config = OandaConfig.from_env()
                except RuntimeError:
                    self.config = OandaConfig(
                        hostname="api-fxpractice.oanda.com",
                        streaming_hostname="stream-fxpractice.oanda.com",
                        port=443,
                        ssl=True,
                        token="mock-token",
                        username="mock_user",
                        active_account="101-001-100000-001",
                        accounts=["101-001-100000-001"],
                    )
            else:
                self.config = config

            self._client = None

            # Initialize high-fidelity mock state
            self._mock_balance = 100000.0
            self._mock_currency = "USD"
            self._mock_trades: list[dict[str, Any]] = []
            self._mock_positions: dict[str, dict[str, Any]] = {}
            self._mock_order_id_counter = 1000
            self._mock_trade_id_counter = 5000

            # Base prices for simulation
            self._base_prices = {
                "EUR_USD": 1.0850,
                "GBP_USD": 1.2720,
                "USD_JPY": 156.40,
                "AUD_USD": 0.6650,
                "USD_CAD": 1.3680,
            }
        else:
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
        if self._client is not None:
            self._client.close()

    def __enter__(self) -> OandaClient:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.mock:
            raise RuntimeError("Internal error: HTTP GET called in mock mode")
        assert self._client is not None
        resp = self._client.get(path, params=params)
        resp.raise_for_status()
        return resp.json()

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        if self.mock:
            raise RuntimeError("Internal error: HTTP POST called in mock mode")
        assert self._client is not None
        resp = self._client.post(path, json=body)
        resp.raise_for_status()
        return resp.json()

    def _put(self, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        if self.mock:
            raise RuntimeError("Internal error: HTTP PUT called in mock mode")
        assert self._client is not None
        resp = self._client.put(path, json=body)
        resp.raise_for_status()
        return resp.json()

    def _get_mock_price(self, instrument: str) -> float:
        import random

        base = self._base_prices.get(instrument, 1.0000)
        # Tiny random walk (-0.02% to +0.02%)
        fluctuation = base * random.uniform(-0.0002, 0.0002)
        return round(base + fluctuation, 5 if "JPY" not in instrument else 3)

    def list_accounts(self) -> dict[str, Any]:
        if self.mock:
            return {
                "accounts": [{"id": aid, "tags": []} for aid in self.config.accounts]
            }
        return self._get("/accounts")

    def account_summary(self, account_id: str | None = None) -> dict[str, Any]:
        aid = account_id or self.config.active_account
        if self.mock:
            # Update unrealized PL for all open trades first
            unrealized_pl = 0.0
            for t in self._mock_trades:
                current_price = self._get_mock_price(t["instrument"])
                entry_price = float(t["price"])
                units = float(t["currentUnits"])
                scale = 100.0 if "JPY" in t["instrument"] else 1.0
                pl = (current_price - entry_price) * units * scale
                t["unrealizedPL"] = f"{pl:.2f}"
                unrealized_pl += pl

            nav = self._mock_balance + unrealized_pl
            # Simple margin requirement: 2% of position size (50:1 leverage)
            margin_used = 0.0
            for t in self._mock_trades:
                current_price = self._get_mock_price(t["instrument"])
                units = abs(float(t["currentUnits"]))
                # Convert position value to USD
                if "JPY" in t["instrument"]:
                    val_usd = (units * current_price) / 156.40
                else:
                    val_usd = units * current_price
                margin_used += val_usd * 0.02

            margin_available = max(0.0, nav - margin_used)

            return {
                "account": {
                    "id": aid,
                    "alias": "Primary Mock Account",
                    "currency": self._mock_currency,
                    "balance": f"{self._mock_balance:.2f}",
                    "NAV": f"{nav:.2f}",
                    "unrealizedPL": f"{unrealized_pl:.2f}",
                    "marginUsed": f"{margin_used:.2f}",
                    "marginAvailable": f"{margin_available:.2f}",
                    "openTradeCount": len(self._mock_trades),
                    "openPositionCount": len(
                        {t["instrument"] for t in self._mock_trades}
                    ),
                    "pendingOrderCount": 0,
                    "pl": "0.00",
                    "resettablePL": "0.00",
                },
                "lastTransactionID": str(self._mock_order_id_counter),
            }
        return self._get(f"/accounts/{aid}/summary")

    def pricing(
        self, instruments: list[str], account_id: str | None = None
    ) -> dict[str, Any]:
        aid = account_id or self.config.active_account
        if self.mock:
            prices = []
            for inst in instruments:
                mid = self._get_mock_price(inst)
                spread = mid * 0.00015  # 1.5 pips spread
                bid = round(mid - spread / 2, 5 if "JPY" not in inst else 3)
                ask = round(mid + spread / 2, 5 if "JPY" not in inst else 3)
                decimals = 5 if "JPY" not in inst else 3
                prices.append(
                    {
                        "type": "PRICE",
                        "instrument": inst,
                        "time": datetime.now(UTC).isoformat(),
                        "status": "tradeable",
                        "tradeable": True,
                        "bids": [
                            {
                                "price": f"{bid:.{decimals}f}",
                                "liquidity": 10000000,
                            }
                        ],
                        "asks": [
                            {
                                "price": f"{ask:.{decimals}f}",
                                "liquidity": 10000000,
                            }
                        ],
                        "closeoutBid": f"{bid:.{decimals}f}",
                        "closeoutAsk": f"{ask:.{decimals}f}",
                    }
                )
            return {"prices": prices}
        return self._get(
            f"/accounts/{aid}/pricing", params={"instruments": ",".join(instruments)}
        )

    def candles(
        self, instrument: str, count: int = 10, granularity: str = "H1"
    ) -> dict[str, Any]:
        if self.mock:
            import random

            mid = self._get_mock_price(instrument)
            candles = []
            current_time = datetime.now(UTC)

            delta_map = {
                "M1": timedelta(minutes=1),
                "M5": timedelta(minutes=5),
                "M15": timedelta(minutes=15),
                "H1": timedelta(hours=1),
                "H4": timedelta(hours=4),
                "D": timedelta(days=1),
            }
            delta = delta_map.get(granularity, timedelta(hours=1))

            for i in range(count):
                candle_time = current_time - (count - i) * delta
                volatility = mid * 0.002
                o = mid + random.uniform(-volatility, volatility)
                c = mid + random.uniform(-volatility, volatility)
                h = max(o, c) + random.uniform(0, volatility * 0.5)
                low_val = min(o, c) - random.uniform(0, volatility * 0.5)

                decimals = 5 if "JPY" not in instrument else 3
                candles.append(
                    {
                        "complete": True,
                        "volume": random.randint(100, 5000),
                        "time": candle_time.isoformat(),
                        "mid": {
                            "o": f"{o:.{decimals}f}",
                            "h": f"{h:.{decimals}f}",
                            "l": f"{low_val:.{decimals}f}",
                            "c": f"{c:.{decimals}f}",
                        },
                    }
                )
            return {
                "candles": candles,
                "instrument": instrument,
                "granularity": granularity,
            }
        return self._get(
            f"/instruments/{instrument}/candles",
            params={"count": count, "granularity": granularity, "price": "M"},
        )

    def open_trades(self, account_id: str | None = None) -> dict[str, Any]:
        aid = account_id or self.config.active_account
        if self.mock:
            # Recalculate unrealized PL
            for t in self._mock_trades:
                current_price = self._get_mock_price(t["instrument"])
                entry_price = float(t["price"])
                units = float(t["currentUnits"])
                scale = 100.0 if "JPY" in t["instrument"] else 1.0
                pl = (current_price - entry_price) * units * scale
                t["unrealizedPL"] = f"{pl:.2f}"
            return {"trades": self._mock_trades}
        return self._get(f"/accounts/{aid}/openTrades")

    def open_positions(self, account_id: str | None = None) -> dict[str, Any]:
        aid = account_id or self.config.active_account
        if self.mock:
            # Recalculate unrealized PL for trades first
            self.open_trades(aid)

            positions = []
            pos_map: dict[str, dict[str, Any]] = {}
            for t in self._mock_trades:
                inst = t["instrument"]
                units = int(t["currentUnits"])
                pl = float(t["unrealizedPL"])
                price = float(t["price"])

                if inst not in pos_map:
                    pos_map[inst] = {
                        "long_units": 0,
                        "long_pl": 0.0,
                        "long_prices": [],
                        "short_units": 0,
                        "short_pl": 0.0,
                        "short_prices": [],
                    }

                if units > 0:
                    pos_map[inst]["long_units"] += units
                    pos_map[inst]["long_pl"] += pl
                    pos_map[inst]["long_prices"].append(price)
                else:
                    pos_map[inst]["short_units"] += abs(units)
                    pos_map[inst]["short_pl"] += pl
                    pos_map[inst]["short_prices"].append(price)

            for inst, data in pos_map.items():
                long_avg = (
                    sum(data["long_prices"]) / len(data["long_prices"])
                    if data["long_prices"]
                    else 0.0
                )
                short_avg = (
                    sum(data["short_prices"]) / len(data["short_prices"])
                    if data["short_prices"]
                    else 0.0
                )

                decimals = 5 if "JPY" not in inst else 3
                pos = {
                    "instrument": inst,
                    "long": {
                        "units": str(data["long_units"]),
                        "averagePrice": f"{long_avg:.{decimals}f}"
                        if data["long_units"]
                        else "0.00000",
                        "unrealizedPL": f"{data['long_pl']:.2f}",
                    },
                    "short": {
                        "units": str(data["short_units"]),
                        "averagePrice": f"{short_avg:.{decimals}f}"
                        if data["short_units"]
                        else "0.00000",
                        "unrealizedPL": f"{data['short_pl']:.2f}",
                    },
                    "unrealizedPL": f"{(data['long_pl'] + data['short_pl']):.2f}",
                }
                positions.append(pos)

            return {"positions": positions}
        return self._get(f"/accounts/{aid}/openPositions")

    def create_market_order(
        self,
        instrument: str,
        units: int,
        *,
        account_id: str | None = None,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        aid = account_id or self.config.active_account
        if self.mock:
            decimals = 5 if "JPY" not in instrument else 3
            price = self._get_mock_price(instrument)

            order = {
                "type": "MARKET",
                "instrument": instrument,
                "units": str(units),
                "timeInForce": "FOC",
                "positionFill": "DEFAULT",
            }

            if dry_run:
                return {
                    "dry_run": True,
                    "account_id": aid,
                    "order": order,
                    "message": "Order not sent. Pass dry_run=False to execute on practice account.",
                }

            self._mock_order_id_counter += 1
            self._mock_trade_id_counter += 1

            trade = {
                "id": str(self._mock_trade_id_counter),
                "instrument": instrument,
                "price": f"{price:.{decimals}f}",
                "openTime": datetime.now(UTC).isoformat(),
                "state": "OPEN",
                "initialUnits": str(units),
                "currentUnits": str(units),
                "unrealizedPL": "0.00",
            }
            self._mock_trades.append(trade)

            # Deduct a small transaction cost/spread from balance
            spread_cost = abs(units) * price * 0.0001
            self._mock_balance -= spread_cost

            return {
                "orderCreateTransaction": {
                    "id": str(self._mock_order_id_counter),
                    "type": "MARKET_ORDER",
                    "instrument": instrument,
                    "units": str(units),
                },
                "orderFillTransaction": {
                    "id": str(self._mock_order_id_counter + 1),
                    "type": "ORDER_FILL",
                    "orderID": str(self._mock_order_id_counter),
                    "instrument": instrument,
                    "units": str(units),
                    "price": f"{price:.{decimals}f}",
                    "pl": "0.00",
                    "tradesOpened": [
                        {
                            "tradeID": str(self._mock_trade_id_counter),
                            "units": str(units),
                            "price": f"{price:.{decimals}f}",
                        }
                    ],
                },
                "relatedTransactionIDs": [
                    str(self._mock_order_id_counter),
                    str(self._mock_order_id_counter + 1),
                ],
                "lastTransactionID": str(self._mock_order_id_counter + 1),
            }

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

    def close_trade(
        self, trade_id: str, units: str = "ALL", account_id: str | None = None
    ) -> dict[str, Any]:
        """Close an open trade."""
        aid = account_id or self.config.active_account
        if self.mock:
            target_trade = None
            for t in self._mock_trades:
                if t["id"] == trade_id:
                    target_trade = t
                    break
            if not target_trade:
                raise ValueError(f"Trade {trade_id} not found")

            self._mock_trades.remove(target_trade)
            # Realize PL
            pl = float(target_trade["unrealizedPL"])
            self._mock_balance += pl

            self._mock_order_id_counter += 1
            return {
                "orderCreateTransaction": {
                    "id": str(self._mock_order_id_counter),
                    "type": "MARKET_ORDER",
                },
                "orderFillTransaction": {
                    "id": str(self._mock_order_id_counter + 1),
                    "type": "ORDER_FILL",
                    "pl": f"{pl:.2f}",
                    "tradesClosed": [
                        {
                            "tradeID": trade_id,
                            "units": target_trade["currentUnits"],
                            "realizedPL": f"{pl:.2f}",
                        }
                    ],
                },
            }

        resp = self._put(
            f"/accounts/{aid}/trades/{trade_id}/close", body={"units": units}
        )
        return resp

    def list_instruments(self, account_id: str | None = None) -> dict[str, Any]:
        """List tradeable instruments for the account."""
        aid = account_id or self.config.active_account
        if self.mock:
            return {
                "instruments": [
                    {
                        "name": name,
                        "type": "CURRENCY",
                        "displayName": name.replace("_", "/"),
                    }
                    for name in self._base_prices
                ]
            }
        return self._get(f"/accounts/{aid}/instruments")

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
