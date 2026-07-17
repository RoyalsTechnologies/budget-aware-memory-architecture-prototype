from __future__ import annotations

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class ForexBrokerClient(Protocol):
    mock: bool
    broker: str

    def account_summary(self, account_id: str | None = None) -> dict[str, Any]: ...
    def pricing(
        self, instruments: list[str], account_id: str | None = None
    ) -> dict[str, Any]: ...
    def candles(
        self, instrument: str, count: int = 10, granularity: str = "H1"
    ) -> dict[str, Any]: ...
    def open_trades(self, account_id: str | None = None) -> dict[str, Any]: ...
    def open_positions(self, account_id: str | None = None) -> dict[str, Any]: ...
    def create_market_order(
        self,
        instrument: str,
        units: int,
        *,
        account_id: str | None = None,
        dry_run: bool = True,
    ) -> dict[str, Any]: ...
    def close_trade(
        self, trade_id: str, units: str = "ALL", account_id: str | None = None
    ) -> dict[str, Any]: ...
    def list_instruments(self, account_id: str | None = None) -> dict[str, Any]: ...
    def close(self) -> None: ...


def create_forex_client() -> ForexBrokerClient:
    """Return the MetaTrader 5 client for the forex agent."""
    from .metatrader5 import MT5Client

    return MT5Client()
