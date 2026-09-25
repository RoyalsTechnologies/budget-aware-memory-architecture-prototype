from __future__ import annotations

import json
import os
import random
import time
from datetime import UTC, datetime, timedelta
from typing import Any

from ..config import load_dotenv

try:
    import MetaTrader5 as mt5
except ImportError:  # pragma: no cover - optional dependency (Windows-only)
    mt5 = None

# The silicon-metatrader5 RPyC port can be open before the Wine MT5 terminal
# finishes booting; IPC timeout (-10005) is common for ~1–2 minutes after start.
BRIDGE_INIT_ATTEMPTS = int(os.getenv("MT5_BRIDGE_INIT_ATTEMPTS", "8"))
BRIDGE_INIT_DELAY_SEC = float(os.getenv("MT5_BRIDGE_INIT_DELAY_SEC", "15"))


def to_mt5_symbol(instrument: str) -> str:
    """Convert underscore pair format EUR_USD to MT5-style EURUSD."""
    return instrument.replace("_", "").upper()


def to_pair_symbol(symbol: str) -> str:
    """Convert MT5-style EURUSD to underscore pair format EUR_USD when possible."""
    symbol = symbol.upper()
    if len(symbol) == 6 and symbol.isalpha():
        return f"{symbol[:3]}_{symbol[3:]}"
    return symbol


# Fallback timeframe codes used when the active MT5 handle does not expose the
# TIMEFRAME_* constant (matches the numeric MT5 enum values).
TIMEFRAME_FALLBACK = {
    "M1": 1,
    "M5": 5,
    "M15": 15,
    "H1": 16385,
    "H4": 16388,
    "D": 16408,
}


def _bridge_settings() -> tuple[bool, str, int]:
    """Resolve whether to use the silicon-metatrader5 RPyC bridge, and where."""
    load_dotenv()
    host = os.getenv("MT5_BRIDGE_HOST", "").strip()
    port_raw = os.getenv("MT5_BRIDGE_PORT", "").strip()
    enabled = os.getenv("MT5_BRIDGE", "").lower() in {"1", "true", "yes"} or bool(host)
    port = int(port_raw) if port_raw.isdigit() else 8001
    return enabled, host or "localhost", port


def _bridge_error_code(err: Any) -> int | None:
    """Extract an MT5 error code tuple element when present."""
    if isinstance(err, tuple) and err:
        try:
            return int(err[0])
        except (TypeError, ValueError):
            return None
    return None


def _bridge_error_retryable(err: Any) -> bool:
    """True when the bridge port is up but the Wine MT5 terminal is not ready yet."""
    code = _bridge_error_code(err)
    if code == -10005:  # IPC timeout
        return True
    text = str(err).lower()
    return "ipc timeout" in text or "timed out" in text


def _bridge_error_auth(err: Any) -> bool:
    """True when initialize/login was rejected by the broker (not a boot race)."""
    code = _bridge_error_code(err)
    if code == -6:
        return True
    text = str(err).lower()
    return "authorization failed" in text


def _bridge_init_kwargs(login: str, password: str, server: str) -> dict[str, Any]:
    """Pass broker credentials into initialize() so a stale Wine session can re-auth."""
    if not (login and password and server):
        return {}
    try:
        login_i = int(login)
    except ValueError:
        return {}
    return {"login": login_i, "password": password, "server": server}


def _json_safe(value: Any) -> Any:
    """Coerce MT5 bridge objects into JSON-serializable values."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "_asdict"):
        return _json_safe(value._asdict())
    return str(value)


class MT5Client:
    """MetaTrader 5 integration.

    Three modes:
    - mock:  fully offline simulation (default when no terminal/bridge available).
    - bridge: connect to a containerized MT5 via the ``siliconmetatrader5`` RPyC
      bridge (e.g. bahadirumutiscimen/silicon-metatrader5 on port 8001).
    - local: use a native Windows ``MetaTrader5`` terminal in-process.
    """

    broker = "mt5"

    def __init__(self, *, mock: bool | None = None):
        load_dotenv()
        env_mock = os.getenv("MT5_MOCK", "").lower() in {"1", "true", "yes"}
        bridge_enabled, bridge_host, bridge_port = _bridge_settings()
        login = os.getenv("MT5_LOGIN", "")
        password = os.getenv("MT5_PASSWORD", "")
        server = os.getenv("MT5_SERVER", "")
        path = os.getenv("MT5_PATH", "")

        if mock is None:
            if env_mock:
                mock = True
            elif bridge_enabled:
                mock = False
            elif mt5 is None:
                mock = True
            elif not login and not password and not server:
                mock = True
            else:
                mock = False

        self.mock = mock
        self.bridge = bridge_enabled and not mock
        self.login = login
        self.password = password
        self.server = server
        self.path = path
        self._initialized = False
        self._api: Any = None

        if self.mock:
            self._mock_balance = 100000.0
            self._mock_currency = "USD"
            self._mock_trades: list[dict[str, Any]] = []
            self._mock_order_id_counter = 1000
            self._mock_trade_id_counter = 5000
            self._base_prices = {
                "EURUSD": 1.0850,
                "GBPUSD": 1.2720,
                "USDJPY": 156.40,
                "AUDUSD": 0.6650,
                "USDCAD": 1.3680,
            }
            return

        if self.bridge:
            try:
                from siliconmetatrader5 import MetaTrader5 as BridgeMT5
            except ImportError as e:  # pragma: no cover - optional dependency
                raise RuntimeError(
                    "siliconmetatrader5 is not installed. Install with: "
                    "pip install siliconmetatrader5"
                ) from e
            self._api = BridgeMT5(host=bridge_host, port=bridge_port, keepalive=True)
            last_err: Any = "unknown"
            init_kwargs = _bridge_init_kwargs(self.login, self.password, self.server)
            for attempt in range(1, BRIDGE_INIT_ATTEMPTS + 1):
                if self._api.initialize(**init_kwargs):
                    break
                last_err = getattr(self._api, "last_error", lambda: "unknown")()
                if attempt < BRIDGE_INIT_ATTEMPTS and _bridge_error_retryable(last_err):
                    time.sleep(BRIDGE_INIT_DELAY_SEC)
                    continue
                if _bridge_error_auth(last_err):
                    raise RuntimeError(
                        f"MT5 authorization failed ({bridge_host}:{bridge_port}): "
                        f"{last_err}. "
                        "The Wine terminal rejected the broker session. Check "
                        "MT5_LOGIN, MT5_PASSWORD, and MT5_SERVER in .env, then open "
                        "http://localhost:6081/vnc.html and log in until the account "
                        "is connected. MetaQuotes demo accounts expire; create a new "
                        "demo in the terminal if needed. For offline runs set "
                        "MT5_MOCK=true."
                    )
                raise RuntimeError(
                    f"MT5 bridge initialize failed ({bridge_host}:{bridge_port}): "
                    f"{last_err}. "
                    "The RPyC port may be open while the Wine MT5 terminal is still "
                    "starting (IPC timeout). Wait 1–2 minutes after "
                    "`docker compose up metatrader5`, open http://localhost:6081/vnc.html "
                    "to confirm MT5 is logged in, then retry. "
                    "For offline runs set MT5_MOCK=true."
                )
            self._initialized = True
            if self.login and self.password and self.server:
                if not self._api.login(
                    int(self.login), password=self.password, server=self.server
                ):
                    login_err = getattr(self._api, "last_error", lambda: "unknown")()
                    raise RuntimeError(
                        f"MT5 login failed for server {self.server}: {login_err}. "
                        "Check MT5_LOGIN, MT5_PASSWORD, and MT5_SERVER in .env, or "
                        "log in manually via http://localhost:6081/vnc.html."
                    )
            return

        if mt5 is None:  # pragma: no cover - Windows-only path
            raise RuntimeError(
                "MetaTrader5 package is not installed. Install with: pip install MetaTrader5"
            )
        self._api = mt5
        init_kwargs: dict[str, Any] = {}
        if self.path:
            init_kwargs["path"] = self.path
        if not self._api.initialize(**init_kwargs):
            raise RuntimeError(f"MT5 initialize failed: {self._api.last_error()}")
        self._initialized = True
        if self.login and self.password and self.server:
            if not self._api.login(
                int(self.login), password=self.password, server=self.server
            ):
                self.close()
                raise RuntimeError(f"MT5 login failed: {self._api.last_error()}")

    def close(self) -> None:
        if not self._initialized or self._api is None:
            return
        try:
            if self.bridge:
                # Bridge close() disconnects only this client; the terminal keeps
                # running for other bots (use shutdown() to stop it globally).
                self._api.close()
            else:  # pragma: no cover - Windows-only path
                self._api.shutdown()
        finally:
            self._initialized = False

    def __enter__(self) -> MT5Client:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _timeframe(self, granularity: str) -> int:
        fallback = TIMEFRAME_FALLBACK.get(granularity, TIMEFRAME_FALLBACK["H1"])
        if self._api is None:
            return fallback
        return getattr(self._api, f"TIMEFRAME_{granularity}", fallback)

    def _symbol_digits(self, symbol: str) -> int:
        default = 3 if "JPY" in symbol else 5
        if self._api is None:
            return default
        info = self._api.symbol_info(symbol)
        if info is None:
            return default
        return int(info.digits)

    def _filling_candidates(self, symbol: str) -> list[int]:
        """Ordered list of order-filling modes to try for a symbol.

        Brokers accept different fill policies per symbol; picking the wrong one
        yields retcode 10030 (unsupported filling). We prefer the symbol's
        advertised mask, then fall back to the remaining modes.
        """
        assert self._api is not None
        fok = self._api.ORDER_FILLING_FOK
        ioc = self._api.ORDER_FILLING_IOC
        ret = self._api.ORDER_FILLING_RETURN
        info = self._api.symbol_info(symbol)
        mask = int(getattr(info, "filling_mode", 0) or 0)
        # Bit flags: SYMBOL_FILLING_FOK=1, SYMBOL_FILLING_IOC=2.
        preferred: list[int] = []
        if mask & 2:
            preferred.append(ioc)
        if mask & 1:
            preferred.append(fok)
        # Always keep the rest as fallbacks (dedup, preserve order).
        ordered = preferred + [ioc, fok, ret]
        seen: set[int] = set()
        result: list[int] = []
        for mode in ordered:
            if mode not in seen:
                seen.add(mode)
                result.append(mode)
        return result

    def _send_order(self, request: dict[str, Any], symbol: str) -> Any:
        """order_send with automatic filling-mode fallback on retcode 10030."""
        assert self._api is not None
        last = None
        for filling in self._filling_candidates(symbol):
            request["type_filling"] = filling
            last = self._api.order_send(request)
            if last is not None and last.retcode == self._api.TRADE_RETCODE_DONE:
                return last
            if getattr(last, "retcode", None) != 10030:
                # Only the unsupported-filling error is worth retrying.
                break
        return last

    def _normalize_instruments(self, instruments: list[str]) -> list[str]:
        return [to_mt5_symbol(i) for i in instruments]

    def _get_mock_price(self, symbol: str) -> float:
        base = self._base_prices.get(symbol, 1.0)
        fluctuation = base * random.uniform(-0.0002, 0.0002)
        return round(base + fluctuation, 5 if "JPY" not in symbol else 3)

    def _units_to_volume(self, symbol: str, units: int) -> float:
        volume = round(abs(units) / 100000, 2)
        return max(0.01, volume)

    def account_summary(self, account_id: str | None = None) -> dict[str, Any]:
        if self.mock:
            unrealized_pl = 0.0
            for trade in self._mock_trades:
                current_price = self._get_mock_price(trade["symbol"])
                entry_price = float(trade["price"])
                units = float(trade["currentUnits"])
                scale = 100.0 if "JPY" in trade["symbol"] else 1.0
                pl = (current_price - entry_price) * units * scale
                trade["unrealizedPL"] = f"{pl:.2f}"
                unrealized_pl += pl
            nav = self._mock_balance + unrealized_pl
            return {
                "broker": self.broker,
                "account": {
                    "id": account_id or self.login or "mt5-mock-account",
                    "alias": "MetaTrader 5 Mock Account",
                    "currency": self._mock_currency,
                    "balance": f"{self._mock_balance:.2f}",
                    "NAV": f"{nav:.2f}",
                    "unrealizedPL": f"{unrealized_pl:.2f}",
                    "openTradeCount": len(self._mock_trades),
                    "openPositionCount": len(
                        {t["instrument"] for t in self._mock_trades}
                    ),
                },
            }

        assert self._api is not None
        info = self._api.account_info()
        if info is None:
            raise RuntimeError(f"MT5 account_info failed: {self._api.last_error()}")
        positions = self._api.positions_get() or []
        return {
            "broker": self.broker,
            "account": {
                "id": str(info.login),
                "alias": info.name,
                "currency": info.currency,
                "balance": f"{info.balance:.2f}",
                "NAV": f"{info.equity:.2f}",
                "unrealizedPL": f"{info.profit:.2f}",
                "marginUsed": f"{info.margin:.2f}",
                "marginAvailable": f"{info.margin_free:.2f}",
                "openTradeCount": len(positions),
                "openPositionCount": len({p.symbol for p in positions}),
            },
        }

    def pricing(
        self, instruments: list[str], account_id: str | None = None
    ) -> dict[str, Any]:
        symbols = self._normalize_instruments(instruments)
        if self.mock:
            prices = []
            for symbol in symbols:
                mid = self._get_mock_price(symbol)
                spread = mid * 0.00015
                decimals = 3 if "JPY" in symbol else 5
                bid = round(mid - spread / 2, decimals)
                ask = round(mid + spread / 2, decimals)
                prices.append(
                    {
                        "type": "PRICE",
                        "instrument": to_pair_symbol(symbol),
                        "symbol": symbol,
                        "time": datetime.now(UTC).isoformat(),
                        "bids": [{"price": f"{bid:.{decimals}f}"}],
                        "asks": [{"price": f"{ask:.{decimals}f}"}],
                    }
                )
            return {"broker": self.broker, "prices": prices}

        assert self._api is not None
        prices = []
        for symbol in symbols:
            tick = self._api.symbol_info_tick(symbol)
            if tick is None:
                continue
            decimals = self._symbol_digits(symbol)
            prices.append(
                {
                    "type": "PRICE",
                    "instrument": to_pair_symbol(symbol),
                    "symbol": symbol,
                    "time": datetime.fromtimestamp(tick.time, UTC).isoformat(),
                    "bids": [{"price": f"{tick.bid:.{decimals}f}"}],
                    "asks": [{"price": f"{tick.ask:.{decimals}f}"}],
                }
            )
        return {"broker": self.broker, "prices": prices}

    def candles(
        self, instrument: str, count: int = 10, granularity: str = "H1"
    ) -> dict[str, Any]:
        symbol = to_mt5_symbol(instrument)
        if self.mock:
            mid = self._get_mock_price(symbol)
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
            decimals = 3 if "JPY" in symbol else 5
            for i in range(count):
                candle_time = current_time - (count - i) * delta
                volatility = mid * 0.002
                o = mid + random.uniform(-volatility, volatility)
                c = mid + random.uniform(-volatility, volatility)
                h = max(o, c) + random.uniform(0, volatility * 0.5)
                low_val = min(o, c) - random.uniform(0, volatility * 0.5)
                candles.append(
                    {
                        "complete": True,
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
                "broker": self.broker,
                "candles": candles,
                "instrument": to_pair_symbol(symbol),
                "symbol": symbol,
                "granularity": granularity,
            }

        assert self._api is not None
        timeframe = self._timeframe(granularity)
        rates = self._api.copy_rates_from_pos(symbol, timeframe, 0, count)
        if rates is None:
            raise RuntimeError(
                f"MT5 copy_rates_from_pos failed: {self._api.last_error()}"
            )
        decimals = self._symbol_digits(symbol)
        candles = []
        for rate in rates:
            candles.append(
                {
                    "complete": True,
                    "time": datetime.fromtimestamp(rate["time"], UTC).isoformat(),
                    "mid": {
                        "o": f"{rate['open']:.{decimals}f}",
                        "h": f"{rate['high']:.{decimals}f}",
                        "l": f"{rate['low']:.{decimals}f}",
                        "c": f"{rate['close']:.{decimals}f}",
                    },
                }
            )
        return {
            "broker": self.broker,
            "candles": candles,
            "instrument": to_pair_symbol(symbol),
            "symbol": symbol,
            "granularity": granularity,
        }

    def open_trades(self, account_id: str | None = None) -> dict[str, Any]:
        if self.mock:
            for trade in self._mock_trades:
                current_price = self._get_mock_price(trade["symbol"])
                entry_price = float(trade["price"])
                units = float(trade["currentUnits"])
                scale = 100.0 if "JPY" in trade["symbol"] else 1.0
                pl = (current_price - entry_price) * units * scale
                trade["unrealizedPL"] = f"{pl:.2f}"
            return {"broker": self.broker, "trades": self._mock_trades}

        assert self._api is not None
        positions = self._api.positions_get() or []
        trades = []
        for pos in positions:
            units = pos.volume * 100000
            if pos.type != self._api.ORDER_TYPE_BUY:
                units = -units
            trades.append(
                {
                    "id": str(pos.ticket),
                    "instrument": to_pair_symbol(pos.symbol),
                    "symbol": pos.symbol,
                    "price": f"{pos.price_open:.5f}",
                    "openTime": datetime.fromtimestamp(pos.time, UTC).isoformat(),
                    "state": "OPEN",
                    "initialUnits": str(int(units)),
                    "currentUnits": str(int(units)),
                    "unrealizedPL": f"{pos.profit:.2f}",
                }
            )
        return {"broker": self.broker, "trades": trades}

    def open_positions(self, account_id: str | None = None) -> dict[str, Any]:
        trades = self.open_trades(account_id)["trades"]
        pos_map: dict[str, dict[str, Any]] = {}
        for trade in trades:
            inst = trade["instrument"]
            units = int(trade["currentUnits"])
            pl = float(trade["unrealizedPL"])
            price = float(trade["price"])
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

        positions = []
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
            positions.append(
                {
                    "instrument": inst,
                    "long": {
                        "units": str(data["long_units"]),
                        "averagePrice": f"{long_avg:.5f}"
                        if data["long_units"]
                        else "0",
                        "unrealizedPL": f"{data['long_pl']:.2f}",
                    },
                    "short": {
                        "units": str(data["short_units"]),
                        "averagePrice": f"{short_avg:.5f}"
                        if data["short_units"]
                        else "0",
                        "unrealizedPL": f"{data['short_pl']:.2f}",
                    },
                    "unrealizedPL": f"{(data['long_pl'] + data['short_pl']):.2f}",
                }
            )
        return {"broker": self.broker, "positions": positions}

    def create_market_order(
        self,
        instrument: str,
        units: int,
        *,
        account_id: str | None = None,
        dry_run: bool = True,
    ) -> dict[str, Any]:
        symbol = to_mt5_symbol(instrument)
        volume = self._units_to_volume(symbol, units)
        order = {
            "type": "MARKET",
            "instrument": to_pair_symbol(symbol),
            "symbol": symbol,
            "units": str(units),
            "volume": volume,
        }
        if self.mock:
            if dry_run:
                return {
                    "broker": self.broker,
                    "dry_run": True,
                    "order": order,
                    "message": "Order not sent. Pass dry_run=False to execute on MT5.",
                }
            decimals = 3 if "JPY" in symbol else 5
            price = self._get_mock_price(symbol)
            self._mock_order_id_counter += 1
            self._mock_trade_id_counter += 1
            trade = {
                "id": str(self._mock_trade_id_counter),
                "instrument": to_pair_symbol(symbol),
                "symbol": symbol,
                "price": f"{price:.{decimals}f}",
                "openTime": datetime.now(UTC).isoformat(),
                "state": "OPEN",
                "initialUnits": str(units),
                "currentUnits": str(units),
                "unrealizedPL": "0.00",
            }
            self._mock_trades.append(trade)
            return {
                "broker": self.broker,
                "orderFillTransaction": {
                    "id": str(self._mock_order_id_counter),
                    "instrument": to_pair_symbol(symbol),
                    "units": str(units),
                    "volume": volume,
                    "price": f"{price:.{decimals}f}",
                    "tradesOpened": [{"tradeID": trade["id"], "units": str(units)}],
                },
            }

        if dry_run:
            return {
                "broker": self.broker,
                "dry_run": True,
                "order": order,
                "message": "Order not sent. Pass dry_run=False to execute on MT5.",
            }

        assert self._api is not None
        tick = self._api.symbol_info_tick(symbol)
        if tick is None:
            raise RuntimeError(
                f"MT5 symbol tick unavailable for {symbol}: {self._api.last_error()}"
            )
        request = {
            "action": self._api.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": volume,
            "type": self._api.ORDER_TYPE_BUY
            if units > 0
            else self._api.ORDER_TYPE_SELL,
            "price": tick.ask if units > 0 else tick.bid,
            "deviation": 20,
            "magic": 88001,
            "comment": "baham forex agent",
            "type_time": self._api.ORDER_TIME_GTC,
        }
        result = self._send_order(request, symbol)
        if result is None or result.retcode != self._api.TRADE_RETCODE_DONE:
            detail = (
                _json_safe(result) if result is not None else self._api.last_error()
            )
            retcode = getattr(result, "retcode", None)
            if retcode == 10027:
                raise RuntimeError(
                    "MT5 order rejected: AutoTrading is disabled in the terminal. "
                    "Enable the 'Algo Trading' button in the MT5 window "
                    "(Ctrl+E via the VNC UI at http://localhost:6081/vnc.html), "
                    f"then retry. Detail: {detail}"
                )
            raise RuntimeError(f"MT5 order_send failed: {detail}")
        return {"broker": self.broker, "orderFillTransaction": _json_safe(result)}

    def close_trade(
        self, trade_id: str, units: str = "ALL", account_id: str | None = None
    ) -> dict[str, Any]:
        if self.mock:
            target = next((t for t in self._mock_trades if t["id"] == trade_id), None)
            if target is None:
                raise ValueError(f"Trade {trade_id} not found")
            self._mock_trades.remove(target)
            pl = float(target["unrealizedPL"])
            self._mock_balance += pl
            self._mock_order_id_counter += 1
            return {
                "broker": self.broker,
                "orderFillTransaction": {
                    "id": str(self._mock_order_id_counter),
                    "pl": f"{pl:.2f}",
                    "tradesClosed": [
                        {"tradeID": trade_id, "units": target["currentUnits"]}
                    ],
                },
            }

        assert self._api is not None
        ticket = int(trade_id)
        positions = self._api.positions_get(ticket=ticket)
        if not positions:
            raise ValueError(f"Trade {trade_id} not found")
        pos = positions[0]
        tick = self._api.symbol_info_tick(pos.symbol)
        if tick is None:
            raise RuntimeError(
                f"MT5 tick unavailable for {pos.symbol}: {self._api.last_error()}"
            )
        is_buy = pos.type == self._api.ORDER_TYPE_BUY
        request = {
            "action": self._api.TRADE_ACTION_DEAL,
            "position": ticket,
            "symbol": pos.symbol,
            "volume": pos.volume,
            "type": self._api.ORDER_TYPE_SELL if is_buy else self._api.ORDER_TYPE_BUY,
            "price": tick.bid if is_buy else tick.ask,
            "deviation": 20,
            "magic": 88001,
            "comment": "baham forex agent close",
            "type_time": self._api.ORDER_TIME_GTC,
        }
        result = self._send_order(request, pos.symbol)
        if result is None or result.retcode != self._api.TRADE_RETCODE_DONE:
            detail = (
                _json_safe(result) if result is not None else self._api.last_error()
            )
            raise RuntimeError(f"MT5 close order failed: {detail}")
        return {"broker": self.broker, "orderFillTransaction": _json_safe(result)}

    def list_instruments(self, account_id: str | None = None) -> dict[str, Any]:
        if self.mock:
            return {
                "broker": self.broker,
                "instruments": [
                    {
                        "name": to_pair_symbol(name),
                        "symbol": name,
                        "type": "CURRENCY",
                        "displayName": to_pair_symbol(name).replace("_", "/"),
                    }
                    for name in self._base_prices
                ],
            }

        assert self._api is not None
        symbols = self._api.symbols_get() or []
        instruments = []
        for symbol in symbols[:200]:
            instruments.append(
                {
                    "name": to_pair_symbol(symbol.name),
                    "symbol": symbol.name,
                    "type": "CURRENCY"
                    if symbol.path.startswith("Forex")
                    else symbol.path,
                    "displayName": symbol.description or symbol.name,
                }
            )
        return {"broker": self.broker, "instruments": instruments}

    def smoke_test(self) -> dict[str, Any]:
        summary = self.account_summary()
        prices = self.pricing(["EURUSD", "GBPUSD"])
        return {
            "broker": self.broker,
            "mock": self.mock,
            "bridge": self.bridge,
            "summary": summary,
            "sample_prices": prices,
        }


def smoke_test_json() -> str:
    with MT5Client() as client:
        return json.dumps(client.smoke_test(), indent=2)
