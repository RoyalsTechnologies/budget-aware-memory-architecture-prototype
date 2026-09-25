#!/usr/bin/env python3
"""Connect to the MT5 bridge using credentials from .env (never printed)."""

from __future__ import annotations

import time

from baham.config import load_dotenv

load_dotenv()

import os  # noqa: E402

from siliconmetatrader5 import MetaTrader5  # noqa: E402


def main() -> int:
    login = int(os.environ["MT5_LOGIN"])
    password = os.environ["MT5_PASSWORD"]
    server = os.environ.get("MT5_SERVER", "MetaQuotes-Demo")
    host = os.environ.get("MT5_BRIDGE_HOST", "localhost")
    port = int(os.environ.get("MT5_BRIDGE_PORT", "8001"))

    mt5 = MetaTrader5(host=host, port=port, keepalive=True)
    init_kwargs = {"login": login, "password": password, "server": server}
    for attempt in range(1, 6):
        if mt5.initialize(**init_kwargs):
            break
        err = mt5.last_error()
        print(f"initialize attempt {attempt}/5 failed: {err}")
        text = str(err).lower()
        if "authorization failed" in text or (
            isinstance(err, tuple) and err and err[0] == -6
        ):
            print(
                "Broker authorization failed (-6), not an IPC timeout. "
                "Open http://localhost:6081/vnc.html → File → Login to Trade Account "
                "with MT5_LOGIN / MT5_PASSWORD / MT5_SERVER from .env "
                "(MetaQuotes demos expire). For offline runs set MT5_MOCK=true."
            )
            return 1
        time.sleep(15)
    else:
        print("Could not initialize MT5 bridge (IPC timeout).")
        print("Ensure MT5 is logged in via http://localhost:6081/vnc.html")
        return 1

    # initialize() already authenticated; login() is a no-op check for session health
    if not mt5.login(login, password=password, server=server):
        print(f"login failed: {mt5.last_error()} (server={server})")
        mt5.close()
        return 1

    info = mt5.account_info()
    if not info:
        print(f"account_info unavailable: {mt5.last_error()}")
        mt5.close()
        return 1

    d = info._asdict()
    print(
        "connected:",
        {
            "login": d.get("login"),
            "server": d.get("server"),
            "balance": d.get("balance"),
            "currency": d.get("currency"),
            "trade_allowed": d.get("trade_allowed"),
        },
    )
    mt5.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
