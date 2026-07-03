from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_dotenv(path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from a .env file into os.environ (without overwriting)."""
    env_path = path or PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'\"")
        os.environ.setdefault(key, value)


@dataclass(frozen=True)
class OandaConfig:
    hostname: str
    streaming_hostname: str
    port: int
    ssl: bool
    token: str
    username: str
    active_account: str
    accounts: list[str]

    @property
    def base_url(self) -> str:
        scheme = "https" if self.ssl else "http"
        port_suffix = (
            ""
            if (self.ssl and self.port == 443) or (not self.ssl and self.port == 80)
            else f":{self.port}"
        )
        return f"{scheme}://{self.hostname}{port_suffix}"

    @classmethod
    def from_env(cls) -> OandaConfig:
        load_dotenv()
        token = os.getenv("OANDA_TOKEN", "")
        if not token or token == "your-practice-token-here":
            raise RuntimeError("Set OANDA_TOKEN in .env (copy from .env.example).")
        accounts_raw = os.getenv("OANDA_ACCOUNTS", "")
        accounts = [a.strip() for a in accounts_raw.split(",") if a.strip()]
        return cls(
            hostname=os.getenv("OANDA_HOSTNAME", "api-fxpractice.oanda.com"),
            streaming_hostname=os.getenv(
                "OANDA_STREAMING_HOSTNAME", "stream-fxpractice.oanda.com"
            ),
            port=int(os.getenv("OANDA_PORT", "443")),
            ssl=os.getenv("OANDA_SSL", "true").lower() in {"1", "true", "yes"},
            token=token,
            username=os.getenv("OANDA_USERNAME", "user"),
            active_account=os.getenv(
                "OANDA_ACTIVE_ACCOUNT", accounts[0] if accounts else ""
            ),
            accounts=accounts,
        )


def agent_model() -> str:
    load_dotenv()
    return os.getenv("AGENT_MODEL") or os.getenv("MODEL") or "llama-3.1-8b-instant"
