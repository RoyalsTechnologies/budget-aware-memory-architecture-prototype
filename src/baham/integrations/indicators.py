"""Lightweight technical indicators for the forex agent.

Pure, dependency-free functions so they work identically against mock candles
and live MetaTrader 5 data (via the bridge). Kept framework-agnostic.
"""

from __future__ import annotations


def compute_rsi(closes: list[float], period: int = 14) -> float | None:
    """Wilder's Relative Strength Index over a list of closing prices.

    Returns the latest RSI value in [0, 100], or ``None`` when there are fewer
    than ``period + 1`` closes (not enough data to seed the average).
    """
    if period < 1:
        raise ValueError("period must be >= 1")
    if len(closes) < period + 1:
        return None

    gains = 0.0
    losses = 0.0
    for i in range(1, period + 1):
        delta = closes[i] - closes[i - 1]
        if delta >= 0:
            gains += delta
        else:
            losses -= delta
    avg_gain = gains / period
    avg_loss = losses / period

    # Wilder smoothing across the remaining closes.
    for i in range(period + 1, len(closes)):
        delta = closes[i] - closes[i - 1]
        gain = delta if delta > 0 else 0.0
        loss = -delta if delta < 0 else 0.0
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period

    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 2)


def rsi_signal(rsi: float, *, overbought: float = 70.0, oversold: float = 30.0) -> str:
    """Classify an RSI value into a coarse trading signal."""
    if rsi >= overbought:
        return "overbought"
    if rsi <= oversold:
        return "oversold"
    return "neutral"
