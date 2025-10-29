"""Lightweight helpers shared by strategy modules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence


@dataclass(frozen=True)
class RiskEnvelope:
    tier: str
    atr: float
    atr_ratio: float
    stop_loss_pct: float
    take_profit_pct: float


def _true_range(high: float, low: float, prev_close: float) -> float:
    return max(high - low, abs(high - prev_close), abs(low - prev_close))


def derive_risk_envelope(candles: Sequence[Dict], last_price: float) -> Optional[RiskEnvelope]:
    """
    Compute a coarse-grained volatility tier and matching risk margins.

    The input candles are expected to be sorted ascending by time and contain
    ``high``, ``low``, and ``close`` values.
    """

    if last_price <= 0 or len(candles) < 15:
        return None

    closes = []
    ranges = []
    prev_close: Optional[float] = None
    for candle in candles[-30:]:
        try:
            high = float(candle["high"])
            low = float(candle["low"])
            close = float(candle["close"])
        except (KeyError, TypeError, ValueError):
            continue
        if high <= 0 or low <= 0 or close <= 0:
            continue
        if prev_close is not None:
            ranges.append(_true_range(high, low, prev_close))
        prev_close = close
        closes.append(close)

    if len(ranges) < 5:
        return None

    atr = sum(ranges[-14:]) / len(ranges[-14:])
    atr_ratio = atr / last_price if last_price > 0 else 0.0

    if atr_ratio < 0.005:
        tier = "low"
        stop, take = 0.004, 0.008
    elif atr_ratio < 0.015:
        tier = "medium"
        stop, take = 0.01, 0.02
    else:
        tier = "high"
        stop, take = 0.015, 0.03

    return RiskEnvelope(
        tier=tier,
        atr=atr,
        atr_ratio=atr_ratio,
        stop_loss_pct=stop,
        take_profit_pct=take,
    )
