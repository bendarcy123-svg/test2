"""Momentum strategy based on moving-average crossovers."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from lighterbot.exchange import OrderSide
from lighterbot.strategies.base import Strategy, StrategySignal
from lighterbot.strategies.risk_utils import derive_risk_envelope


class MomentumStrategy(Strategy):
    """Generates signals when a short-term MA crosses a long-term MA."""

    name = "momentum"

    def __init__(
        self,
        short_window: int = 12,
        long_window: int = 26,
        min_confidence: float = 0.2,
        max_long_inventory: Optional[float] = None,
        max_short_inventory: Optional[float] = None,
        inventory_guard_ratio: float = 0.95,
        trend_confirmation_bars: int = 2,
        max_volatility_tier: str = "high",
    ) -> None:
        if short_window >= long_window:
            raise ValueError("short_window must be < long_window")
        self.short_window = int(short_window)
        self.long_window = int(long_window)
        self.min_confidence = float(min_confidence)
        self.max_long_inventory = abs(max_long_inventory) if max_long_inventory is not None else None
        self.max_short_inventory = abs(max_short_inventory) if max_short_inventory is not None else None
        ratio = max(0.0, min(float(inventory_guard_ratio), 1.0))
        self._inventory_guard_ratio = ratio
        self._trend_confirmation = max(1, int(trend_confirmation_bars))
        tiers = {"low": 0, "medium": 1, "high": 2}
        self._max_vol_tier_value = tiers.get(max_volatility_tier.lower(), tiers["high"])

    def _long_limit_threshold(self) -> Optional[float]:
        if self.max_long_inventory is None:
            return None
        if self._inventory_guard_ratio <= 0:
            return self.max_long_inventory
        return self.max_long_inventory * self._inventory_guard_ratio

    def _short_limit_threshold(self) -> Optional[float]:
        if self.max_short_inventory is None:
            return None
        if self._inventory_guard_ratio <= 0:
            return self.max_short_inventory
        return self.max_short_inventory * self._inventory_guard_ratio

    async def generate_signals(
        self,
        market_data: Dict[str, Dict[str, List[Dict]]],
        positions: Dict[str, float],
    ) -> Iterable[StrategySignal]:
        signals: List[StrategySignal] = []
        for market_id, payload in market_data.items():
            candles = payload.get("candles") or []
            if len(candles) < self.long_window + 5:
                continue

            closes = [float(row.get("close", 0)) for row in candles if "close" in row]
            if len(closes) < self.long_window + 5:
                continue

            prices = pd.Series(closes, dtype="float64")
            short_ma = prices.rolling(self.short_window).mean()
            long_ma = prices.rolling(self.long_window).mean()
            if short_ma.isna().any() or long_ma.isna().any():
                continue

            momentum_series = short_ma - long_ma
            if len(momentum_series) < self._trend_confirmation + 1:
                continue

            latest_short = short_ma.iloc[-1]
            latest_long = long_ma.iloc[-1]
            prev_short = short_ma.iloc[-2]
            prev_long = long_ma.iloc[-2]
            momentum = latest_short - latest_long
            prev_momentum = prev_short - prev_long
            if np.isnan(momentum) or np.isnan(prev_momentum):
                continue

            position = positions.get(market_id, 0.0)
            last_price = float(prices.iloc[-1])
            envelope = derive_risk_envelope(candles, last_price)
            if envelope and not self._volatility_allowed(envelope.tier):
                continue

            def _confidence() -> float:
                denom = max(abs(latest_long), 1e-6)
                return min(1.0, abs(momentum) / denom)

            recent_window = momentum_series.iloc[-self._trend_confirmation :]

            if momentum > 0 and prev_momentum <= 0:
                long_threshold = self._long_limit_threshold()
                if long_threshold is not None and position >= long_threshold:
                    continue
                if not all(recent_window > 0):
                    continue
                confidence = max(self.min_confidence, _confidence())
                metadata = {"momentum": float(momentum), "position": float(position)}
                if envelope:
                    metadata.update(
                        {
                            "risk_tier": envelope.tier,
                            "atr": envelope.atr,
                            "atr_ratio": envelope.atr_ratio,
                        }
                    )
                signals.append(
                    StrategySignal(
                        market_id=market_id,
                        side=OrderSide.BUY,
                        confidence=float(confidence),
                        target_notional=last_price,
                        metadata=metadata,
                        risk_tier=envelope.tier if envelope else None,
                        stop_loss_pct=envelope.stop_loss_pct if envelope else None,
                        take_profit_pct=envelope.take_profit_pct if envelope else None,
                        source=self.name,
                    )
                )
            elif momentum < 0 and prev_momentum >= 0:
                short_threshold = self._short_limit_threshold()
                if short_threshold is not None and position <= -short_threshold:
                    continue
                if not all(recent_window < 0):
                    continue
                confidence = max(self.min_confidence, _confidence())
                metadata = {"momentum": float(momentum), "position": float(position)}
                if envelope:
                    metadata.update(
                        {
                            "risk_tier": envelope.tier,
                            "atr": envelope.atr,
                            "atr_ratio": envelope.atr_ratio,
                        }
                    )
                signals.append(
                    StrategySignal(
                        market_id=market_id,
                        side=OrderSide.SELL,
                        confidence=float(confidence),
                        target_notional=last_price,
                        metadata=metadata,
                        risk_tier=envelope.tier if envelope else None,
                        stop_loss_pct=envelope.stop_loss_pct if envelope else None,
                        take_profit_pct=envelope.take_profit_pct if envelope else None,
                        source=self.name,
                    )
                )
        return signals

    def _volatility_allowed(self, tier: Optional[str]) -> bool:
        if not tier:
            return True
        tiers = {"low": 0, "medium": 1, "high": 2}
        return tiers.get(tier.lower(), 2) <= self._max_vol_tier_value
