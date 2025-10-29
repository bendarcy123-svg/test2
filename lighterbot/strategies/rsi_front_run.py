"""RSI front-run strategy to anticipate common oversold/overbought triggers."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from lighterbot.exchange import OrderSide
from lighterbot.strategies.base import Strategy, StrategySignal
from lighterbot.strategies.risk_utils import derive_risk_envelope


class RSIFrontRunStrategy(Strategy):
    """
    Attempts to position just ahead of traditional RSI reversal triggers.

    By default many bots react at RSI <= 30 (oversold) or >= 70 (overbought). This strategy
    introduces a configurable buffer so we can act slightly sooner (e.g. at 31/69) while
    still requiring confirmation via RSI direction.
    """

    name = "rsi_front_run"

    def __init__(
        self,
        *,
        period: int = 14,
        lower_trigger: float = 30.0,
        upper_trigger: float = 70.0,
        front_run_buffer: float = 1.0,
        target_notional_multiplier: float = 1.0,
        max_long_inventory: Optional[float] = None,
        max_short_inventory: Optional[float] = None,
        inventory_guard_ratio: float = 0.95,
        min_confidence: float = 0.15,
        direction_confirmation_bars: int = 2,
        max_volatility_tier: str = "high",
    ) -> None:
        if lower_trigger >= upper_trigger:
            raise ValueError("lower_trigger must be < upper_trigger")
        self.period = max(1, int(period))
        self.lower_trigger = float(lower_trigger)
        self.upper_trigger = float(upper_trigger)
        self.buffer = max(0.0, float(front_run_buffer))
        self.target_notional_multiplier = max(0.0, float(target_notional_multiplier))
        self.max_long_inventory = abs(max_long_inventory) if max_long_inventory is not None else None
        self.max_short_inventory = abs(max_short_inventory) if max_short_inventory is not None else None
        self.min_confidence = max(0.0, min(float(min_confidence), 1.0))
        ratio = max(0.0, min(float(inventory_guard_ratio), 1.0))
        self._inventory_guard_ratio = ratio
        self._direction_confirmation = max(1, int(direction_confirmation_bars))
        tiers = {"low": 0, "medium": 1, "high": 2}
        self._max_vol_tier_value = tiers.get(max_volatility_tier.lower(), tiers["high"])

    def _long_threshold(self) -> Optional[float]:
        if self.max_long_inventory is None:
            return None
        if self._inventory_guard_ratio <= 0:
            return self.max_long_inventory
        return self.max_long_inventory * self._inventory_guard_ratio

    def _short_threshold(self) -> Optional[float]:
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
            if len(candles) < self.period + 5:
                continue
            closes = [float(row["close"]) for row in candles if "close" in row]
            if len(closes) < self.period + 5:
                continue

            prices = pd.Series(closes)
            rsi_series = self._compute_rsi(prices)
            if rsi_series is None or len(rsi_series) < 2:
                continue

            current_rsi = float(rsi_series.iloc[-1])
            prev_rsi = float(rsi_series.iloc[-2])
            last_price = float(prices.iloc[-1])
            if not np.isfinite(current_rsi) or not np.isfinite(prev_rsi) or last_price <= 0:
                continue

            position = positions.get(market_id, 0.0)
            envelope = derive_risk_envelope(candles, last_price)
            if envelope and not self._volatility_allowed(envelope.tier):
                continue

            buffer_lower = self.lower_trigger + self.buffer
            buffer_upper = self.upper_trigger - self.buffer

            def _confidence(distance: float, denom: float) -> float:
                if denom <= 1e-9:
                    return 1.0
                return max(self.min_confidence, min(1.0, distance / denom))

            # Front-run oversold bounce
            if current_rsi <= buffer_lower and prev_rsi > buffer_lower:
                long_threshold = self._long_threshold()
                if long_threshold is not None and position >= long_threshold:
                    continue
                if not self._confirmed_direction(rsi_series, target=buffer_lower, long=True):
                    continue
                distance = max(0.0, buffer_lower - current_rsi)
                denom = max(1e-9, buffer_lower - self.lower_trigger)
                confidence = _confidence(distance, denom)
                metadata = {
                    "rsi": current_rsi,
                    "previous_rsi": prev_rsi,
                    "trigger": buffer_lower,
                    "baseline_trigger": self.lower_trigger,
                    "direction": "long",
                }
                if envelope:
                    metadata.update(
                        {
                            "risk_tier": envelope.tier,
                            "atr": envelope.atr,
                            "atr_ratio": envelope.atr_ratio,
                        }
                    )
                target_notional = last_price * self.target_notional_multiplier if self.target_notional_multiplier else last_price
                signals.append(
                    StrategySignal(
                        market_id=market_id,
                        side=OrderSide.BUY,
                        confidence=float(confidence),
                        target_notional=float(target_notional),
                        price=last_price,
                        metadata=metadata,
                        risk_tier=envelope.tier if envelope else None,
                        stop_loss_pct=envelope.stop_loss_pct if envelope else None,
                        take_profit_pct=envelope.take_profit_pct if envelope else None,
                        source=self.name,
                    )
                )

            # Front-run overbought reversal
            elif current_rsi >= buffer_upper and prev_rsi < buffer_upper:
                short_threshold = self._short_threshold()
                if short_threshold is not None and position <= -short_threshold:
                    continue
                if not self._confirmed_direction(rsi_series, target=buffer_upper, long=False):
                    continue
                distance = max(0.0, current_rsi - buffer_upper)
                denom = max(1e-9, self.upper_trigger - buffer_upper)
                confidence = _confidence(distance, denom)
                metadata = {
                    "rsi": current_rsi,
                    "previous_rsi": prev_rsi,
                    "trigger": buffer_upper,
                    "baseline_trigger": self.upper_trigger,
                    "direction": "short",
                }
                if envelope:
                    metadata.update(
                        {
                            "risk_tier": envelope.tier,
                            "atr": envelope.atr,
                            "atr_ratio": envelope.atr_ratio,
                        }
                    )
                target_notional = last_price * self.target_notional_multiplier if self.target_notional_multiplier else last_price
                signals.append(
                    StrategySignal(
                        market_id=market_id,
                        side=OrderSide.SELL,
                        confidence=float(confidence),
                        target_notional=float(target_notional),
                        price=last_price,
                        metadata=metadata,
                        risk_tier=envelope.tier if envelope else None,
                        stop_loss_pct=envelope.stop_loss_pct if envelope else None,
                        take_profit_pct=envelope.take_profit_pct if envelope else None,
                        source=self.name,
                    )
                )

        return signals

    def _compute_rsi(self, prices: pd.Series) -> Optional[pd.Series]:
        if prices.empty:
            return None
        delta = prices.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(self.period).mean()
        avg_loss = loss.rolling(self.period).mean()
        avg_loss = avg_loss.replace(0, np.nan)
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def _confirmed_direction(self, series: pd.Series, *, target: float, long: bool) -> bool:
        window = series.dropna().iloc[-self._direction_confirmation :]
        if len(window) < self._direction_confirmation:
            return True
        if long:
            return all(value <= target for value in window)
        return all(value >= target for value in window)

    def _volatility_allowed(self, tier: Optional[str]) -> bool:
        if not tier:
            return True
        tiers = {"low": 0, "medium": 1, "high": 2}
        return tiers.get(tier.lower(), 2) <= self._max_vol_tier_value
