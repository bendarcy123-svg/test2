"""High-frequency market micro-structure scalping strategy."""

from __future__ import annotations

import os
from typing import Dict, Iterable, List, Optional

from lighterbot.exchange import OrderSide
from lighterbot.strategies.base import Strategy, StrategySignal
from lighterbot.strategies.risk_utils import derive_risk_envelope


_TIER_ORDER = {"low": 0, "medium": 1, "high": 2}


def _volatility_allows(tier: Optional[str], max_tier: Optional[str]) -> bool:
    if max_tier is None or tier is None:
        return True
    return _TIER_ORDER.get(tier, 0) <= _TIER_ORDER.get(max_tier, 0)


def _spread_bps(orderbook: Dict) -> Optional[float]:
    if not isinstance(orderbook, dict):
        return None
    bids = orderbook.get("bids") or []
    asks = orderbook.get("asks") or []
    if not bids or not asks:
        return None
    best_bid = float(bids[0][0])
    best_ask = float(asks[0][0])
    mid = 0.5 * (best_bid + best_ask)
    if mid <= 0:
        return None
    return ((best_ask - best_bid) / mid) * 10_000.0


def _depth_ok(orderbook: Dict, levels: int, min_total: float) -> bool:
    if not isinstance(orderbook, dict):
        return False
    bids = orderbook.get("bids") or []
    asks = orderbook.get("asks") or []
    if not bids or not asks:
        return False
    def tot(rows: List[List[float]], n: int) -> float:
        acc = 0.0
        for price, size in rows[:n]:
            try:
                acc += float(size)
            except Exception:
                continue
        return acc
    return (tot(bids, levels) + tot(asks, levels)) >= float(min_total)


class MicroScalpingStrategy(Strategy):
    """Order book imbalance driven scalping entries."""

    name = "scalping"

    def __init__(
        self,
        *,
        imbalance_threshold: float = 0.65,
        imbalance_buffer: float = 0.05,
        min_confidence: float = 0.55,
        target_notional: float = 50.0,
        max_long_inventory: Optional[float] = None,
        max_short_inventory: Optional[float] = None,
        inventory_guard_ratio: float = 0.9,
        max_volatility_tier: Optional[str] = None,
        # NEW: microstructure quality gates + time/cooldown
        spread_bps_max: float = 6.0,
        min_total_depth: float = 50.0,
        depth_levels: int = 5,
        hold_bars: Optional[int] = 24,     # optional bars-based time stop (e.g., 24*5s = 2 min)
        cooldown_bars: int = 6,
    ) -> None:
        self.imbalance_threshold = max(0.0, min(1.0, imbalance_threshold))
        self.imbalance_buffer = max(0.0, min(0.3, imbalance_buffer))
        self.min_confidence = max(0.0, min(1.0, min_confidence))
        self.target_notional = max(1.0, float(target_notional))
        self.max_long_inventory = abs(max_long_inventory) if max_long_inventory is not None else None
        self.max_short_inventory = abs(max_short_inventory) if max_short_inventory is not None else None
        self.inventory_guard_ratio = max(0.0, min(1.0, inventory_guard_ratio))
        self.max_volatility_tier = max_volatility_tier.lower() if isinstance(max_volatility_tier, str) else None

        self.spread_bps_max = max(0.0, float(spread_bps_max))
        self.min_total_depth = max(0.0, float(min_total_depth))
        self.depth_levels = max(1, int(depth_levels))
        self.hold_bars = int(hold_bars) if hold_bars is not None else None
        self.cooldown_bars = max(0, int(cooldown_bars))

        default_tp = float(os.getenv("SCALPING_BRACKET_TP_PCT", os.getenv("RISK_TAKE_PROFIT_PCT", "0.006")) or 0.0)
        default_sl = float(os.getenv("SCALPING_BRACKET_SL_PCT", os.getenv("RISK_STOP_LOSS_PCT", "0.004")) or 0.0)
        self.take_profit_pct = max(0.0, default_tp)
        self.stop_loss_pct = max(0.0, default_sl)

        # per-market state for time-stop/cooldown
        self._pos_cache: Dict[str, float] = {}
        self._entry_idx: Dict[str, int] = {}
        self._cooldown_until_idx: Dict[str, int] = {}

    def _compute_imbalance(self, orderbook: Dict) -> Optional[float]:
        bids = orderbook.get("bids") or []
        asks = orderbook.get("asks") or []
        if not bids or not asks:
            return None

        def _depth_total(rows: List[List[float]], levels: int = 5) -> float:
            total = 0.0
            for price, size in rows[:levels]:
                try:
                    total += float(size)
                except (TypeError, ValueError):
                    continue
            return total

        bid_volume = _depth_total(bids)
        ask_volume = _depth_total(asks)
        depth_sum = bid_volume + ask_volume
        if depth_sum <= 0:
            return None
        return (bid_volume - ask_volume) / depth_sum

    async def generate_signals(
        self,
        market_data: Dict[str, Dict[str, Dict]],
        positions: Dict[str, float],
    ) -> Iterable[StrategySignal]:
        signals: List[StrategySignal] = []

        for market_id, payload in market_data.items():
            orderbook = payload.get("orderbook")
            mid_price = payload.get("mid_price")
            candles = payload.get("candles") or []

            if not isinstance(orderbook, dict) or mid_price is None or mid_price <= 0:
                continue

            # Quality gates
            spr = _spread_bps(orderbook)
            if spr is None or spr > self.spread_bps_max:
                continue
            if not _depth_ok(orderbook, self.depth_levels, self.min_total_depth):
                continue

            # Volatility gate
            envelope = derive_risk_envelope(candles, float(mid_price))
            if envelope and not _volatility_allows(envelope.tier, self.max_volatility_tier):
                continue

            imbalance = self._compute_imbalance(orderbook)
            if imbalance is None:
                continue

            # Track entry index from observed positions for time-stop/cooldown
            current_pos = float(positions.get(market_id, 0.0))
            prev_pos = float(self._pos_cache.get(market_id, 0.0))
            last_idx = (len(candles) - 1) if candles else 0

            if prev_pos == 0.0 and current_pos != 0.0:
                self._entry_idx[market_id] = last_idx
            elif current_pos == 0.0:
                self._entry_idx.pop(market_id, None)

            self._pos_cache[market_id] = current_pos

            # Time stop
            if self.hold_bars is not None and market_id in self._entry_idx:
                if current_pos > 0.0 and last_idx >= self._entry_idx[market_id] + self.hold_bars:
                    signals.append(StrategySignal(
                        market_id=market_id,
                        side=OrderSide.SELL,
                        confidence=1.0,
                        target_notional=self.target_notional,
                        price=float(mid_price),
                        reduce_only=True,
                        metadata={"exit_reason": "time_stop", "hold_bars": self.hold_bars, "source_strategies": ["scalping"]},
                        stop_loss_pct=self.stop_loss_pct,
                        take_profit_pct=self.take_profit_pct,
                        risk_tier=envelope.tier if envelope else None,
                        source=self.name,
                    ))
                    self._cooldown_until_idx[market_id] = last_idx + self.cooldown_bars
                    continue
                if current_pos < 0.0 and last_idx >= self._entry_idx[market_id] + self.hold_bars:
                    signals.append(StrategySignal(
                        market_id=market_id,
                        side=OrderSide.BUY,
                        confidence=1.0,
                        target_notional=self.target_notional,
                        price=float(mid_price),
                        reduce_only=True,
                        metadata={"exit_reason": "time_stop", "hold_bars": self.hold_bars, "source_strategies": ["scalping"]},
                        stop_loss_pct=self.stop_loss_pct,
                        take_profit_pct=self.take_profit_pct,
                        risk_tier=envelope.tier if envelope else None,
                        source=self.name,
                    ))
                    self._cooldown_until_idx[market_id] = last_idx + self.cooldown_bars
                    continue

            # Cooldown
            if self._cooldown_until_idx.get(market_id, -1) > last_idx:
                continue

            # Entries
            if imbalance > self.imbalance_threshold and current_pos <= 0.0:
                confidence = min(1.0, imbalance)
                if confidence >= self.min_confidence:
                    signals.append(
                        StrategySignal(
                            market_id=market_id,
                            side=OrderSide.BUY,
                            confidence=confidence,
                            target_notional=self.target_notional,
                            price=float(mid_price),
                            metadata={"source_strategies": ["scalping"], "orderbook_imbalance": float(imbalance)},
                            stop_loss_pct=self.stop_loss_pct,
                            take_profit_pct=self.take_profit_pct,
                            risk_tier=envelope.tier if envelope else None,
                            source=self.name,
                        )
                    )
                    continue

            lower_threshold = -self.imbalance_threshold
            if imbalance < lower_threshold and current_pos >= 0.0:
                confidence = min(1.0, abs(imbalance))
                if confidence >= self.min_confidence:
                    signals.append(
                        StrategySignal(
                            market_id=market_id,
                            side=OrderSide.SELL,
                            confidence=confidence,
                            target_notional=self.target_notional,
                            price=float(mid_price),
                            metadata={"source_strategies": ["scalping"], "orderbook_imbalance": float(imbalance)},
                            stop_loss_pct=self.stop_loss_pct,
                            take_profit_pct=self.take_profit_pct,
                            risk_tier=envelope.tier if envelope else None,
                            source=self.name,
                        )
                    )
                    continue

            # Book flip exits (unchanged)
            buffer_threshold = self.imbalance_buffer
            if current_pos > 0 and imbalance < -buffer_threshold:
                signals.append(
                    StrategySignal(
                        market_id=market_id,
                        side=OrderSide.SELL,
                        confidence=min(1.0, abs(imbalance)),
                        target_notional=self.target_notional,
                        price=float(mid_price),
                        reduce_only=True,
                        metadata={"source_strategies": ["scalping"], "exit_reason": "book_flip"},
                        stop_loss_pct=self.stop_loss_pct,
                        take_profit_pct=self.take_profit_pct,
                        risk_tier=envelope.tier if envelope else None,
                        source=self.name,
                    )
                )
            elif current_pos < 0 and imbalance > buffer_threshold:
                signals.append(
                    StrategySignal(
                        market_id=market_id,
                        side=OrderSide.BUY,
                        confidence=min(1.0, abs(imbalance)),
                        target_notional=self.target_notional,
                        price=float(mid_price),
                        reduce_only=True,
                        metadata={"source_strategies": ["scalping"], "exit_reason": "book_flip"},
                        stop_loss_pct=self.stop_loss_pct,
                        take_profit_pct=self.take_profit_pct,
                        risk_tier=envelope.tier if envelope else None,
                        source=self.name,
                    )
                )

        return signals
