"""Common strategy interfaces and signal containers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, Optional

from lighterbot.exchange import OrderSide


@dataclass(frozen=True)
class StrategySignal:
    """Standard signal payload returned by strategies."""

    market_id: str
    side: OrderSide
    confidence: float
    target_notional: float
    price: Optional[float] = None
    leverage: Optional[float] = None
    reduce_only: bool = False
    metadata: Optional[Dict[str, Any]] = None
    stop_loss_pct: Optional[float] = None
    take_profit_pct: Optional[float] = None
    risk_tier: Optional[str] = None
    source: Optional[str] = None

    def clipped_confidence(self) -> float:
        """Confidence bounded to the inclusive [0, 1] interval."""
        return max(0.0, min(1.0, float(self.confidence)))

    def target_notional_with_confidence(self) -> float:
        """Scale nominal target notional by the clipped confidence."""
        return self.target_notional * self.clipped_confidence()


class Strategy:
    """Base class for concrete strategy implementations."""

    name: str = "abstract"

    async def generate_signals(
        self,
        market_data: Dict[str, Dict[str, Any]],
        positions: Dict[str, float],
    ) -> Iterable[StrategySignal]:
        raise NotImplementedError("Strategies must implement generate_signals")

    def _position_inventory_limit(
        self,
        *,
        current_inventory: float,
        max_inventory: Optional[float],
        guard_ratio: float,
        direction: OrderSide,
    ) -> bool:
        """Helper used by some strategies to police inventory imbalances."""
        if max_inventory is None:
            return False
        cap = max(0.0, float(max_inventory))
        guard = max(0.0, min(float(guard_ratio), 1.0))
        threshold = cap if guard <= 0 else cap * guard
        if direction == OrderSide.BUY:
            return current_inventory >= threshold
        return current_inventory <= -threshold

    @property
    def source_name(self) -> str:
        """Identifier used when attributing signals to a strategy."""
        return getattr(self, "name", "strategy")
