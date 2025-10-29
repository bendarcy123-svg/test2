"""Portfolio rebalance placeholder strategy."""

from __future__ import annotations

from typing import Dict, Iterable, List
from lighterbot.strategies.base import Strategy, StrategySignal


class RebalanceStrategy(Strategy):
    """Keeps exposure near neutral by trimming large tilts."""

    name = "rebalance"

    def __init__(
        self,
        *,
        position_threshold: float = 1.0,
        time_threshold_sec: float = 900.0,
        confidence_floor: float = 0.2,
        cooldown_sec: float = 60.0,
    ) -> None:
        self.position_threshold = max(0.0, position_threshold)
        self.time_threshold_sec = max(0.0, time_threshold_sec)
        self.confidence_floor = max(0.0, min(1.0, confidence_floor))
        self.cooldown_sec = max(0.0, cooldown_sec)
        self._last_action: Dict[str, float] = {}

    async def generate_signals(
        self,
        market_data: Dict[str, Dict[str, List[Dict]]],
        positions: Dict[str, float],
    ) -> Iterable[StrategySignal]:
        # The placeholder strategy does not currently rebalance automatically.
        return []
