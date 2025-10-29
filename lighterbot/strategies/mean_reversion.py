"""Simple mean reversion strategy placeholder."""

from __future__ import annotations

from typing import Dict, Iterable, List

from lighterbot.strategies.base import Strategy, StrategySignal


class MeanReversionStrategy(Strategy):
    """Maintains API compatibility; implementation can be filled in later."""

    name = "mean_reversion"

    def __init__(
        self,
        *,
        window: int = 48,
        entry_z: float = 2.0,
        min_confidence: float = 0.2,
        max_long_inventory: float | None = None,
        max_short_inventory: float | None = None,
        inventory_guard_ratio: float = 0.9,
    ) -> None:
        self.window = max(5, int(window))
        self.entry_z = float(entry_z)
        self.min_confidence = max(0.0, min(1.0, min_confidence))
        self.max_long_inventory = abs(max_long_inventory) if max_long_inventory is not None else None
        self.max_short_inventory = abs(max_short_inventory) if max_short_inventory is not None else None
        self.inventory_guard_ratio = max(0.0, min(1.0, inventory_guard_ratio))

    async def generate_signals(
        self,
        market_data: Dict[str, Dict[str, List[Dict]]],
        positions: Dict[str, float],
    ) -> Iterable[StrategySignal]:
        # This simplified placeholder does not currently emit signals.
        return []
