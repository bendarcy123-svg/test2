"""Lightweight backtesting harness for strategy experimentation."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence

import pandas as pd

from lighterbot.strategies.base import Strategy, StrategySignal


LOG = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    total_return: float
    trades: int
    equity_curve: pd.Series


class Backtester:
    """
    Simplified backtester that replays historical candles to evaluate strategies.
    """

    def __init__(self, strategy: Strategy, initial_balance: float = 1000.0) -> None:
        self.strategy = strategy
        self.initial_balance = initial_balance

    async def run(self, candles: Sequence[Dict[str, float]]) -> BacktestResult:
        if len(candles) < 10:
            raise ValueError("Need at least 10 candles for backtesting.")
        balance = self.initial_balance
        equity = []
        positions: Dict[str, float] = {}
        market_data = {"backtest": {"candles": []}}

        for idx, row in enumerate(candles):
            market_data["backtest"]["candles"].append(row)
            try:
                signals = await self.strategy.generate_signals(market_data, positions)  # type: ignore[arg-type]
                if isinstance(signals, Iterable):
                    for signal in signals:
                        balance += signal.target_notional_with_confidence() * (
                            1 if signal.side.value == "BUY" else -1
                        )
            except Exception as exc:  # noqa: BLE001
                LOG.exception("backtest step failed at idx=%s: %s", idx, exc)
            equity.append(balance)

        series = pd.Series(equity)
        total_return = (series.iloc[-1] / self.initial_balance) - 1
        return BacktestResult(
            total_return=total_return,
            trades=len(equity),
            equity_curve=series,
        )
