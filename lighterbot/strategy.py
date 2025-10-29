"""Strategy primitives and factory.

Provides:
- StrategySignal: unified signal container
- StrategyWrapper: holds a strategy instance plus weight
- build_strategy(cfg): factory that returns a StrategyWrapper based on config

Notes:
- Signals use OrderSide from lighterbot.exchange.api
- Strategies are asyncio-friendly; generate_signals is async
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import math

# Import the side enum used across the engine/risk/execution stack
from lighterbot.exchange.api import OrderSide


# -----------------------------
# Signal container
# -----------------------------

@dataclass
class StrategySignal:
    market_id: str
    side: OrderSide
    confidence: float = 1.0  # 0..1
    target_notional: float = 0.0  # absolute USD (or quote) notional intended at confidence=1
    price: Optional[float] = None  # optional reference/limit price
    leverage: Optional[float] = None
    reduce_only: bool = False
    metadata: Optional[Dict[str, Any]] = None
    stop_loss_pct: Optional[float] = None   # 0.02 => 2% SL
    take_profit_pct: Optional[float] = None # 0.02 => 2% TP
    risk_tier: Optional[str] = None         # {"low","medium","high"}
    source: Optional[str] = None            # e.g. "momentum", "scalping"

    # Engine expects these helpers
    def clipped_confidence(self) -> float:
        try:
            c = float(self.confidence)
        except Exception:
            return 0.0
        if c < 0:
            return 0.0
        if c > 1:
            return 1.0
        return c

    def target_notional_with_confidence(self) -> float:
        try:
            n = float(self.target_notional)
        except Exception:
            n = 0.0
        n = max(0.0, n)
        return n * self.clipped_confidence()


# -----------------------------
# Base strategy + wrappers
# -----------------------------

class BaseStrategy:
    """Abstract async strategy."""

    def __init__(self, name: str = "strategy", **kwargs: Any) -> None:
        self.name = name
        self.params = dict(kwargs)

    async def generate_signals(
        self,
        market_data_by_alias: Dict[str, Dict[str, Any]],
        positions_by_key: Dict[str, float],
    ) -> List[StrategySignal]:
        """Override in subclasses. Return a list of StrategySignal."""
        return []


@dataclass
class StrategyWrapper:
    strategy: BaseStrategy
    weight: float = 1.0


# -----------------------------
# Concrete strategies (lightweight)
# -----------------------------

class MomentumCrossStrategy(BaseStrategy):
    """
    Simple momentum via moving-average cross on closes.

    Inputs per market alias:
      market_data_by_alias[alias] -> {"candles": [{"close": x, ...}, ...], "orderbook": {...}, "mid_price": float|None}

    Params:
      short_window (int) default 9
      long_window  (int) default 21
      min_confidence (float 0..1) default 0.15
      notional (float) default 50.0
    """

    def __init__(
        self,
        name: str = "momentum",
        short_window: int = 9,
        long_window: int = 21,
        min_confidence: float = 0.15,
        notional: float = 50.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, short_window=short_window, long_window=long_window,
                         min_confidence=min_confidence, notional=notional, **kwargs)
        self.short_window = max(1, int(short_window))
        self.long_window = max(self.short_window + 1, int(long_window))
        self.min_confidence = max(0.0, min(1.0, float(min_confidence)))
        self.notional = max(0.0, float(notional))

    @staticmethod
    def _sma(values: List[float], window: int) -> Optional[float]:
        if window <= 0 or len(values) < window:
            return None
        return sum(values[-window:]) / float(window)

    async def generate_signals(
        self,
        market_data_by_alias: Dict[str, Dict[str, Any]],
        positions_by_key: Dict[str, float],
    ) -> List[StrategySignal]:
        out: List[StrategySignal] = []

        # Deduplicate aliases that refer to the same payload object (by id)
        seen_payload_ids: set = set()
        for alias, payload in market_data_by_alias.items():
            if not isinstance(payload, dict):
                continue
            pid = id(payload)
            if pid in seen_payload_ids:
                continue
            seen_payload_ids.add(pid)

            candles = payload.get("candles") or []
            closes: List[float] = []
            for row in candles:
                try:
                    c = float(row.get("close"))
                    if c > 0:
                        closes.append(c)
                except Exception:
                    continue

            if len(closes) < self.long_window:
                continue

            sma_s = self._sma(closes, self.short_window)
            sma_l = self._sma(closes, self.long_window)
            last = closes[-1] if closes else None
            if sma_s is None or sma_l is None or last is None:
                continue

            # Position heuristic: try to infer if we are already long/short by alias key presence
            pos_size = 0.0
            # positions_by_key may have multiple keys referring to same market; take any non-zero
            for k, v in positions_by_key.items():
                if isinstance(k, str) and k and (k == alias or k.split()[0] == alias or k.upper() == alias.upper()):
                    if abs(v) > abs(pos_size):
                        pos_size = v

            # Signal logic
            diff = sma_s - sma_l
            # Normalize by long SMA to derive a crude momentum score
            base = abs(sma_l) if abs(sma_l) > 1e-12 else 1.0
            momentum = diff / base

            # Confidence is a squashed version of |momentum|
            conf = max(self.min_confidence, min(1.0, 2.0 * abs(momentum)))  # quick squash 0..1

            # If price above both MAs and short crosses up -> BUY; inverse -> SELL.
            side: Optional[OrderSide] = None
            if last > sma_s > sma_l and momentum > 0:
                side = OrderSide.BUY
            elif last < sma_s < sma_l and momentum < 0:
                side = OrderSide.SELL
            else:
                # Mild regime: require stronger separation to avoid chop
                if momentum > 0.01 and last > sma_l * 1.002:
                    side = OrderSide.BUY
                elif momentum < -0.01 and last < sma_l * 0.998:
                    side = OrderSide.SELL

            if side is None:
                continue

            # If we already have a position in the same direction, skip new entry
            if (side == OrderSide.BUY and pos_size > 0) or (side == OrderSide.SELL and pos_size < 0):
                continue

            out.append(
                StrategySignal(
                    market_id=alias,
                    side=side,
                    confidence=conf,
                    target_notional=self.notional,
                    price=None,              # engine/risk will resolve last/mark price
                    leverage=None,
                    reduce_only=False,
                    metadata={"model": "momentum_cross"},
                    stop_loss_pct=None,
                    take_profit_pct=None,
                    risk_tier="medium",
                    source="momentum",
                )
            )

        return out


class RSIReversionStrategy(BaseStrategy):
    """
    Lightweight RSI mean-reversion. Generates contrarian signals at extreme RSI.

    Params:
      period (int) default 14
      overbought (float) default 70
      oversold   (float) default 30
      notional (float) default 50
      min_confidence (float) default 0.2
    """

    def __init__(
        self,
        name: str = "rsi_reversion",
        period: int = 14,
        overbought: float = 70.0,
        oversold: float = 30.0,
        notional: float = 50.0,
        min_confidence: float = 0.2,
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, period=period, overbought=overbought, oversold=oversold,
                         notional=notional, min_confidence=min_confidence, **kwargs)
        self.period = max(2, int(period))
        self.overbought = float(overbought)
        self.oversold = float(oversold)
        self.notional = max(0.0, float(notional))
        self.min_confidence = max(0.0, min(1.0, float(min_confidence)))

    @staticmethod
    def _rsi(closes: List[float], period: int) -> Optional[float]:
        if len(closes) < period + 1:
            return None
        gains = 0.0
        losses = 0.0
        for i in range(-period, 0):
            delta = closes[i] - closes[i - 1]
            if delta >= 0:
                gains += delta
            else:
                losses -= delta
        if gains == 0 and losses == 0:
            return 50.0
        if losses == 0:
            return 100.0
        rs = gains / losses
        return 100.0 * (rs / (1.0 + rs))

    async def generate_signals(
        self,
        market_data_by_alias: Dict[str, Dict[str, Any]],
        positions_by_key: Dict[str, float],
    ) -> List[StrategySignal]:
        out: List[StrategySignal] = []
        seen_payload_ids: set = set()
        for alias, payload in market_data_by_alias.items():
            if not isinstance(payload, dict):
                continue
            pid = id(payload)
            if pid in seen_payload_ids:
                continue
            seen_payload_ids.add(pid)

            candles = payload.get("candles") or []
            closes: List[float] = []
            for row in candles:
                try:
                    c = float(row.get("close"))
                    if c > 0:
                        closes.append(c)
                except Exception:
                    continue
            if len(closes) < self.period + 1:
                continue

            rsi = self._rsi(closes, self.period)
            if rsi is None:
                continue

            side: Optional[OrderSide] = None
            conf = self.min_confidence
            if rsi >= self.overbought:
                side = OrderSide.SELL
                conf = max(conf, min(1.0, (rsi - self.overbought) / 30.0))
            elif rsi <= self.oversold:
                side = OrderSide.BUY
                conf = max(conf, min(1.0, (self.oversold - rsi) / 30.0))
            else:
                continue

            out.append(
                StrategySignal(
                    market_id=alias,
                    side=side,
                    confidence=conf,
                    target_notional=self.notional,
                    price=None,
                    leverage=None,
                    reduce_only=False,
                    metadata={"model": "rsi_reversion", "rsi": rsi},
                    stop_loss_pct=None,
                    take_profit_pct=None,
                    risk_tier="low",
                    source="mean_reversion",
                )
            )

        return out


class ScalpingPulseStrategy(BaseStrategy):
    """
    Minimal 'scalping' tagger to enable bracket logic upstream.
    Emits small-size, quick-turnover entries when spreads are tight and there is a small directional tick.

    Params:
      notional (float) default 20
      spread_max_bps (float) default 10 (0.10%)
    """

    def __init__(
        self,
        name: str = "scalping",
        notional: float = 20.0,
        spread_max_bps: float = 10.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(name=name, notional=notional, spread_max_bps=spread_max_bps, **kwargs)
        self.notional = max(0.0, float(notional))
        self.spread_max = abs(float(spread_max_bps)) / 10000.0

    async def generate_signals(
        self,
        market_data_by_alias: Dict[str, Dict[str, Any]],
        positions_by_key: Dict[str, float],
    ) -> List[StrategySignal]:
        out: List[StrategySignal] = []
        seen_payload_ids: set = set()
        for alias, payload in market_data_by_alias.items():
            if not isinstance(payload, dict):
                continue
            pid = id(payload)
            if pid in seen_payload_ids:
                continue
            seen_payload_ids.add(pid)

            orderbook = payload.get("orderbook") or {}
            bids = orderbook.get("bids") or []
            asks = orderbook.get("asks") or []
            if not bids or not asks:
                continue

            try:
                bid = float(bids[0][0])
                ask = float(asks[0][0])
            except Exception:
                continue
            if bid <= 0 or ask <= 0 or ask <= bid:
                continue

            spread = (ask - bid) / ((ask + bid) / 2.0)
            if spread > self.spread_max:
                continue

            # Tiny directional hint: use last two closes if available
            closes: List[float] = []
            for row in (payload.get("candles") or [])[-3:]:
                try:
                    c = float(row.get("close"))
                    if c > 0:
                        closes.append(c)
                except Exception:
                    continue
            side: Optional[OrderSide] = None
            if len(closes) >= 2:
                if closes[-1] > closes[-2]:
                    side = OrderSide.BUY
                elif closes[-1] < closes[-2]:
                    side = OrderSide.SELL

            if side is None:
                continue

            out.append(
                StrategySignal(
                    market_id=alias,
                    side=side,
                    confidence=0.5,
                    target_notional=self.notional,
                    price=None,
                    leverage=None,
                    reduce_only=False,
                    metadata={"model": "scalping_pulse"},
                    stop_loss_pct=None,
                    take_profit_pct=None,
                    risk_tier="high",
                    source="scalping",
                )
            )

        return out


# -----------------------------
# Factory
# -----------------------------

def build_strategy(cfg: Any) -> StrategyWrapper:
    """
    Accepts either a dict-like or object with attributes:
      - type/name
      - weight (float)
      - other params forwarded to constructor
    """
    # Extract mapping-like view
    if hasattr(cfg, "__dict__") and not isinstance(cfg, dict):
        data = {k: getattr(cfg, k) for k in dir(cfg) if not k.startswith("_")}
    elif isinstance(cfg, dict):
        data = dict(cfg)
    else:
        data = {}

    stype = (
        str(data.get("type") or data.get("name") or "momentum").strip().lower()
    )
    weight = data.get("weight", 1.0)
    try:
        weight = float(weight)
    except Exception:
        weight = 1.0
    weight = max(0.0, weight)

    # Remove meta keys
    params = {k: v for k, v in data.items() if k not in {"type", "name", "weight"}}

    if stype in {"momentum", "ma", "cross", "sma"}:
        strat = MomentumCrossStrategy(name="momentum", **params)
    elif stype in {"rsi", "mean_reversion", "reversion"}:
        strat = RSIReversionStrategy(name="rsi_reversion", **params)
    elif stype in {"scalp", "scalping"}:
        strat = ScalpingPulseStrategy(name="scalping", **params)
    else:
        # Fallback: momentum with provided params
        strat = MomentumCrossStrategy(name=stype or "momentum", **params)

    return StrategyWrapper(strategy=strat, weight=weight)


__all__ = [
    "StrategySignal",
    "StrategyWrapper",
    "BaseStrategy",
    "MomentumCrossStrategy",
    "RSIReversionStrategy",
    "ScalpingPulseStrategy",
    "build_strategy",
]
