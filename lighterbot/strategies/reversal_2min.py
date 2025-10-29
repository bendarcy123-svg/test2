# lighterbot/strategies/reversal_2min.py
from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Iterable, List, Optional

import numpy as np

from lighterbot.exchange import OrderSide
from lighterbot.strategies.base import Strategy, StrategySignal
from lighterbot.strategies.risk_utils import derive_risk_envelope


@dataclass
class _Point:
    t: float
    p: float


class Reversal2MinStrategy(Strategy):
    """
    Very-short-horizon reversal detector (target: profit within ~1–2 minutes).

    Signals when a 2-minute price excursion (z-score) is extreme AND microstructure momentum
    has decelerated/rolled over on 5–10s timescales.

    Key mechanics:
      - Maintain per-market midprice tape (5s granularity derived from each scan tick).
      - Compute micro velocity/acceleration from last N points (least-squares slope).
      - Require exhaustion: abs(z) >= entry_z and sign(acceleration) opposes the move.
      - Emit per-signal hold controls: min_hold_sec, max_hold_sec (RiskManager respects).
      - Set tight TP/SL tuned for 1–2 min: defaults 0.20% / 0.12% (env overridable).
    """

    name = "reversal_2min"

    def __init__(
        self,
        *,
        bar_seconds: int = 120,
        lookback: int = 12,
        entry_z: float = 1.2,
        exit_z: float = 0.2,
        min_hold_seconds: int = 60,
        max_hold_seconds: int = 150,
        tp_pct: Optional[float] = None,
        sl_pct: Optional[float] = None,
        micro_window_secs: int = 60,
        micro_point_spacing_secs: int = 5,
        max_volatility_tier: str = "high",
    ) -> None:
        self.bar_seconds = max(30, int(bar_seconds))
        self.lookback = max(6, int(lookback))
        self.entry_z = float(entry_z)
        self.exit_z = float(exit_z)
        self.min_hold_seconds = max(0, int(min_hold_seconds))
        self.max_hold_seconds = max(self.min_hold_seconds, int(max_hold_seconds))

        # TP/SL env overrides, tuned for 1–2 minute horizon
        env_tp = os.getenv("REVERSAL2_TP_PCT")
        env_sl = os.getenv("REVERSAL2_SL_PCT")
        self.tp_pct = float(env_tp) if (tp_pct is None and env_tp not in (None, "")) else (tp_pct if tp_pct is not None else 0.0020)
        self.sl_pct = float(env_sl) if (sl_pct is None and env_sl not in (None, "")) else (sl_pct if sl_pct is not None else 0.0012)

        # microstructure sampling state
        self._series: Dict[str, Deque[_Point]] = {}
        self._micro_window_secs = max(20, int(micro_window_secs))
        self._micro_spacing = max(2, int(micro_point_spacing_secs))

        tiers = {"low": 0, "medium": 1, "high": 2}
        self._max_vol_tier_value = tiers.get(max_volatility_tier.lower(), tiers["high"])

    # -------------------- helpers --------------------

    def _volatility_allowed(self, tier: Optional[str]) -> bool:
        if not tier:
            return True
        tiers = {"low": 0, "medium": 1, "high": 2}
        return tiers.get(tier.lower(), 2) <= self._max_vol_tier_value

    def _append_point(self, market_id: str, price: float, now: float) -> None:
        dq = self._series.setdefault(market_id, deque())
        if dq and (now - dq[-1].t) < self._micro_spacing - 1e-6:
            return
        dq.append(_Point(now, price))
        # trim to window
        while dq and (now - dq[0].t) > self._micro_window_secs:
            dq.popleft()

    def _slope_accel(self, dq: Deque[_Point]) -> tuple[float, float]:
        """
        Return slope (velocity) and second derivative (acceleration) via
        simple finite differences on equally spaced micro points.
        """
        if len(dq) < 4:
            return 0.0, 0.0
        # equal spacing assumption by construction
        prices = np.array([pt.p for pt in dq], dtype=float)
        # velocity ~ first difference
        v = np.diff(prices)
        # acceleration ~ second difference
        a = np.diff(v)
        # take last values (most recent local behaviour)
        vel = float(v[-1]) if len(v) else 0.0
        acc = float(a[-1]) if len(a) else 0.0
        return vel, acc

    def _zscore(self, seq: List[float]) -> float:
        arr = np.array(seq, dtype=float)
        if arr.size < 3:
            return 0.0
        mu = float(arr.mean())
        sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
        if sd <= 1e-12:
            return 0.0
        return float((arr[-1] - mu) / sd)

    # -------------------- strategy --------------------

    async def generate_signals(
        self,
        market_data: Dict[str, Dict[str, Dict]],
        positions: Dict[str, float],
    ) -> Iterable[StrategySignal]:
        out: List[StrategySignal] = []
        now = time.time()

        for market_id, payload in market_data.items():
            mid = payload.get("mid_price")
            candles = payload.get("candles") or []
            if not mid or mid <= 0:
                # fallback to last candle close if missing mid
                if candles:
                    try:
                        mid = float(candles[-1]["close"])
                    except Exception:
                        mid = None
            if not mid or mid <= 0:
                continue

            # microstructure tape
            self._append_point(market_id, float(mid), now)
            dq = self._series.get(market_id)
            if not dq or len(dq) < 6:
                continue
            vel, acc = self._slope_accel(dq)

            # 2-min bar context (z-score of closes over lookback)
            if len(candles) < self.lookback:
                continue
            closes = [float(row.get("close", 0.0)) for row in candles[-self.lookback :]]
            if any(c <= 0 for c in closes):
                continue
            z = self._zscore(closes)

            # risk envelope (ATR tiering)
            envelope = derive_risk_envelope(candles, float(mid))
            if envelope and not self._volatility_allowed(envelope.tier):
                continue

            # entry conditions:
            #   long: deep negative z AND acceleration turns up
            #   short: high positive z AND acceleration turns down
            long_ok = (z <= -self.entry_z) and (acc > 0.0)
            short_ok = (z >= self.entry_z) and (acc < 0.0)

            if not (long_ok or short_ok):
                continue

            # confidence: combine |z| and micro decel magnitude
            z_mag = abs(z)
            micro_mag = min(1.0, float(abs(acc)) / (abs(vel) + 1e-9))
            confidence = max(0.15, min(1.0, 0.5 * (z_mag / (self.entry_z + 1e-9)) + 0.5 * micro_mag))

            side = OrderSide.BUY if long_ok else OrderSide.SELL
            meta = {
                "source_strategies": ["reversal_2min"],
                "zscore": float(z),
                "micro_velocity": float(vel),
                "micro_acceleration": float(acc),
                "min_hold_sec": int(self.min_hold_seconds),
                "max_hold_sec": int(self.max_hold_seconds),
            }
            if envelope:
                meta.update(
                    {
                        "risk_tier": envelope.tier,
                        "atr": envelope.atr,
                        "atr_ratio": envelope.atr_ratio,
                    }
                )

            # notional is sized in RiskManager; provide a nominal anchor (mid) for aggregator
            out.append(
                StrategySignal(
                    market_id=market_id,
                    side=side,
                    confidence=confidence,
                    target_notional=float(mid),  # placeholder; true sizing in RiskManager
                    price=float(mid),
                    metadata=meta,
                    stop_loss_pct=self.sl_pct,
                    take_profit_pct=self.tp_pct,
                    risk_tier=envelope.tier if envelope else None,
                    source=self.name,
                )
            )

        return out
