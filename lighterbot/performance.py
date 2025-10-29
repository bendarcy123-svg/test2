# lighterbot/performance.py
from __future__ import annotations

import logging
import time
from collections import defaultdict
from typing import Any, Dict, Optional

# Types are only for hints; keep imports local in methods to avoid circulars.


class TradePerformanceLogger:
    """
    Lightweight rolling performance logger.
    Aggregates order submissions over a window and emits a concise summary.
    """

    def __init__(self, log_interval_sec: float = 300.0) -> None:
        self.log_interval_sec = float(max(1.0, log_interval_sec))
        self._last_emit_ts: float = 0.0
        self._reset()

    def _reset(self) -> None:
        self.total: int = 0
        self.success: int = 0
        self.fail: int = 0
        self.reduce_only: int = 0
        self.opening: int = 0
        self.by_side: Dict[str, int] = defaultdict(int)
        self.by_market: Dict[str, int] = defaultdict(int)
        self.notional_sum_usd: float = 0.0

    def record(self, order: Any, success: bool, timestamp: Optional[float] = None) -> None:
        """
        order: PlannedOrder (expected fields used below)
        success: bool
        timestamp: epoch seconds for ordering; if None, uses time.time()
        """
        ts = float(timestamp or time.time())
        self.total += 1
        if success:
            self.success += 1
        else:
            self.fail += 1

        try:
            # side: OrderSide enum; .value or name; fallback to str
            side_val = getattr(order.side, "value", None) or getattr(order.side, "name", None) or str(order.side)
            self.by_side[str(side_val).upper()] += 1
        except Exception:
            self.by_side["UNKNOWN"] += 1

        try:
            m = getattr(order.market, "market_id", None) or getattr(order.market, "index", None) or "?"
            self.by_market[str(m)] += 1
        except Exception:
            self.by_market["?"] += 1

        try:
            if bool(getattr(order, "reduce_only", False)):
                self.reduce_only += 1
            else:
                self.opening += 1
        except Exception:
            pass

        # Approximate notional = price * base_qty (both de-scaled)
        try:
            spec = getattr(order, "spec", None)
            price_scale = float(getattr(spec, "price_scale", 1.0) or 1.0)
            base_scale = float(getattr(spec, "base_scale", 1.0) or 1.0)
            price_int = float(getattr(order, "price_int", 0) or 0.0)
            qty_int = float(getattr(order, "base_amount_int", 0) or 0.0)
            price = price_int / price_scale
            qty = qty_int / base_scale
            notional = max(0.0, price * qty)
            # If leverage present, notional refers to position value; keep raw notional.
            self.notional_sum_usd += float(notional)
        except Exception:
            # ignore notional calc errors
            pass

    def maybe_emit(self, logger: logging.Logger, timestamp: Optional[float] = None) -> None:
        ts = float(timestamp or time.time())
        if self.total == 0:
            # nothing to report
            return
        if self._last_emit_ts == 0.0 or (ts - self._last_emit_ts) >= self.log_interval_sec:
            fill_rate = (self.success / self.total) * 100.0 if self.total else 0.0
            # Build compact side summary
            side_bits = ", ".join(f"{k}:{v}" for k, v in sorted(self.by_side.items()))
            # Limit markets listed to avoid huge logs
            top_markets = sorted(self.by_market.items(), key=lambda kv: kv[1], reverse=True)[:8]
            mk_bits = ", ".join(f"{k}:{v}" for k, v in top_markets)
            logger.info(
                "perf window: orders=%d ok=%d fail=%d fill_rate=%.1f%% open=%d reduce=%d notional≈%.4f  by_side=[%s]  top_markets=[%s]",
                self.total,
                self.success,
                self.fail,
                fill_rate,
                self.opening,
                self.reduce_only,
                self.notional_sum_usd,
                side_bits,
                mk_bits,
            )
            self._last_emit_ts = ts
            self._reset()
