# lighterbot/execution.py
# Submission with hardened logging (no giant integer string conversions).

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Optional, Any

LOG = logging.getLogger(__name__)


def _digits(n: int) -> int:
    try:
        if not isinstance(n, int):
            return 0
        if n == 0:
            return 1
        return int(n.bit_length() * 0.30103) + 1
    except Exception:
        return 0


def _short(v: Any, *, max_len: int = 48) -> str:
    try:
        s = str(v)
    except Exception:
        return "<unprintable>"
    if len(s) <= max_len:
        return s
    return s[:max_len] + "...(trunc)"


@dataclass
class _OrderParams:
    market_index: int
    side: Any
    base_amount_int: int
    price_int: int
    leverage: float
    order_type: Any
    tif: Any
    reduce_only: bool
    trigger_price: Optional[int]


class ExecutionManager:
    def __init__(self, exchange, *, max_concurrency: int = 8) -> None:
        self.exchange = exchange
        self._sem = asyncio.Semaphore(max(1, int(max_concurrency)))

    async def submit(
        self,
        *,
        market_index: int,
        side: Any,
        base_amount_int: int,
        price_int: int,
        leverage: float,
        order_type: Any,
        tif: Any,
        reduce_only: bool,
        trigger_price: Optional[int],
    ) -> bool:
        p = _OrderParams(
            market_index=market_index,
            side=side,
            base_amount_int=base_amount_int,
            price_int=price_int,
            leverage=leverage,
            order_type=order_type,
            tif=tif,
            reduce_only=reduce_only,
            trigger_price=trigger_price,
        )
        async with self._sem:
            try:
                await self.exchange.submit_order(
                    market_index=p.market_index,
                    side=p.side,
                    base_amount_int=p.base_amount_int,
                    price_int=p.price_int,
                    leverage=p.leverage,
                    order_type=p.order_type,
                    tif=p.tif,
                    reduce_only=p.reduce_only,
                    trigger_price=p.trigger_price,
                )
                return True
            except RuntimeError as exc:
                msg = str(exc)
                if "invalid nonce" in msg or "Failed to update leverage" in msg:
                    # retry with 1× leverage (skip leverage update path in exchange)
                    try:
                        LOG.warning(
                            "max leverage rejected for mk=%s; retry leverage=1.0; err=%s",
                            p.market_index,
                            _short(msg),
                        )
                        await self.exchange.submit_order(
                            market_index=p.market_index,
                            side=p.side,
                            base_amount_int=p.base_amount_int,
                            price_int=p.price_int,
                            leverage=1.0,
                            order_type=p.order_type,
                            tif=p.tif,
                            reduce_only=p.reduce_only,
                            trigger_price=p.trigger_price,
                        )
                        return True
                    except Exception as exc2:  # noqa: BLE001
                        LOG.warning(
                            "order retry (1x) failed mk=%s side=%s base_int_digits=%s price_int_digits=%s err=%s",
                            p.market_index,
                            getattr(p.side, "name", p.side),
                            _digits(p.base_amount_int),
                            _digits(p.price_int),
                            _short(exc2),
                        )
                        return False
                LOG.warning(
                    "order failed mk=%s side=%s base_int_digits=%s price_int_digits=%s err=%s",
                    p.market_index,
                    getattr(p.side, "name", p.side),
                    _digits(p.base_amount_int),
                    _digits(p.price_int),
                    _short(exc),
                )
                return False
            except Exception as exc:  # noqa: BLE001
                LOG.warning(
                    "order failed mk=%s side=%s base_int_digits=%s price_int_digits=%s err=%s",
                    p.market_index,
                    getattr(p.side, "name", p.side),
                    _digits(p.base_amount_int),
                    _digits(p.price_int),
                    _short(exc),
                )
                return False
