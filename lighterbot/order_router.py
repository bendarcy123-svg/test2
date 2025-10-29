# -*- coding: utf-8 -*-
"""
Order routing with pre-order leverage enforcement.
Wire this in so every order sets IMF first.
"""

from __future__ import annotations
import logging
from typing import Optional

from .leverage import leverage_manager
from .config import BotConfig

log = logging.getLogger(__name__)

class OrderRouter:
    def __init__(self, api, cfg: BotConfig):
        self.api = api
        self.cfg = cfg

    async def submit_order(
        self,
        *,
        market_index: int,
        symbol: str,
        base_amount: int,
        price: int,
        is_ask: bool,
        order_type: int = 1,
        time_in_force: int = 0,
        reduce_only: int = 0,
        trigger_price: int = 0,
        order_expiry: int = 0,
        client_order_index: Optional[int] = None,
        margin_mode: int = 0,
    ):
        # 1) Ensure leverage
        imf_bps = await leverage_manager.ensure(
            api=self.api,
            account_index=self.cfg.account_index,
            api_key_index=self.cfg.api_key_index,
            market_index=market_index,
            symbol=symbol,
            caps_map=self.cfg.max_leverage_overrides,
            target_leverage=int(self.cfg.target_leverage),
            margin_mode=margin_mode,
        )
        log.debug("order_router: imf_bps=%d for %s (market=%d)", imf_bps, symbol, market_index)

        # 2) Submit order
        payload = dict(
            AccountIndex=self.cfg.account_index,
            ApiKeyIndex=self.cfg.api_key_index,
            MarketIndex=market_index,
            BaseAmount=base_amount,
            Price=price,
            IsAsk=1 if is_ask else 0,
            Type=order_type,
            TimeInForce=time_in_force,
            ReduceOnly=reduce_only,
            TriggerPrice=trigger_price,
            OrderExpiry=order_expiry,
        )
        if client_order_index is not None:
            payload["ClientOrderIndex"] = int(client_order_index)

        log.debug("Create Order Tx Info: %s", payload)
        resp = await self.api.create_order(**payload)
        log.debug("Create Order Send Tx Response: %s", getattr(resp, "message", resp))
        return resp
