# -*- coding: utf-8 -*-
"""
Leverage management.
Converts desired leverage (x) into InitialMarginFraction (IMF, basis points) and
ensures the venue setting is applied before order placement.
"""

from __future__ import annotations
import math
import logging
from dataclasses import dataclass, field
from typing import Dict, Tuple

log = logging.getLogger(__name__)

def _symbol_cap(symbol: str, caps: Dict[str, float], default_cap: int = 5) -> int:
    return int(float(caps.get(symbol.upper(), default_cap)))

def _leverage_to_imf_bps(leverage: float) -> int:
    """
    IMF_bps = ceil(10000 / L). Bounds: [100, 10000] → [1% (100x), 100% (1x)].
    Examples: L=100 → 100; L=50 → 200; L=10 → 1000; L=1 → 10000.
    """
    if leverage <= 1:
        return 10000
    imf = int(math.ceil(10000.0 / float(leverage)))
    if imf < 100:
        imf = 100
    if imf > 10000:
        imf = 10000
    return imf

@dataclass
class LeverageManager:
    last_imf_bps: Dict[Tuple[int, int], int] = field(default_factory=dict)

    async def ensure(
        self,
        *,
        api,
        account_index: int,
        api_key_index: int,
        market_index: int,
        symbol: str,
        caps_map: Dict[str, float],
        target_leverage: int,
        margin_mode: int = 0,
    ) -> int:
        """
        Ensure the correct IMF is set for (account, market) based on symbol caps and target.
        Returns IMF (bps) used.
        """
        Lcap = _symbol_cap(symbol, caps_map)
        L = max(1, min(int(target_leverage), Lcap))
        imf_bps = _leverage_to_imf_bps(L)
        key = (account_index, market_index)

        prev = self.last_imf_bps.get(key)
        if prev == imf_bps:
            return imf_bps

        log.debug(
            "ensure_leverage: symbol=%s cap=%dx target=%dx -> imf_bps=%d",
            symbol, Lcap, int(target_leverage), imf_bps
        )

        resp = await api.update_leverage(
            AccountIndex=account_index,
            ApiKeyIndex=api_key_index,
            MarketIndex=market_index,
            InitialMarginFraction=imf_bps,  # venue expects basis points
            MarginMode=margin_mode,
        )
        log.debug("ensure_leverage response: %s", getattr(resp, "message", resp))
        self.last_imf_bps[key] = imf_bps
        return imf_bps

leverage_manager = LeverageManager()
