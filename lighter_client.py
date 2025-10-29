# lighter_client.py
# Async client for Lighter / zkLighter REST API.
# Adjust base_url and authentication headers if your environment differs.

from __future__ import annotations
import os
import math
import asyncio
import logging
from typing import Any, Dict, Optional, List
import httpx

log = logging.getLogger("lighter_client")
log.setLevel(logging.INFO)


class LighterClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        account_index: int = 0,
        api_key_index: int = 0,
        timeout: float = 10.0,
    ) -> None:
        self.base_url = base_url or os.getenv("LIGHTER_BASE_URL", "https://mainnet.zklighter.elliot.ai")
        self.api_key = api_key or os.getenv("LIGHTER_API_KEY", "")
        self.account_index = int(os.getenv("ACCOUNT_INDEX", account_index))
        self.api_key_index = int(os.getenv("API_KEY_INDEX", api_key_index))

        headers = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        self._http = httpx.AsyncClient(base_url=self.base_url, headers=headers, timeout=timeout)

    async def aclose(self) -> None:
        await self._http.aclose()

    # --- Core helpers -------------------------------------------------------

    async def next_nonce(self) -> Dict[str, Any]:
        r = await self._http.get(f"/api/v1/nextNonce", params={
            "account_index": self.account_index,
            "api_key_index": self.api_key_index,
        })
        r.raise_for_status()
        return r.json()

    async def update_leverage(
        self,
        market_index: int,
        initial_margin_fraction_bps: int,
        margin_mode: int = 0,
    ) -> Dict[str, Any]:
        """
        Set per-market leverage via IMF (basis points).
        leverage = 10000 / IMF_bps.
        Example: IMF=100 -> 100x; IMF=200 -> 50x; IMF=400 -> 25x; IMF=10000 -> 1x.
        """
        payload = {
            "account_index": self.account_index,
            "market_index": market_index,
            "InitialMarginFraction": int(initial_margin_fraction_bps),
            "MarginMode": int(margin_mode),
            "api_key_index": self.api_key_index,
        }
        r = await self._http.post("/api/v1/updateLeverage", json=payload)
        # Some stacks return 200 with body describing clamps; others 4xx.
        # Raise for easy surfacing; callers can handle.
        r.raise_for_status()
        return r.json()

    async def get_positions_raw(self) -> List[Dict[str, Any]]:
        """
        Returns a list of open positions including 'market_index' and 'initial_margin_fraction' (as "100.00" etc)
        If no open position exists for a market, leverage may still be set per-market by the venue;
        in that case, use get_leverage_settings() fallback.
        """
        r = await self._http.get("/api/v1/positions", params={
            "account_index": self.account_index,
        })
        r.raise_for_status()
        js = r.json()
        # Normalize: expect either {"positions":[...]} or list
        if isinstance(js, dict) and "positions" in js:
            return js["positions"]
        if isinstance(js, list):
            return js
        return []

    async def get_leverage_settings(self) -> List[Dict[str, Any]]:
        """
        Optional endpoint. If your venue exposes per-market leverage settings when no open position exists,
        this returns entries containing market_index + initial_margin_fraction (bps or percent).
        If not available on your deployment, this will 404 and we return [].
        """
        try:
            r = await self._http.get("/api/v1/leverageSettings", params={
                "account_index": self.account_index,
            })
            r.raise_for_status()
            js = r.json()
            if isinstance(js, dict) and "settings" in js:
                return js["settings"]
            if isinstance(js, list):
                return js
            return []
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return []
            raise

    async def get_market_meta(self, market_index: int) -> Dict[str, Any]:
        """
        Optional endpoint for market limits. If unavailable, returns {}.
        Useful keys when present: 'max_leverage', 'min_imf_bps'
        """
        try:
            r = await self._http.get(f"/api/v1/markets/{market_index}")
            r.raise_for_status()
            return r.json()
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return {}
            raise

    # --- Convenience: read current IMF for a market -------------------------

    @staticmethod
    def _parse_imf_to_bps(value: Any) -> Optional[int]:
        """
        Accepts either:
          - "100.00" (percent string) => 10000 bps
          - 10000 (bps int)           => 10000 bps
          - 100 (percent numeric)     => 10000 bps
        Returns int bps or None.
        """
        if value is None:
            return None
        # String like "100.00"
        if isinstance(value, str):
            s = value.strip()
            try:
                pct = float(s)
                return int(round(pct * 100))
            except ValueError:
                return None
        # Numeric
        if isinstance(value, (int, float)):
            # Heuristic: if <= 1000, assume percent; if > 1000, assume bps
            if value <= 1000:
                return int(round(float(value) * 100))
            return int(round(value))
        return None

    async def get_current_imf_bps(self, market_index: int) -> Optional[int]:
        """
        Attempts to read the per-market Initial Margin Fraction in basis points.
        Prefers explicit leverage settings; falls back to open positions.
        Returns None if not discoverable.
        """
        # Prefer a settings endpoint when available
        settings = await self.get_leverage_settings()
        for s in settings:
            mi = s.get("market_index")
            if mi == market_index:
                imf = self._parse_imf_to_bps(s.get("initial_margin_fraction"))
                if imf is not None:
                    return imf

        # Fallback: scan open positions
        positions = await self.get_positions_raw()
        for p in positions:
            mi = p.get("market_index")
            if mi == market_index or str(mi) == str(market_index):
                imf = self._parse_imf_to_bps(p.get("initial_margin_fraction"))
                if imf is not None:
                    return imf

        return None
