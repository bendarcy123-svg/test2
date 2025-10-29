# lighterbot/exchange/__init__.py
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

LOG = logging.getLogger(__name__)


class OrderSide(Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(Enum):
    LIMIT = "LIMIT"
    MARKET = "MARKET"
    STOP = "STOP"


class TimeInForce(Enum):
    GTC = "GTC"
    IOC = "IOC"
    FOK = "FOK"


@dataclass(frozen=True)
class MarketMeta:
    index: int
    market_id: str
    leverage_supported: bool = True


@dataclass(frozen=True)
class MarketSpec:
    index: int
    symbol: str
    price_scale: int = 2
    base_scale: int = 4
    tick_size: float = 0.01
    lot_size: float = 0.0  # 0.0 means quantize by base_scale only


class LighterExchangeClient:
    """
    Thin adapter exposing the minimal interface the engine expects.
    Backed by the project’s existing API client (if present).
    """

    def __init__(
        self,
        *,
        base_url: str,
        account_index: int,
        api_key_index: int,
        api_key_private_key: str,
        rest_min_interval: float = 0.25,
    ) -> None:
        self._base_url = base_url
        self._account_index = int(account_index)
        self._api_key_index = int(api_key_index)
        self._api_key_private_key = api_key_private_key
        self._min_send_interval = float(rest_min_interval)

        # discovery caches
        self._market_index_to_symbol: Dict[int, str] = {}
        self._symbol_to_index: Dict[str, int] = {}

        # leverage overrides (optional, engine may set it)
        self._max_leverage_overrides: Dict[int, float] = {}

        # If you have a concrete API client, initialize it here.
        try:
            from .api import Client  # type: ignore
            self._api = Client(
                base_url=base_url,
                account_index=self._account_index,
                api_key_index=self._api_key_index,
                private_key=self._api_key_private_key,
                min_interval=self._min_send_interval,
            )
        except Exception:
            self._api = None

    async def start(self) -> None:
        if hasattr(self._api, "start") and asyncio.iscoroutinefunction(self._api.start):
            await self._api.start()

    async def close(self) -> None:
        if hasattr(self._api, "close") and asyncio.iscoroutinefunction(self._api.close):
            await self._api.close()

    # ------- Discovery -------

    async def refresh_markets(self) -> None:
        idx_to_sym: Dict[int, str] = {}
        # Attempt to discover markets via the API, when available
        if self._api and hasattr(self._api, "list_markets"):
            try:
                rows = await self._api.list_markets()
                for row in rows or []:
                    try:
                        idx = int(row.get("index"))
                        sym = str(row.get("symbol") or row.get("market_id") or idx)
                        idx_to_sym[idx] = sym
                    except Exception:
                        continue
            except Exception as exc:  # noqa: BLE001
                LOG.debug("refresh_markets: api list_markets failed: %s", exc)
        # Always populate a contiguous universe of market identifiers from 0..max_index
        # using numeric strings as symbols for any missing indices.  This ensures
        # the engine has a stable universe to scan when the underlying API only
        # reports a handful of markets or none at all.  The maximum index can be
        # overridden via the LBG_STATIC_FALLBACK_MAX_INDEX environment variable; it
        # defaults to 90, yielding a universe of 91 markets.
        fallback_max = 90
        try:
            fallback_max = int(os.environ.get("LBG_STATIC_FALLBACK_MAX_INDEX", fallback_max))
        except Exception:
            pass
        for idx in range(fallback_max + 1):
            if idx not in idx_to_sym:
                idx_to_sym[idx] = str(idx)
        # Update internal maps
        self._market_index_to_symbol = idx_to_sym
        # symbol -> index mapping (case-insensitive)
        self._symbol_to_index = {v: k for k, v in idx_to_sym.items()}
        # Add uppercase variants
        self._symbol_to_index.update({k.upper(): v for k, v in self._symbol_to_index.items()})
        LOG.info("exchange.refresh_markets: discovered=%d universe=%d", len(rows or [] if 'rows' in locals() else []), len(self._market_index_to_symbol))

    def market_meta(self, market_id: str) -> MarketMeta:
        # Accept "symbol", "SYMBOL", or numeric index as string
        if isinstance(market_id, str):
            s = market_id.strip()
            # numeric?
            try:
                idx = int(s)
                return MarketMeta(index=idx, market_id=str(idx), leverage_supported=True)
            except ValueError:
                pass
            # symbol lookup
            idx = self._symbol_to_index.get(s) or self._symbol_to_index.get(s.upper())
            if idx is not None:
                return MarketMeta(index=int(idx), market_id=str(s), leverage_supported=True)
        raise KeyError(f"unknown market_id {market_id!r}")

    # ------- Data access -------

    async def fetch_positions(self) -> List[Dict[str, Any]]:
        if self._api and hasattr(self._api, "fetch_positions"):
            try:
                rows = await self._api.fetch_positions()
                return rows or []
            except Exception as exc:  # noqa: BLE001
                LOG.debug("fetch_positions failed: %s", exc)
        return []

    async def fetch_candles(self, *, market_index: int, resolution: str, limit: int = 200) -> List[Dict[str, Any]]:
        if self._api and hasattr(self._api, "fetch_candles"):
            try:
                rows = await self._api.fetch_candles(market_index=market_index, resolution=resolution, limit=limit)
                return rows or []
            except Exception as exc:  # noqa: BLE001
                LOG.debug("fetch_candles failed mk=%s: %s", market_index, exc)
        return []

    async def fetch_orderbook(self, *, market_index: int, depth: int = 10) -> Dict[str, Any]:
        if self._api and hasattr(self._api, "fetch_orderbook"):
            try:
                book = await self._api.fetch_orderbook(market_index=market_index, depth=depth)
                if isinstance(book, dict):
                    return book
            except Exception as exc:  # noqa: BLE001
                LOG.debug("fetch_orderbook failed mk=%s: %s", market_index, exc)
        return {"bids": [], "asks": []}

    async def get_market_spec(self, market_index: int) -> MarketSpec:
        # If API exposes precise scales / tick sizes, use them
        if self._api and hasattr(self._api, "get_market_spec"):
            try:
                s = await self._api.get_market_spec(market_index)
                return MarketSpec(
                    index=int(s.get("index", market_index)),
                    symbol=str(s.get("symbol", self._market_index_to_symbol.get(market_index, str(market_index)))),
                    price_scale=int(s.get("price_scale", 2)),
                    base_scale=int(s.get("base_scale", 4)),
                    tick_size=float(s.get("tick_size", 0.01)),
                    lot_size=float(s.get("lot_size", 0.0)),
                )
            except Exception as exc:  # noqa: BLE001
                LOG.debug("get_market_spec failed mk=%s: %s", market_index, exc)

        # Fallback generic spec
        sym = self._market_index_to_symbol.get(market_index, str(market_index))
        return MarketSpec(index=int(market_index), symbol=str(sym), price_scale=2, base_scale=4, tick_size=0.01, lot_size=0.0)

    # ------- Account helpers (optional) -------

    async def fetch_account_state(self) -> Optional[Dict[str, Any]]:
        if self._api and hasattr(self._api, "fetch_account_state"):
            try:
                return await self._api.fetch_account_state()
            except Exception as exc:  # noqa: BLE001
                LOG.debug("fetch_account_state failed: %s", exc)
        return None

    async def fetch_account(self) -> Optional[Dict[str, Any]]:
        if self._api and hasattr(self._api, "fetch_account"):
            try:
                return await self._api.fetch_account()
            except Exception as exc:  # noqa: BLE001
                LOG.debug("fetch_account failed: %s", exc)
        return None

    async def fetch_balances(self) -> Optional[Dict[str, Any]]:
        if self._api and hasattr(self._api, "fetch_balances"):
            try:
                return await self._api.fetch_balances()
            except Exception as exc:  # noqa: BLE001
                LOG.debug("fetch_balances failed: %s", exc)
        return None

    # ------- Trading -------

    async def update_leverage(self, *, market_index: int, initial_margin_fraction_bps: int, margin_mode: int = 0) -> None:
        if self._api and hasattr(self._api, "update_leverage"):
            await self._api.update_leverage(
                market_index=market_index,
                initial_margin_fraction_bps=int(initial_margin_fraction_bps),
                margin_mode=int(margin_mode),
            )

    async def submit_order(
        self,
        *,
        market_index: int,
        side: OrderSide,
        base_amount_int: int,
        price_int: int,
        leverage: float,
        order_type: OrderType,
        tif: TimeInForce,
        reduce_only: bool,
        trigger_price: Optional[int] = None,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], Optional[Exception]]:
        if not self._api or not hasattr(self._api, "submit_order"):
            return None, None, RuntimeError("submit_order not available")

        try:
            # Some venues require leverage/IMF update before order
            if hasattr(self._api, "ensure_leverage"):
                await self._api.ensure_leverage(market_index=market_index, leverage=float(leverage))

            resp = await self._api.submit_order(
                market_index=market_index,
                side=side.value if isinstance(side, OrderSide) else str(side),
                base_amount_int=int(base_amount_int),
                price_int=int(price_int),
                order_type=order_type.value if isinstance(order_type, OrderType) else str(order_type),
                tif=tif.value if isinstance(tif, TimeInForce) else str(tif),
                reduce_only=bool(reduce_only),
                trigger_price=trigger_price,
            )
            return None, resp, None
        except Exception as exc:  # noqa: BLE001
            return None, None, exc
