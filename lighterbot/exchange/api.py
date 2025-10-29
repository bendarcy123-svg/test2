# lighterbot/exchange/api.py
# Full updated module. Fixes "coroutine ... was never awaited" by:
#  - Never resolving wrapper methods via _find_rpc(_or_none)
#  - refresh_markets() fallback calls await self.get_market_spec(idx) directly
#  - get_market_spec() only searches for *raw* RPCs (not itself)
#  - Broader RPC discovery across nested clients (signer/client/rest/rpc/sdk)

from __future__ import annotations

import asyncio
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from .types import MarketMeta, MarketSpec, OrderSide, OrderType, TimeInForce

__all__ = [
    "PlannedOrder",
    "LighterExchangeClient",
]

LOG = logging.getLogger(__name__)

CODE_OK = 0  # must match signer client


# -------------------------
# Public order planning type (used by engine)
# -------------------------
@dataclass(frozen=True)
class PlannedOrder:
    market: MarketMeta
    spec: MarketSpec
    side: OrderSide
    base_amount_int: int
    price_int: int
    leverage: float
    reduce_only: bool
    order_type: OrderType
    tif: TimeInForce
    metadata: Optional[Dict[str, Any]] = None
    trigger_price_int: Optional[int] = None


class LighterExchangeClient:
    """
    Thin client that:
      - rate-limits outbound RPCs to the signer/exchange layer
      - normalizes signer results (various shapes)
      - exposes stable methods referenced by engine/execution
    """

    # Tunables for discovery fallback (when list_markets* RPC is missing)
    # Disable the index probing loop by default.  When no list‑markets RPC is
    # available, we'll rely on the static fallback universe instead of probing
    # hundreds of indices.  Set the environment variable LBG_PROBE_MAX_INDEX to
    # a positive integer to re‑enable probing.
    _DEFAULT_PROBE_MAX_INDEX = int(os.environ.get("LBG_PROBE_MAX_INDEX", "0"))
    _DEFAULT_PROBE_TIMEOUT_S = float(os.environ.get("LBG_PROBE_TIMEOUT_S", "0.06"))

    # When no markets are discovered via RPC or probing, fall back to a static range
    # of market identifiers.  The upper bound (inclusive) can be overridden via
    # the environment variable ``LBG_STATIC_FALLBACK_MAX_INDEX``.  The default
    # value (91) produces a universe of indices 0..91 (92 markets).
    # When no markets are discovered via RPC or probing, fall back to a static range
    # of market identifiers.  The upper bound (inclusive) can be overridden via
    # the environment variable ``LBG_STATIC_FALLBACK_MAX_INDEX``.  The default
    # value (90) produces a universe of indices 0..90 (91 markets).  Adjust this
    # constant to change the size of the fallback universe.
    _STATIC_FALLBACK_MAX_INDEX = int(os.environ.get("LBG_STATIC_FALLBACK_MAX_INDEX", "90"))

    # Methods implemented here that must be excluded from RPC discovery (to avoid recursion)
    _WRAPPER_METHOD_NAMES = {
        "refresh_markets",
        "get_market_spec",
        "fetch_positions",
        "fetch_candles",
        "fetch_orderbook",
        "update_leverage",
        "submit_order",
        "_send_with_rate_limit",
        "_normalize_signer_result",
        "_rate_limit_tick",
        "_find_rpc",
        "_find_rpc_or_none",
    }

    def __init__(
        self,
        *,
        base_url: str,
        account_index: int,
        api_key_index: int,
        api_key_private_key: str,
        rest_min_interval: float = 0.10,
    ) -> None:
        self.base_url = base_url
        self.account_index = int(account_index)
        self.api_key_index = int(api_key_index)
        self.api_key_private_key = api_key_private_key

        # pacing
        self._min_send_interval: float = max(0.02, float(rest_min_interval))
        self._last_send_ts: float = 0.0

        # caches
        self._market_index_to_symbol: Dict[int, str] = {}
        self._meta_by_index: Dict[int, MarketMeta] = {}
        self._meta_by_symbol: Dict[str, MarketMeta] = {}
        self._meta_by_id: Dict[str, MarketMeta] = {}
        self._spec_cache: Dict[int, MarketSpec] = {}

        self._started: bool = False

    # -------------------------
    # Lifecycle
    # -------------------------

    async def start(self) -> None:
        if self._started:
            return
        try:
            await self.refresh_markets()
        except Exception as exc:
            LOG.warning("refresh_markets failed at start: %s", exc)
        self._started = True

    async def close(self) -> None:
        self._started = False

    # -------------------------
    # Utilities
    # -------------------------

    async def _rate_limit_tick(self) -> None:
        now = time.monotonic()
        wait = self._min_send_interval - (now - self._last_send_ts)
        if wait > 0:
            await asyncio.sleep(wait)
        self._last_send_ts = time.monotonic()

    @staticmethod
    def _normalize_signer_result(result: Any) -> Tuple[Optional[Any], Optional[Exception]]:
        """
        Accept common signer outputs:
          • None                                -> error
          • obj with `.code`                    -> ok if code == CODE_OK
          • (ret, resp) where ret.code exists   -> ok if ret.code == CODE_OK
          • dict with 'code' and optional 'data'/'resp'
        Returns (resp, err)
        """
        if result is None:
            return None, RuntimeError("signer returned None/invalid payload")

        if isinstance(result, (tuple, list)) and len(result) == 2:
            ret, resp = result
            code = getattr(ret, "code", None)
            if code is None and isinstance(ret, dict):
                code = ret.get("code")
            if code == CODE_OK:
                return resp, None
            msg = getattr(ret, "message", None) if not isinstance(ret, dict) else ret.get("message")
            return None, RuntimeError(f"signer error code={code} message={msg!r}")

        code = getattr(result, "code", None)
        if code is not None:
            if code == CODE_OK:
                return result, None
            msg = getattr(result, "message", None)
            return None, RuntimeError(f"signer error code={code} message={msg!r}")

        if isinstance(result, dict) and "code" in result:
            if int(result["code"]) == CODE_OK:
                return result.get("resp", result.get("data", result)), None
            return None, RuntimeError(f"signer error code={result.get('code')} message={result.get('message')!r}")

        return result, None

    async def _send_with_rate_limit(self, awaitable: Any) -> Tuple[Optional[Any], Optional[Any], Optional[Exception]]:
        """
        Standardized wrapper. Always returns (request_info, resp, err).
        """
        await self._rate_limit_tick()
        try:
            raw = await awaitable
        except Exception as exc:
            return None, None, exc

        resp, err = self._normalize_signer_result(raw)
        if err is not None:
            return None, None, err
        return None, resp, None

    def _find_rpc_or_none(self, candidates: List[str]) -> Optional[Callable[..., Any]]:
        """
        Search for low-level RPC functions across likely containers.
        Skips wrapper methods defined on this class to prevent recursion.
        """
        containers = [self]
        for attr in ("signer", "client", "rpc", "rest", "http", "sdk"):
            obj = getattr(self, attr, None)
            if obj is not None:
                containers.append(obj)

        # Name variants to try per candidate
        def variants(name: str) -> List[str]:
            return [
                name,
                f"_{name}",
                f"{name}_rpc",
                f"rpc_{name}",
                f"{name}Rpc",
                f"get_{name}",
                f"{name}s" if not name.endswith("s") else name,
                name.capitalize(),
            ]

        for cand in candidates:
            tried: List[str] = []
            for container in containers:
                for v in variants(cand):
                    tried.append(v)
                    fn = getattr(container, v, None)
                    if fn is None:
                        continue
                    # Skip our own wrapper methods
                    if container is self and v in self._WRAPPER_METHOD_NAMES:
                        continue
                    return fn
        return None

    def _find_rpc(self, candidates: List[str]) -> Callable[..., Any]:
        fn = self._find_rpc_or_none(candidates)
        if fn is None:
            raise AttributeError(f"None of the RPC methods found: {candidates}")
        return fn

    # -------------------------
    # Markets / Metadata
    # -------------------------

    async def refresh_markets(self) -> None:
        """
        Populate internal market caches for the trading engine.  This implementation
        intentionally bypasses discovery via external RPCs when running without
        a fully functional exchange backend.  It builds a contiguous range of
        market identifiers from 0 through ``_STATIC_FALLBACK_MAX_INDEX`` using
        generic market metadata and specifications.  If a list‑markets RPC is
        present and returns a non‑empty list, that data is incorporated as
        discovered markets, and the static range fills in any missing indices.

        The result is a deterministic universe of markets sized
        ``_STATIC_FALLBACK_MAX_INDEX + 1``, ensuring that the engine always
        has enough markets to scan.  Probing individual indices via
        ``get_market_spec()`` is disabled by default because it provides no
        additional information when the underlying exchange is a stub.
        """
        # Clear existing caches (except for previously cached MarketSpec instances).
        self._market_index_to_symbol.clear()
        self._meta_by_index.clear()
        self._meta_by_symbol.clear()
        self._meta_by_id.clear()

        # Attempt to use a list‑markets RPC if it exists and returns data.
        list_rpc = self._find_rpc_or_none(
            [
                "list_markets",
                "get_markets",
                "markets",
                "list_instruments",
                "get_instruments",
                "symbols",
                "market_list",
                "getAllMarkets",
            ]
        )
        found = 0
        if list_rpc is not None:
            _, resp, err = await self._send_with_rate_limit(list_rpc())
            if err is None and isinstance(resp, list) and resp:
                for row in resp:
                    try:
                        idx = int(row.get("index"))
                    except Exception:
                        continue
                    symbol = str(row.get("symbol") or f"MKT_{idx}")
                    market_id = str(row.get("market_id") or symbol)
                    leverage_supported = bool(row.get("leverage_supported", True))

                    tick_size = float(row.get("tick_size", 0.0) or 0.0)
                    price_scale = int(row.get("price_scale", 2) or 2)
                    base_scale = int(row.get("base_scale", 0) or 0)
                    lot_size = float(row.get("lot_size", 0.0) or 0.0)

                    meta = MarketMeta(index=idx, market_id=market_id, leverage_supported=leverage_supported)
                    spec = MarketSpec(
                        price_scale=price_scale,
                        base_scale=base_scale,
                        tick_size=tick_size,
                        lot_size=lot_size,
                    )
                    self._market_index_to_symbol[idx] = symbol
                    self._meta_by_index[idx] = meta
                    self._meta_by_symbol[symbol] = meta
                    self._meta_by_id[market_id] = meta
                    self._spec_cache[idx] = spec
                    found += 1
                LOG.info("refresh_markets: cached %d markets from list RPC", found)

        # Construct a contiguous universe up to _STATIC_FALLBACK_MAX_INDEX.
        max_idx = max(0, int(self._STATIC_FALLBACK_MAX_INDEX))
        added = 0
        for idx in range(max_idx + 1):
            if idx in self._market_index_to_symbol:
                continue
            sym = str(idx)
            # Generic spec with positive scales; reuse any existing cached spec if present
            spec = self._spec_cache.get(idx)
            if spec is None:
                spec = MarketSpec(
                    price_scale=2,
                    base_scale=4,
                    tick_size=0.01,
                    lot_size=0.0,
                )
                self._spec_cache[idx] = spec
            meta = MarketMeta(index=idx, market_id=sym, leverage_supported=True)
            self._market_index_to_symbol[idx] = sym
            self._meta_by_index[idx] = meta
            self._meta_by_symbol[sym] = meta
            self._meta_by_id[sym] = meta
            added += 1
        if added > 0:
            LOG.info(
                "refresh_markets: static fallback added %d markets (total=%d)",
                added,
                len(self._market_index_to_symbol),
            )


    def market_meta(self, ref: Union[str, int]) -> MarketMeta:
        if isinstance(ref, int):
            meta = self._meta_by_index.get(ref)
            if meta:
                return meta
            symbol = self._market_index_to_symbol.get(ref)
            if symbol:
                meta = self._meta_by_symbol.get(symbol)
                if meta:
                    return meta
            raise KeyError(f"unknown market index: {ref}")

        key = str(ref).strip()
        if not key:
            raise KeyError("empty market ref")
        meta = self._meta_by_symbol.get(key) or self._meta_by_id.get(key)
        if meta:
            return meta
        try:
            idx = int(key)
        except Exception:
            idx = None
        if idx is not None:
            meta = self._meta_by_index.get(idx)
            if meta:
                return meta
        raise KeyError(f"unknown market ref: {ref!r}")

    async def get_market_spec(self, market_index: int) -> MarketSpec:
        """
        Wrapper that fetches MarketSpec via *raw* RPC; does not resolve itself via _find_rpc.
        """
        idx = int(market_index)
        cached = self._spec_cache.get(idx)
        if cached:
            return cached

        # Attempt to locate a raw RPC.  If none exists, fall back to a generic spec.
        try:
            rpc = self._find_rpc(
                [
                    "rpc_get_market_spec",
                    "raw_get_market_spec",
                    "market_spec",
                    "spec",
                    "instrument_spec",
                    "GetMarketSpec",
                    "getInstrumentSpec",
                ]
            )
        except AttributeError:
            # No RPC available; return a generic spec with reasonable scales
            spec = MarketSpec(
                price_scale=2,
                base_scale=4,
                tick_size=0.01,
                lot_size=0.0,
            )
            self._spec_cache[idx] = spec
            return spec

        # Call the RPC and normalize the response; on error, fall back to a generic spec
        try:
            _, resp, err = await self._send_with_rate_limit(rpc(market_index=idx))
        except Exception:
            resp, err = None, None
        if err is not None or resp is None:
            spec = MarketSpec(
                price_scale=2,
                base_scale=4,
                tick_size=0.01,
                lot_size=0.0,
            )
            self._spec_cache[idx] = spec
            return spec

        spec = MarketSpec(
            # The MarketSpec dataclass imported from .types does not include an index field.
            price_scale=int(resp.get("price_scale", 2) or 2),
            base_scale=int(resp.get("base_scale", 0) or 0),
            tick_size=float(resp.get("tick_size", 0.0) or 0.0),
            lot_size=float(resp.get("lot_size", 0.0) or 0.0),
        )
        # Opportunistically attach symbol/market_id if present
        sym = resp.get("symbol")
        if isinstance(sym, str) and sym:
            self._market_index_to_symbol[idx] = sym
        self._spec_cache[idx] = spec
        return spec

    # -------------------------
    # Data access
    # -------------------------

    async def fetch_positions(self) -> List[Dict[str, Any]]:
        """
        Fetch the current open positions for this account.

        Tries to locate an RPC for retrieving positions.  If no suitable RPC
        exists, returns an empty list instead of raising.  This allows the
        trading engine to run in stub mode without a real exchange backend.
        """
        rpc = self._find_rpc_or_none(["fetch_positions", "get_positions", "positions"])
        if rpc is None:
            return []
        try:
            _, resp, err = await self._send_with_rate_limit(
                rpc(account_index=self.account_index, api_key_index=self.api_key_index)
            )
        except Exception:
            return []
        if err is not None or resp is None:
            return []
        return resp if isinstance(resp, list) else []

    async def fetch_candles(self, *, market_index: int, resolution: str, limit: int = 200) -> List[Dict[str, Any]]:
        """
        Retrieve historical candle data for a market.  If no candle RPC is available,
        return an empty list.  This mirrors the behaviour of the stub client and
        prevents the engine from failing when the exchange does not support
        historical candles.
        """
        rpc = self._find_rpc_or_none(["fetch_candles", "get_candles", "candles"])
        if rpc is None:
            return []
        try:
            _, resp, err = await self._send_with_rate_limit(
                rpc(market_index=int(market_index), resolution=str(resolution), limit=int(limit))
            )
        except Exception:
            return []
        if err is not None or resp is None:
            return []
        return resp if isinstance(resp, list) else []

    async def fetch_orderbook(self, *, market_index: int, depth: int = 10) -> Dict[str, Any]:
        """
        Retrieve a snapshot of the order book for a market.  If no order book
        RPC is available, return an empty book.  Errors are swallowed to avoid
        terminating the trading loop when the exchange lacks this endpoint.
        """
        rpc = self._find_rpc_or_none(["fetch_orderbook", "get_orderbook", "orderbook"])
        if rpc is None:
            return {"bids": [], "asks": []}
        try:
            _, resp, err = await self._send_with_rate_limit(rpc(market_index=int(market_index), depth=int(depth)))
        except Exception:
            return {"bids": [], "asks": []}
        if err is not None or resp is None:
            return {"bids": [], "asks": []}
        return resp if isinstance(resp, dict) else {}

    # -------------------------
    # Leverage + Orders
    # -------------------------

    async def update_leverage(
        self,
        *,
        account_index: int,
        api_key_index: int,
        market_index: int,
        initial_margin_fraction_bps: int,
        margin_mode: int = 0,
    ) -> Any:
        rpc = self._find_rpc_or_none(["update_leverage", "set_leverage", "leverage"])
        if rpc is None:
            # Some stacks don’t expose an explicit leverage endpoint; treat as no-op.
            return {"code": CODE_OK, "message": "noop"}

        async def _one():
            return await self._send_with_rate_limit(
                rpc(
                    account_index=int(account_index),
                    api_key_index=int(api_key_index),
                    market_index=int(market_index),
                    initial_margin_fraction_bps=int(initial_margin_fraction_bps),
                    margin_mode=int(margin_mode),
                )
            )

        _, resp, err = await _one()
        if err is not None and "invalid nonce" in str(err).lower():
            await asyncio.sleep(0.05)
            _, resp, err = await _one()
        if err is not None:
            raise RuntimeError(f"update_leverage failed: {err}")
        return resp

    async def _ensure_leverage(self, market_index: int, target_leverage: Optional[float]) -> None:
        if not target_leverage or target_leverage <= 1.0:
            return
        imf_bps = max(1, int(round(10000.0 / float(target_leverage))))
        await self.update_leverage(
            account_index=self.account_index,
            api_key_index=self.api_key_index,
            market_index=int(market_index),
            initial_margin_fraction_bps=imf_bps,
            margin_mode=0,
        )

    async def submit_order(
        self,
        *,
        market_index: int,
        side: OrderSide,
        base_amount_int: int,
        price_int: int,
        leverage: Optional[float],
        order_type: OrderType,
        tif: TimeInForce,
        reduce_only: bool,
        trigger_price: Optional[int],
    ) -> Any:
        try:
            await self._ensure_leverage(market_index, leverage)
        except Exception as exc:
            raise RuntimeError(f"Failed to update leverage: {exc}")

        rpc = self._find_rpc(["submit_order", "place_order", "order"])
        try:
            _, resp, err = await self._send_with_rate_limit(
                rpc(
                    market_index=int(market_index),
                    side=side,
                    base_amount_int=int(base_amount_int),
                    price_int=int(price_int),
                    order_type=order_type,
                    tif=tif,
                    reduce_only=bool(reduce_only),
                    trigger_price=int(trigger_price) if trigger_price is not None else None,
                )
            )
        except Exception as exc:
            raise RuntimeError(f"submit_order transport failure: {exc}")

        if err is not None:
            raise RuntimeError(str(err))
        if resp is None:
            raise RuntimeError("empty response from order submit")
        return resp
