# lighterbot/exchange/client_base.py
# Thin, fail-safe wrapper around your underlying API that guarantees the methods the engine calls.
from __future__ import annotations
import asyncio
import logging
from typing import Any, Dict, List, Optional, Tuple

try:
    # Your real API; names may differ across branches
    from lighterbot.exchange.api import LighterExchangeAPI  # type: ignore
except Exception:  # pragma: no cover
    LighterExchangeAPI = None  # type: ignore

from .api_shim import MarketMeta, MarketSpec, OrderSide, OrderType, TimeInForce

LOG = logging.getLogger(__name__)


class LighterExchangeClient:
    def __init__(
        self,
        base_url: str,
        account_index: int,
        api_key_index: int,
        api_key_private_key: str,
        rest_min_interval: float = 0.25,
    ) -> None:
        self._base_url = str(base_url)
        self._account_index = int(account_index)
        self._api_key_index = int(api_key_index)
        self._api_key_private_key = str(api_key_private_key)
        self._min_send_interval = float(rest_min_interval)

        self._api = None
        self._market_index_to_symbol: Dict[int, str] = {}
        self._symbol_to_index: Dict[str, int] = {}

    async def start(self) -> None:
        if LighterExchangeAPI is None:
            LOG.warning("LighterExchangeAPI not present; running in stub mode")
            return
        self._api = LighterExchangeAPI(
            base_url=self._base_url,
            account_index=self._account_index,
            api_key_index=self._api_key_index,
            api_key_private_key=self._api_key_private_key,
            min_send_interval=self._min_send_interval,
        )
        # some implementations require explicit connect
        connect = getattr(self._api, "start", None)
        if callable(connect):
            await connect()
        await self.refresh_markets()

    async def close(self) -> None:
        if self._api is None:
            return
        stop = getattr(self._api, "close", None)
        if callable(stop):
            await stop()

    # ---------- discovery ----------
    async def refresh_markets(self) -> None:
        idx_to_sym: Dict[int, str] = {}
        if self._api is not None:
            # try a range of method names to discover markets
            for meth in ("list_markets", "fetch_markets", "get_markets", "markets"):
                fn = getattr(self._api, meth, None)
                if not callable(fn):
                    continue
                try:
                    res = await fn() if asyncio.iscoroutinefunction(fn) else fn()
                except Exception as exc:  # noqa: BLE001
                    LOG.debug("market discovery via %s failed: %s", meth, exc)
                    continue
                # normalize common shapes
                try:
                    if isinstance(res, dict) and "markets" in res:
                        items = res["markets"]
                    else:
                        items = res
                    for it in items or []:
                        # accept either dicts or tuples
                        if isinstance(it, dict):
                            idx = int(it.get("index") or it.get("id") or it.get("order_book_index"))
                            sym = str(it.get("symbol") or it.get("market") or it.get("name") or idx)
                        elif isinstance(it, (list, tuple)) and len(it) >= 2:
                            idx = int(it[0])
                            sym = str(it[1])
                        else:
                            continue
                        idx_to_sym[idx] = sym
                except Exception as exc:  # noqa: BLE001
                    LOG.debug("normalizing market discovery failed: %s", exc)
        # fallback seeding if API absent or returned nothing
        if not idx_to_sym:
            # minimal seed; expand if you know your indices
            idx_to_sym = {
                0: "BTC",
                1: "ETH",
                2: "SOL",
                3: "BNB",
                4: "XRP",
                5: "ADA",
                6: "DOGE",
                7: "LINK",
                8: "TON",
                9: "TRX",
                10: "APT",
                11: "ARB",
                12: "AVAX",
                13: "OP",
                14: "TIA",
                15: "SUI",
                16: "MATIC",
                17: "PEPE",
                18: "SEI",
                19: "NEAR",
                20: "AAVE",
                21: "ATOM",
                22: "ETC",
                23: "FIL",
                24: "UNI",
                25: "LTC",
                26: "XLM",
                27: "ICP",
                28: "INJ",
                29: "RNDR",
            }
        self._market_index_to_symbol = dict(sorted(idx_to_sym.items()))
        self._symbol_to_index = {v: k for k, v in self._market_index_to_symbol.items()}
        self._symbol_to_index.update({str(k): k for k in self._market_index_to_symbol.keys()})

    # ---------- metadata ----------
    def market_meta(self, ref: str) -> MarketMeta:
        # ref can be index string or symbol
        try:
            idx = int(str(ref).strip())
        except Exception:
            idx = self._symbol_to_index.get(str(ref).strip(), None)  # type: ignore[assignment]
        if idx is None or idx not in self._market_index_to_symbol:
            raise KeyError(f"unknown market ref={ref!r}")
        return MarketMeta(index=idx, market_id=str(idx), leverage_supported=True)

    async def get_market_spec(self, market_index: int) -> MarketSpec:
        # Try to pull live spec; otherwise return a safe default
        if self._api is not None:
            for meth in ("get_market_spec", "market_spec", "spec"):
                fn = getattr(self._api, meth, None)
                if callable(fn):
                    try:
                        res = await fn(market_index) if asyncio.iscoroutinefunction(fn) else fn(market_index)
                        if isinstance(res, dict):
                            return MarketSpec(
                                index=int(res.get("index", market_index)),
                                market_id=str(res.get("market_id", market_index)),
                                base_scale=int(res.get("base_scale", 4)),
                                price_scale=int(res.get("price_scale", 2)),
                                tick_size=float(res.get("tick_size", 0.01)),
                                lot_size=float(res.get("lot_size", 0.0)),
                            )
                    except Exception as exc:  # noqa: BLE001
                        LOG.debug("get_market_spec via %s failed: %s", meth, exc)
        sym = self._market_index_to_symbol.get(market_index, str(market_index))
        return MarketSpec(index=market_index, market_id=str(sym), base_scale=4, price_scale=2, tick_size=0.01, lot_size=0.0)

    # ---------- data ----------
    async def fetch_positions(self) -> List[Dict]:
        if self._api is None:
            return []
        for meth in ("fetch_positions", "positions", "get_positions"):
            fn = getattr(self._api, meth, None)
            if callable(fn):
                try:
                    res = await fn() if asyncio.iscoroutinefunction(fn) else fn()
                    return list(res or [])
                except Exception as exc:  # noqa: BLE001
                    LOG.debug("fetch_positions via %s failed: %s", meth, exc)
        return []

    async def fetch_candles(self, market_index: int, resolution: str, limit: int = 200) -> List[Dict[str, Any]]:
        if self._api is None:
            return []
        for meth in ("fetch_candles", "candles", "get_candles"):
            fn = getattr(self._api, meth, None)
            if callable(fn):
                try:
                    res = await fn(market_index=market_index, resolution=resolution, limit=limit) if asyncio.iscoroutinefunction(fn) else fn(market_index=market_index, resolution=resolution, limit=limit)
                    # normalize into list[dict]
                    out: List[Dict[str, Any]] = []
                    for row in res or []:
                        if isinstance(row, dict):
                            out.append(row)
                        elif isinstance(row, (list, tuple)) and len(row) >= 5:
                            # [ts, open, high, low, close, volume]
                            out.append({"close": float(row[4])})
                    return out
                except Exception as exc:  # noqa: BLE001
                    LOG.debug("fetch_candles via %s failed: %s", meth, exc)
        return []

    async def fetch_orderbook(self, market_index: int, depth: int = 10) -> Dict[str, List[Tuple[float, float]]]:
        if self._api is None:
            return {}
        for meth in ("fetch_orderbook", "orderbook", "get_orderbook"):
            fn = getattr(self._api, meth, None)
            if callable(fn):
                try:
                    res = await fn(market_index=market_index, depth=depth) if asyncio.iscoroutinefunction(fn) else fn(market_index=market_index, depth=depth)
                    # normalize
                    if isinstance(res, dict):
                        bids = [(float(p), float(q)) for p, q in (res.get("bids") or [])]
                        asks = [(float(p), float(q)) for p, q in (res.get("asks") or [])]
                        return {"bids": bids, "asks": asks}
                except Exception as exc:  # noqa: BLE001
                    LOG.debug("fetch_orderbook via %s failed: %s", meth, exc)
        return {}
