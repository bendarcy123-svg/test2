# lighterbot/engine.py
from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import replace
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

from lighterbot.config import BotConfig, load_config
from lighterbot.execution import ExecutionManager
from lighterbot.performance import TradePerformanceLogger
from lighterbot.risk import RiskDecision, RiskManager
from lighterbot.strategy import StrategySignal, StrategyWrapper, build_strategy as _build_strategy

# Exchange/types
from lighterbot.exchange.api import (
    LighterExchangeClient,
    MarketMeta,
    MarketSpec,
    OrderSide,
    OrderType,
    PlannedOrder,
    TimeInForce,
)

LOG = logging.getLogger("lighterbot.engine")


def _order_type_from_string(name: str) -> OrderType:
    n = (name or "").strip().upper()
    if n in {"MKT", "MARKET"}:
        return OrderType.MARKET
    if n in {"LMT", "LIMIT"}:
        return OrderType.LIMIT
    if n in {"STOP", "STOP_MARKET", "STP"}:
        return OrderType.STOP_MARKET
    return OrderType.MARKET


def _tif_from_string(name: str) -> TimeInForce:
    n = (name or "").strip().upper()
    if n in {"IOC"}:
        return TimeInForce.IOC
    if n in {"GTC"}:
        return TimeInForce.GTC
    if n in {"FOK"}:
        return TimeInForce.FOK
    return TimeInForce.IOC


class TradingEngine:
    """Coordinates data ingestion, strategy evaluation, risk checks, and order execution."""

    def __init__(self, config: Optional[BotConfig] = None) -> None:
        self.config = config or load_config()

        order_submit_min_interval = getattr(self.config, "order_submit_min_interval", 1.05)
        self.exchange = LighterExchangeClient(
            base_url=self.config.base_url,
            account_index=self.config.account_index,
            api_key_index=self.config.api_key_index,
            api_key_private_key=self.config.api_key_private_key,
            rest_min_interval=self.config.rest_min_interval,
        )
        if hasattr(self.exchange, "_min_send_interval"):
            self.exchange._min_send_interval = max(0.05, float(order_submit_min_interval))

        self.risk = RiskManager(
            self.config.risk,
            quick_take_profit_pct=getattr(self.config, "quick_take_profit_pct", 0.0),
            quick_take_profit_min_hold_sec=getattr(self.config, "quick_take_profit_min_hold_sec", 0.0),
            scalping_trial_margin=self.config.scalping_trial_margin_per_trade
            if getattr(self.config, "scalping_trial_enabled", False)
            else None,
            scalping_max_hold_sec=getattr(self.config, "scalping_max_hold_sec", 0.0),
            scalping_bracket_enabled=bool(getattr(self.config, "scalping_bracket_enabled", False)),
            max_leverage_overrides=getattr(self.config, "max_leverage_overrides", {}),
        )
        self.execution = ExecutionManager(
            self.exchange,
            max_concurrency=getattr(self.config, "execution_max_concurrency", 8),
        )

        self.strategies: List[StrategyWrapper] = [_build_strategy(cfg) for cfg in self.config.strategies]
        if not self.strategies:
            LOG.warning("No strategies configured; engine will only manage risk exits.")

        self._running = False
        self._order_type = _order_type_from_string(self.config.order_type)
        self._tif = _tif_from_string(self.config.time_in_force)

        self._scan_offset = 0
        performance_interval = getattr(self.config, "performance_log_interval_sec", 300.0)
        self._performance_logger = TradePerformanceLogger(log_interval_sec=float(performance_interval))

        raw_blacklist = getattr(self.config, "market_blacklist", [])
        blacklist: List[str] = [str(entry).strip() for entry in raw_blacklist if str(entry).strip()]
        self._market_blacklist: Set[str] = {entry for entry in blacklist}
        self._market_blacklist.update({entry.upper() for entry in blacklist})
        indices: Set[int] = set()
        for entry in blacklist:
            try:
                indices.add(int(entry))
            except (TypeError, ValueError):
                continue
        self._market_blacklist_indices: Set[int] = indices

        self._scalping_bracket_enabled = bool(getattr(self.config, "scalping_bracket_enabled", False))
        self._scalping_bracket_tp = max(0.0, float(getattr(self.config, "scalping_bracket_tp_pct", 0.0)))
        self._scalping_bracket_sl = max(0.0, float(getattr(self.config, "scalping_bracket_sl_pct", 0.0)))
        self._scalping_brackets: Dict[int, Dict[str, Any]] = {}

        self._account_refresh_interval = max(0.5, float(getattr(self.config, "account_refresh_interval_sec", 5.0)))
        self._next_account_refresh = 0.0
        self._cached_account_balance: Optional[float] = None

        self._force_flatten_interval = float(getattr(self.config, "force_flatten_interval_sec", 0.0))
        self._last_force_flatten = 0.0

    async def start(self) -> None:
        await self.exchange.start()
        self._running = True
        LOG.info("Trading engine started with %s strategies", len(self.strategies))

    async def stop(self) -> None:
        self._running = False
        await self.exchange.close()

    async def run(self) -> None:
        await self.start()
        try:
            while self._running:
                await self._run_iteration()
                await asyncio.sleep(self.config.poll_interval)
        finally:
            await self.stop()

    async def _run_iteration(self) -> None:
        await self.exchange.refresh_markets()

        now = time.monotonic()
        account_balance = await self._fetch_account_balance()

        positions_raw = await self.exchange.fetch_positions()
        raw_position_present = any(
            isinstance(p, dict) and abs(self._position_size_from_payload(p)) >= 1e-9 for p in positions_raw or []
        )
        position_sizes, position_details = self._map_positions(positions_raw)
        has_positions = raw_position_present or any(abs(size) >= 1e-9 for size in position_sizes.values())

        # universe selection
        if self.config.watch_markets:
            universe = [str(x).strip() for x in self.config.watch_markets if str(x).strip()]
        else:
            # discovered from exchange mapping
            mapping = getattr(self.exchange, "_market_index_to_symbol", {})
            universe = [str(v).strip() for v in mapping.values()] if mapping else []
        # blacklist filter
        universe = [mid for mid in universe if not self._is_blacklisted(mid)]
        if not universe:
            LOG.info(
                "idle: universe empty (discovered=%d, watch_markets=%d, blacklist=%d)",
                len(getattr(self.exchange, "_market_index_to_symbol", {})),
                len(getattr(self.config, "watch_markets", [])),
                len(getattr(self.config, "market_blacklist", [])),
            )
            return

        batch_size = max(1, min(self.config.scan_market_batch_size, len(universe)))

        # prioritise current exposures
        essential = [
            market_id
            for market_id, size in position_sizes.items()
            if abs(size) >= 1e-9 and not self._is_blacklisted(market_id)
        ]
        selected: List[str] = list(dict.fromkeys([m for m in essential if m in universe]))

        start = self._scan_offset % len(universe)
        idx = 0
        while len(selected) < batch_size and idx < len(universe):
            candidate = universe[(start + idx) % len(universe)]
            idx += 1
            if candidate in selected or self._is_blacklisted(candidate):
                continue
            selected.append(candidate)

        advance = max(1, idx) if len(universe) > 0 else 0
        self._scan_offset = (self._scan_offset + advance) % len(universe)

        LOG.info("discovery: selected_batch=%d batch_size=%d universe=%d", len(selected), batch_size, len(universe))

        market_meta_cache: Dict[str, MarketMeta] = {}
        market_data_by_index: Dict[int, Dict[str, Any]] = {}

        # fetch market data for selected
        for requested_id in selected:
            if self._is_blacklisted(requested_id):
                continue
            meta = self._lookup_market_meta(requested_id, market_meta_cache)
            if not meta:
                LOG.debug("Skipping unknown market identifier %s", requested_id)
                continue
            if self._is_blacklisted(meta.market_id, index=meta.index):
                continue

            info = market_data_by_index.setdefault(
                meta.index,
                {"candles": [], "orderbook": {}, "mid_price": None},
            )

            candle_rows = await self.exchange.fetch_candles(
                market_index=meta.index,
                resolution=self.config.candle_resolution,
                limit=200,
            )
            if candle_rows:
                info["candles"] = candle_rows

            book_rows = await self.exchange.fetch_orderbook(market_index=meta.index, depth=10)
            if isinstance(book_rows, dict) and (book_rows.get("bids") or book_rows.get("asks")):
                info["orderbook"] = book_rows
                bids = book_rows.get("bids") or []
                asks = book_rows.get("asks") or []
                try:
                    top_bid = float(bids[0][0]) if bids else None
                except (TypeError, ValueError, IndexError):
                    top_bid = None
                try:
                    top_ask = float(asks[0][0]) if asks else None
                except (TypeError, ValueError, IndexError):
                    top_ask = None
                if top_bid and top_ask and top_bid > 0 and top_ask > 0:
                    info["mid_price"] = (top_bid + top_ask) / 2.0

        # prepare strategy input keyed by aliases
        market_data_for_strategies: Dict[str, Dict[str, Any]] = {}
        unique_meta_by_index: Dict[int, MarketMeta] = {}
        for meta in market_meta_cache.values():
            unique_meta_by_index[meta.index] = meta
        for meta in unique_meta_by_index.values():
            payload = market_data_by_index.get(meta.index, {"candles": [], "orderbook": {}, "mid_price": None})
            symbol = getattr(self.exchange, "_market_index_to_symbol", {}).get(meta.index)
            aliases: Set[str] = set()
            if symbol:
                aliases.update(self._alias_variants(symbol))
            aliases.update(self._alias_variants(meta.market_id))
            aliases.update(self._alias_variants(meta.index))
            for alias in aliases:
                market_data_for_strategies[alias] = payload

        spec_cache: Dict[int, MarketSpec] = {}
        exit_markets: Set[int] = set()

        weighted_signals: List[StrategySignal] = []
        for wrapper in self.strategies:
            try:
                strategy_signals = await wrapper.strategy.generate_signals(
                    market_data_for_strategies,
                    position_sizes,
                )
            except Exception as exc:  # noqa: BLE001
                LOG.exception("strategy %s failed: %s", wrapper.strategy.name, exc)
                continue
            for sig in strategy_signals:
                scaled = replace(sig, target_notional=sig.target_notional * wrapper.weight)
                weighted_signals.append(scaled)

        aggregated_signals = self._aggregate_signals(weighted_signals)

        planned_orders: List[PlannedOrder] = []
        for signal in aggregated_signals:
            if self._is_blacklisted(signal.market_id):
                continue
            meta = self._lookup_market_meta(signal.market_id, market_meta_cache)
            if not meta:
                continue
            if self._is_blacklisted(meta.market_id, index=meta.index):
                continue
            spec = spec_cache.get(meta.index)
            if spec is None:
                spec = await self.exchange.get_market_spec(meta.index)
                spec_cache[meta.index] = spec
            entry_data = market_data_by_index.get(meta.index, {})
            last_price = self._resolve_last_price(
                market_id=signal.market_id,
                entry_data=entry_data,
                position_details=position_details,
            )
            if last_price is None or last_price <= 0:
                continue
            decision = self.risk.assess(
                signal,
                spec,
                last_price=last_price,
                leverage_supported=meta.leverage_supported,
                open_positions=position_sizes,
                position_details=position_details,
                account_balance=account_balance,
            )
            if decision is None:
                continue
            order_type = self._order_type
            tif = self._tif
            price_int = decision.price_int
            bracket_info = None
            if (
                not decision.reduce_only
                and self._scalping_bracket_enabled
                and self._is_scalping_signal(signal)
            ):
                bracket_info = self._scalping_bracket_thresholds(decision)
            if decision.reduce_only:
                if getattr(decision, "trigger_reason", None) == "scalping_timeout":
                    order_type = OrderType.LIMIT
                    tif = TimeInForce.IOC
                    tick_int = max(1, int(round(spec.tick_size * spec.price_scale)))
                    if decision.side == OrderSide.SELL:
                        price_int = max(1, price_int - tick_int)
                    else:
                        price_int = price_int + tick_int
                else:
                    order_type = OrderType.MARKET
                    tif = TimeInForce.IOC
            extra_metadata: Dict[str, Any] = {"leg": "entry"}
            if bracket_info:
                extra_metadata["scalping_bracket"] = bracket_info
            primary_order = PlannedOrder(
                market=meta,
                spec=spec,
                side=decision.side,
                base_amount_int=decision.base_amount_int,
                price_int=price_int,
                leverage=decision.leverage,
                reduce_only=decision.reduce_only,
                order_type=order_type,
                tif=tif,
                metadata=self._compose_order_metadata(
                    decision=decision,
                    signal=signal,
                    extra=extra_metadata,
                ),
            )
            planned_orders.append(primary_order)
            if decision.reduce_only:
                exit_markets.add(meta.index)
            if not decision.reduce_only:
                planned_orders.extend(self._build_exit_orders(decision, spec, meta, signal))

        # quick risk exits for existing positions if no strategy exit
        processed_indices: Set[int] = set()
        for market_id, current_pos in position_sizes.items():
            if abs(current_pos) < 1e-9 or self._is_blacklisted(market_id):
                continue
            meta = self._lookup_market_meta(market_id, market_meta_cache)
            if not meta:
                continue
            if meta.index in processed_indices:
                continue
            processed_indices.add(meta.index)
            if meta.index in exit_markets:
                continue
            if self._is_blacklisted(meta.market_id, index=meta.index):
                continue
            spec = spec_cache.get(meta.index)
            if spec is None:
                spec = await self.exchange.get_market_spec(meta.index)
                spec_cache[meta.index] = spec
            entry_data = market_data_by_index.get(meta.index, {})
            last_price = self._resolve_last_price(
                market_id=market_id,
                entry_data=entry_data,
                position_details=position_details,
            )
            if last_price is None or last_price <= 0:
                continue
            if self._scalping_bracket_enabled:
                bracket_state = self._scalping_brackets.get(meta.index)
                if bracket_state and abs(current_pos) < 1e-9:
                    self._clear_scalping_bracket(meta)
                    bracket_state = None
                if bracket_state:
                    trigger_order = self._maybe_trigger_scalping_bracket(
                        bracket_state,
                        current_pos,
                        last_price,
                    )
                    if trigger_order:
                        planned_orders.append(trigger_order)
                        exit_markets.add(meta.index)
                        continue
            decision = self.risk.evaluate_existing_position(
                market_id=market_id,
                current_pos=current_pos,
                spec=spec,
                last_price=last_price,
                position_details=position_details,
            )
            if decision is None:
                continue
            order_type = self._order_type
            tif = self._tif
            price_int = decision.price_int
            if decision.reduce_only:
                if getattr(decision, "trigger_reason", None) == "scalping_timeout":
                    order_type = OrderType.LIMIT
                    tif = TimeInForce.IOC
                    tick_int = max(1, int(round(spec.tick_size * spec.price_scale)))
                    if decision.side == OrderSide.SELL:
                        price_int = max(1, price_int - tick_int)
                    else:
                        price_int = price_int + tick_int
                else:
                    order_type = OrderType.MARKET
                    tif = TimeInForce.IOC
                planned_orders.append(
                    PlannedOrder(
                        market=meta,
                        spec=spec,
                        side=decision.side,
                        base_amount_int=decision.base_amount_int,
                        price_int=price_int,
                        leverage=decision.leverage,
                        reduce_only=decision.reduce_only,
                        order_type=order_type,
                        tif=tif,
                        metadata=self._compose_order_metadata(
                            decision=decision,
                            signal=None,
                            extra={"leg": "risk_exit", "market_id": market_id},
                        ),
                    )
                )
            exit_markets.add(meta.index)

        # periodic force-flatten
        flatten_orders: List[PlannedOrder] = []
        if (
            self._force_flatten_interval > 0.0
            and (now - self._last_force_flatten) >= self._force_flatten_interval
            and position_sizes
        ):
            flatten_orders = await self._force_flatten_positions(
                positions=positions_raw,
                position_details=position_details,
                spec_cache=spec_cache,
                market_meta_cache=market_meta_cache,
                market_data_by_index=market_data_by_index,
                exit_markets=exit_markets,
            )
            if flatten_orders:
                self._last_force_flatten = now
                planned_orders.extend(flatten_orders)

        # submit
        submit_tasks = [
            self.execution.submit(
                market_index=order.market.index,
                side=order.side,
                base_amount_int=order.base_amount_int,
                price_int=order.price_int,
                leverage=order.leverage,
                order_type=order.order_type,
                tif=order.tif,
                reduce_only=order.reduce_only,
                trigger_price=getattr(order, "trigger_price_int", None),
            )
            for order in planned_orders
        ]
        submission_results: List[bool] = []
        if submit_tasks:
            submission_results = await asyncio.gather(*submit_tasks)
            timestamp = time.time()
            for order, success in zip(planned_orders, submission_results):
                self._performance_logger.record(order, success=success, timestamp=timestamp)
                self._handle_scalping_bracket_submission(order, success)
        else:
            timestamp = time.time()
        self._performance_logger.maybe_emit(LOG, timestamp=timestamp)

    async def _fetch_account_balance(self) -> Optional[float]:
        # Cached fetch interval guard
        now = time.monotonic()
        if self._cached_account_balance is not None and now < self._next_account_refresh:
            return self._cached_account_balance

        fetchers = (
            getattr(self.exchange, "fetch_account_state", None),
            getattr(self.exchange, "fetch_account", None),
            getattr(self.exchange, "fetch_balances", None),
        )
        balance: Optional[float] = None
        for fetch in fetchers:
            if fetch is None:
                continue
            try:
                snapshot = await fetch()
            except Exception as exc:  # noqa: BLE001
                LOG.debug("account balance fetch via %s failed: %s", getattr(fetch, "__name__", "?"), exc)
                continue
            balance = self._extract_balance(snapshot)
            if balance is not None:
                break

        self._cached_account_balance = balance
        self._next_account_refresh = now + self._account_refresh_interval
        return balance

    def _extract_balance(self, payload: Any) -> Optional[float]:
        if payload is None:
            return None
        if isinstance(payload, (int, float)):
            return float(payload)
        if isinstance(payload, dict):
            preferred_keys = (
                "available_balance",
                "available",
                "cash",
                "usd",
                "usd_available",
                "balance",
                "free",
                "equity",
            )
            for key in preferred_keys:
                value = payload.get(key)
                if value is None:
                    continue
                if isinstance(value, (int, float)):
                    return float(value)
                if isinstance(value, dict):
                    nested = self._extract_balance(value)
                    if nested is not None:
                        return nested
            for value in payload.values():
                nested = self._extract_balance(value)
                if nested is not None:
                    return nested
            return None
        if isinstance(payload, (list, tuple, set)):
            for item in payload:
                nested = self._extract_balance(item)
                if nested is not None:
                    return nested
            return None
        return None

    def _aggregate_signals(self, signals: Iterable[StrategySignal]) -> List[StrategySignal]:
        combined: Dict[Tuple[str, OrderSide], Dict[str, Any]] = {}
        for sig in signals:
            key = (sig.market_id, sig.side)
            bucket = combined.setdefault(
                key,
                {
                    "notional": 0.0,
                    "confidence": 0.0,
                    "reduce_only": False,
                    "leverage": [],
                    "stop_losses": [],
                    "take_profits": [],
                    "risk_tiers": set(),
                    "sources": {},
                    "metadata": {},
                },
            )
            bucket["notional"] += sig.target_notional_with_confidence()
            bucket["confidence"] = max(bucket["confidence"], sig.clipped_confidence())
            if sig.price is not None:
                bucket["price"] = sig.price
            if sig.leverage:
                bucket.setdefault("leverage", []).append(sig.leverage)
            if sig.reduce_only:
                bucket["reduce_only"] = True
            if sig.stop_loss_pct:
                bucket.setdefault("stop_losses", []).append(float(sig.stop_loss_pct))
            if sig.take_profit_pct:
                bucket.setdefault("take_profits", []).append(float(sig.take_profit_pct))
            if sig.risk_tier:
                bucket.setdefault("risk_tiers", set()).add(sig.risk_tier)
            if sig.metadata:
                meta = dict(bucket.get("metadata") or {})
                meta.update(sig.metadata)
                bucket["metadata"] = meta
            if sig.source:
                sources = dict(bucket.get("sources") or {})
                sources[sig.source] = sources.get(sig.source, 0.0) + sig.target_notional_with_confidence()
                bucket["sources"] = sources

        aggregated: List[StrategySignal] = []
        for (market_id, side), payload in combined.items():
            if payload["notional"] <= 0:
                continue
            avg_leverage = None
            leverages = payload.get("leverage") or []
            if leverages:
                avg_leverage = sum(leverages) / len(leverages)
            stop_losses = payload.get("stop_losses") or []
            take_profits = payload.get("take_profits") or []
            stop_loss = min(stop_losses) if stop_losses else None
            take_profit = max(take_profits) if take_profits else None
            risk_tier = None
            tiers = payload.get("risk_tiers") or set()
            if tiers:
                ordering = {"low": 0, "medium": 1, "high": 2}
                risk_tier = max(tiers, key=lambda tier: ordering.get(tier, 0))
            metadata = dict(payload.get("metadata") or {})
            sources = payload.get("sources") or {}
            if sources:
                metadata["sources"] = {key: float(value) for key, value in sources.items()}
            aggregated.append(
                StrategySignal(
                    market_id=market_id,
                    side=side,
                    confidence=payload["confidence"],
                    target_notional=payload["notional"],
                    price=payload.get("price"),
                    leverage=avg_leverage,
                    reduce_only=payload.get("reduce_only", False),
                    metadata=metadata or None,
                    stop_loss_pct=stop_loss,
                    take_profit_pct=take_profit,
                    risk_tier=risk_tier,
                    source=None,
                )
            )
        return aggregated

    def _compose_order_metadata(
        self,
        *,
        decision: RiskDecision,
        signal: Optional[StrategySignal] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {}
        if signal is not None:
            signal_block: Dict[str, Any] = {
                "confidence": signal.confidence,
                "target_notional": signal.target_notional,
                "reduce_only": signal.reduce_only,
            }
            if signal.price is not None:
                signal_block["price"] = signal.price
            if signal.leverage is not None:
                signal_block["leverage"] = signal.leverage
            if signal.metadata:
                signal_meta = dict(signal.metadata)
                signal_block["metadata"] = signal_meta
                sources = signal_meta.get("sources")
                if sources:
                    payload["strategy_sources"] = {
                        str(name): float(value) for name, value in sources.items()
                    }
            payload["signal"] = signal_block

        risk_block = {
            "trigger_reason": getattr(decision, "trigger_reason", None),
            "reduce_only": getattr(decision, "reduce_only", False),
            "entry_price_reference": getattr(decision, "entry_price_reference", None),
            "exit_price": getattr(decision, "exit_price", None),
            "pnl_pct": getattr(decision, "pnl_pct", None),
            "stop_loss_pct": getattr(decision, "stop_loss_pct", None),
            "take_profit_pct": getattr(decision, "take_profit_pct", None),
            "risk_tier": getattr(decision, "risk_tier", None),
        }
        payload["risk"] = {
            key: value for key, value in risk_block.items() if value is not None or key == "reduce_only"
        }

        if extra:
            payload.update(extra)
        return payload

    @staticmethod
    def _coerce_positive_float(value: Any) -> Optional[float]:
        if value is None:
            return None
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return None
        if numeric <= 0:
            return None
        return numeric

    @staticmethod
    def _quantize_position_units(amount: float, spec: MarketSpec) -> int:
        scale = max(1, int(spec.base_scale or 1))
        lot_size = float(spec.lot_size or 0.0)
        if lot_size <= 0:
            units = int(math.floor(amount * scale + 1e-9))
            return max(1, units)
        lots = math.floor(amount / lot_size)
        if lots <= 0:
            lots = 1
        base_amount = lots * lot_size
        units = int(math.floor(base_amount * scale + 1e-9))
        return max(1, units)

    def _alias_variants(self, label: Union[str, int]) -> Set[str]:
        text = str(label)
        variants: Set[str] = set()
        stripped = text.strip()
        if stripped:
            variants.add(stripped)
            variants.add(stripped.upper())
            variants.add(stripped.lower())
            variants.add(stripped.replace(" ", ""))
            parts = stripped.split()
            if parts:
                variants.add(parts[0])
            lower = stripped.lower()
            if lower.endswith("x"):
                prefix = stripped[:-1]
                while prefix and prefix[-1].isdigit():
                    prefix = prefix[:-1]
                prefix = prefix.strip()
                if prefix:
                    variants.add(prefix)
        else:
            variants.add(text)
        return {variant for variant in variants if variant}

    def _register_meta_aliases(
        self,
        cache: Dict[str, MarketMeta],
        meta: MarketMeta,
        *aliases: Union[str, int, None],
    ) -> None:
        keys: Set[str] = set()
        for alias in aliases:
            if alias is None:
                continue
            keys.update(self._alias_variants(alias))
        keys.update(self._alias_variants(meta.market_id))
        keys.update(self._alias_variants(meta.index))
        symbol = getattr(self.exchange, "_market_index_to_symbol", {}).get(meta.index)
        if symbol:
            keys.update(self._alias_variants(symbol))
        for key in keys:
            cache[key] = meta

    def _resolve_market_index(self, ref: Union[int, str, MarketMeta]) -> Optional[int]:
        if isinstance(ref, MarketMeta):
            return ref.index
        if isinstance(ref, int):
            return ref
        if not isinstance(ref, str):
            return None

        candidates = list(self._alias_variants(ref))
        mapping = getattr(self.exchange, "_market_index_to_symbol", {})

        for candidate in candidates:
            try:
                return int(candidate)
            except (TypeError, ValueError):
                pass
            try:
                meta = self.exchange.market_meta(candidate)
                return meta.index
            except Exception:
                pass

        for idx, symbol in mapping.items():
            if not isinstance(symbol, str):
                continue
            sym_upper = symbol.upper()
            if sym_upper in (c.upper() for c in candidates):
                return idx
        return None

    def _lookup_market_meta(
        self,
        market_id: str,
        cache: Dict[str, MarketMeta],
    ) -> Optional[MarketMeta]:
        if not market_id:
            return None
        meta = cache.get(market_id)
        if meta:
            return meta
        try:
            meta = self.exchange.market_meta(market_id)
        except KeyError:
            meta = None
        if meta:
            self._register_meta_aliases(cache, meta, market_id)
            return meta

        index = self._resolve_market_index(market_id)
        if index is None:
            return None

        for candidate in cache.values():
            if candidate.index == index:
                self._register_meta_aliases(cache, candidate, market_id)
                return candidate

        meta = None
        try:
            meta = self.exchange.market_meta(str(index))
        except KeyError:
            symbol = getattr(self.exchange, "_market_index_to_symbol", {}).get(index)
            if symbol:
                try:
                    meta = self.exchange.market_meta(symbol)
                except KeyError:
                    meta = None
        if meta:
            self._register_meta_aliases(cache, meta, market_id)
        return meta

    def _position_detail(self, market_id: str, position_details: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
        candidates: Set[str] = set()
        candidates.update(self._alias_variants(market_id))
        index = self._resolve_market_index(market_id)
        if index is not None:
            candidates.update(self._alias_variants(index))
            symbol = getattr(self.exchange, "_market_index_to_symbol", {}).get(index)
            if symbol:
                candidates.update(self._alias_variants(symbol))
        for key in candidates:
            detail = position_details.get(key)
            if detail:
                return detail
        return {}

    def _resolve_last_price(
        self,
        *,
        market_id: str,
        entry_data: Dict[str, Any],
        position_details: Dict[str, Dict[str, Any]],
    ) -> Optional[float]:
        detail = self._position_detail(market_id, position_details)

        price_keys = (
            "mark_price",
            "index_price",
            "oracle_price",
            "last_price",
            "mid_price",
            "markPrice",
            "indexPrice",
            "oraclePrice",
            "lastPrice",
        )
        for key in price_keys:
            price = self._coerce_positive_float(detail.get(key))
            if price:
                return price

        metrics = detail.get("metrics")
        if isinstance(metrics, dict):
            for key in price_keys:
                price = self._coerce_positive_float(metrics.get(key))
                if price:
                    return price

        mid_price = entry_data.get("mid_price")
        price = self._coerce_positive_float(mid_price)
        if price:
            return price

        candles = entry_data.get("candles", [])
        if candles:
            try:
                close_value = candles[-1]["close"]
            except (TypeError, ValueError, KeyError, IndexError):
                close_value = None
            price = self._coerce_positive_float(close_value)
            if price:
                return price

        return None

    def _build_exit_orders(
        self,
        decision: RiskDecision,
        spec: MarketSpec,
        meta: MarketMeta,
        signal: StrategySignal,
    ) -> List[PlannedOrder]:
        # Risk-managed exits are handled by evaluate_existing_position and optional scalping brackets.
        return []

    def _is_blacklisted(self, market_ref: Union[str, int, None], index: Optional[int] = None) -> bool:
        """Return True if the market is blacklisted by id, symbol, or index."""
        if index is not None:
            try:
                if int(index) in self._market_blacklist_indices:
                    return True
            except (TypeError, ValueError):
                pass

        if market_ref is None:
            return False

        s = str(market_ref).strip()
        if not s:
            return False

        if s in self._market_blacklist or s.upper() in self._market_blacklist:
            return True

        try:
            n = int(s)
            if n in self._market_blacklist_indices:
                return True
        except (TypeError, ValueError):
            pass

        # Trailing digits heuristic (e.g., "BTC-92" ⇒ 92)
        i = len(s) - 1
        while i >= 0 and s[i].isdigit():
            i -= 1
        if i < len(s) - 1:
            try:
                tail_num = int(s[i + 1 :])
                if tail_num in self._market_blacklist_indices:
                    return True
            except ValueError:
                pass

        try:
            meta = self.exchange.market_meta(s)
        except Exception:
            meta = None

        if meta is not None:
            if str(meta.market_id) in self._market_blacklist or str(meta.market_id).upper() in self._market_blacklist:
                return True
            try:
                if int(meta.index) in self._market_blacklist_indices:
                    return True
            except (TypeError, ValueError):
                pass

            symbol = getattr(self.exchange, "_market_index_to_symbol", {}).get(meta.index)
            if symbol and (symbol in self._market_blacklist or symbol.upper() in self._market_blacklist):
                return True

        return False

    def _is_scalping_signal(self, signal: StrategySignal) -> bool:
        if signal.source == "scalping":
            return True
        metadata = signal.metadata or {}
        sources = metadata.get("sources")
        if isinstance(sources, dict):
            total = 0.0
            scalping_share = 0.0
            for key, value in sources.items():
                try:
                    numeric = float(value)
                except (TypeError, ValueError):
                    continue
                if numeric <= 0:
                    continue
                total += numeric
                if key == "scalping":
                    scalping_share += numeric
            if total > 0 and scalping_share / total >= 0.5:
                return True
        return False

    def _scalping_bracket_thresholds(self, decision: RiskDecision) -> Dict[str, Any]:
        entry_price = max(getattr(decision, "entry_price", 0.0) or 0.0, 1e-12)
        exit_side = OrderSide.SELL if decision.side == OrderSide.BUY else OrderSide.BUY
        data: Dict[str, Any] = {
            "entry_side": decision.side.value,
            "exit_side": exit_side.value,
            "base_amount_int": int(decision.base_amount_int),
        }
        if self._scalping_bracket_tp > 0:
            if decision.side == OrderSide.BUY:
                data["tp_price"] = entry_price * (1 + self._scalping_bracket_tp)
            else:
                data["tp_price"] = entry_price * (1 - self._scalping_bracket_tp)
        if self._scalping_bracket_sl > 0:
            if decision.side == OrderSide.BUY:
                data["sl_price"] = entry_price * (1 - self._scalping_bracket_sl)
            else:
                data["sl_price"] = entry_price * (1 + self._scalping_bracket_sl)
        return data

    def _register_scalping_bracket(
        self,
        market_id: str,
        meta: MarketMeta,
        spec: MarketSpec,
        info: Dict[str, Any],
    ) -> None:
        entry_side = OrderSide(info["entry_side"]) if "entry_side" in info else OrderSide.BUY
        exit_side = OrderSide(info["exit_side"]) if "exit_side" in info else (
            OrderSide.SELL if entry_side == OrderSide.BUY else OrderSide.BUY
        )
        state: Dict[str, Any] = {
            "entry_side": entry_side,
            "exit_side": exit_side,
            "tp_price": float(info["tp_price"]) if "tp_price" in info else None,
            "sl_price": float(info["sl_price"]) if "sl_price" in info else None,
            "base_amount_int": int(info["base_amount_int"]) if "base_amount_int" in info else None,
            "spec": spec,
            "meta": meta,
            "pending": None,
        }
        self._scalping_brackets[meta.index] = state

    def _clear_scalping_bracket(self, market_ref: Union[int, str, MarketMeta]) -> None:
        index = self._resolve_market_index(market_ref)
        if index is None:
            return
        self._scalping_brackets.pop(index, None)

    def _maybe_trigger_scalping_bracket(
        self,
        state: Dict[str, Any],
        current_pos: float,
        last_price: float,
    ) -> Optional[PlannedOrder]:
        if state.get("pending"):
            return None
        entry_side: OrderSide = state["entry_side"]
        exit_side: OrderSide = state["exit_side"]
        tp_price = state.get("tp_price")
        sl_price = state.get("sl_price")
        trigger: Optional[str] = None
        if entry_side == OrderSide.BUY:
            if tp_price is not None and last_price >= tp_price:
                trigger = "tp"
            elif sl_price is not None and last_price <= sl_price:
                trigger = "sl"
        else:
            if tp_price is not None and last_price <= tp_price:
                trigger = "tp"
            elif sl_price is not None and last_price >= sl_price:
                trigger = "sl"
        if trigger is None:
            return None
        spec: MarketSpec = state["spec"]
        meta: MarketMeta = state["meta"]
        available_units = self._quantize_position_units(abs(current_pos), spec)
        stored_units = state.get("base_amount_int")
        try:
            stored_units_int = int(stored_units) if stored_units is not None else None
        except (TypeError, ValueError):
            stored_units_int = None
        if stored_units_int and stored_units_int > 0:
            base_amount_int = min(stored_units_int, available_units)
        else:
            base_amount_int = available_units
        if base_amount_int <= 0:
            return None
        price_int = max(1, int(round(last_price * spec.price_scale)))
        state["pending"] = trigger
        return PlannedOrder(
            market=meta,
            spec=spec,
            side=exit_side,
            base_amount_int=base_amount_int,
            price_int=price_int,
            leverage=1.0,
            reduce_only=True,
            order_type=OrderType.MARKET,
            tif=TimeInForce.IOC,
            metadata={"leg": "scalping_bracket_exit", "trigger": trigger, "scalping_bracket_exit": True},
        )

    def _handle_scalping_bracket_submission(self, order: PlannedOrder, success: bool) -> None:
        metadata = order.metadata or {}
        bracket_info = metadata.get("scalping_bracket")
        if bracket_info and success:
            self._register_scalping_bracket(order.market.market_id, order.market, order.spec, bracket_info)
            return
        if metadata.get("scalping_bracket_exit"):
            if success:
                self._clear_scalping_bracket(order.market)
            else:
                state = self._scalping_brackets.get(order.market.index)
                if state:
                    state["pending"] = None
            return
        if success and order.reduce_only:
            self._clear_scalping_bracket(order.market)

    def _position_size_from_payload(self, payload: Dict[str, Any]) -> float:
        numeric = None
        for key in ("position", "base_position", "size", "quantity", "position_size"):
            value = payload.get(key)
            if value in (None, "", 0, "0", "0.0"):
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            else:
                break
        if numeric is None:
            numeric = 0.0
        sign_value: Optional[float] = None
        sign_field = payload.get("sign")
        if sign_field not in (None, "", 0, "0"):
            try:
                sign_value = float(sign_field)
            except (TypeError, ValueError):
                sign_value = None
        if sign_value is not None and abs(sign_value) > 1e-9:
            return abs(numeric) * (1.0 if sign_value > 0 else -1.0)
        if numeric < 0:
            return numeric
        direction = (
            (payload.get("side") or payload.get("position_side") or payload.get("direction") or "")
            .strip()
            .lower()
        )
        is_long = payload.get("is_long")
        if isinstance(is_long, bool):
            return abs(numeric) if is_long else -abs(numeric)
        if direction in {"short", "sell", "ask", "shortside"}:
            return -abs(numeric)
        if direction in {"long", "buy", "bid", "longside"}:
            return abs(numeric)
        return numeric

    async def _force_flatten_positions(
        self,
        *,
        positions: List[Dict[str, Any]],
        position_details: Dict[str, Dict],
        spec_cache: Dict[int, MarketSpec],
        market_meta_cache: Dict[str, MarketMeta],
        market_data_by_index: Dict[int, Dict[str, Any]],
        exit_markets: Set[int],
    ) -> List[PlannedOrder]:
        orders: List[PlannedOrder] = []
        for payload in positions:
            if not isinstance(payload, dict):
                continue

            current_pos = self._position_size_from_payload(payload)
            if abs(current_pos) < 1e-9:
                continue

            index = payload.get("order_book_index") or payload.get("market_id") or payload.get("market_index")
            symbol = payload.get("symbol")
            market_ref = str(index) if index is not None else (str(symbol) if symbol is not None else "")
            if not market_ref:
                continue

            meta = self._lookup_market_meta(market_ref, market_meta_cache)
            if not meta:
                LOG.debug("force_flatten: unknown market ref %s payload=%s", market_ref, payload)
                continue
            if self._is_blacklisted(meta.market_id, index=meta.index):
                continue
            if meta.index in exit_markets:
                continue

            spec = spec_cache.get(meta.index)
            if spec is None:
                spec = await self.exchange.get_market_spec(meta.index)
                spec_cache[meta.index] = spec

            market_payload = market_data_by_index.setdefault(
                meta.index,
                {"candles": [], "orderbook": {}, "mid_price": None},
            )
            orderbook = market_payload.get("orderbook")
            if not isinstance(orderbook, dict) or not (orderbook.get("bids") or orderbook.get("asks")):
                try:
                    orderbook = await self.exchange.fetch_orderbook(market_index=meta.index, depth=5)
                except Exception as exc:  # noqa: BLE001
                    LOG.warning("force_flatten: failed to refresh orderbook for %s (%s): %s", meta.market_id, meta.index, exc)
                    orderbook = {}
                market_payload["orderbook"] = orderbook
                bids = orderbook.get("bids") or []
                asks = orderbook.get("asks") or []
                try:
                    top_bid = float(bids[0][0]) if bids else None
                except (TypeError, ValueError, IndexError):
                    top_bid = None
                try:
                    top_ask = float(asks[0][0]) if asks else None
                except (TypeError, ValueError, IndexError):
                    top_ask = None
                if top_bid and top_ask and top_bid > 0 and top_ask > 0:
                    market_payload["mid_price"] = (top_bid + top_ask) / 2.0

            base_units = self._extract_position_units(payload, spec, current_pos)
            if base_units <= 0:
                LOG.debug("force_flatten: zero base amount market=%s current_pos=%s payload=%s", meta.market_id, current_pos, payload)
                exit_markets.add(meta.index)
                continue

            side = OrderSide.SELL if current_pos > 0 else OrderSide.BUY
            exit_price = self._resolve_force_exit_price(
                side=side,
                spec=spec,
                market_ref=market_ref,
                market_payload=market_payload,
                position_details=position_details,
                payload=payload,
            )

            tick = float(getattr(spec, "tick_size", 0.0) or 0.0)
            offset = max(tick, abs(exit_price) * 0.001) if tick > 0 else abs(exit_price) * 0.001
            if offset <= 0:
                offset = abs(exit_price) * 0.001 if exit_price > 0 else 1e-6
            if side == OrderSide.SELL:
                exit_price = max(1e-12, exit_price - offset)
            else:
                exit_price = exit_price + offset

            price_int = max(1, int(round(exit_price * spec.price_scale)))
            orders.append(
                PlannedOrder(
                    market=meta,
                    spec=spec,
                    side=side,
                    base_amount_int=base_units,
                    price_int=price_int,
                    leverage=1.0,
                    reduce_only=True,
                    order_type=OrderType.MARKET,
                    tif=TimeInForce.IOC,
                    metadata={"leg": "force_flatten", "force_flatten": True},
                )
            )
            LOG.info(
                "force_flatten scheduled market=%s side=%s size_int=%s price=%.6f",
                meta.market_id,
                side,
                base_units,
                exit_price,
            )
            exit_markets.add(meta.index)

        return orders

    def _resolve_force_exit_price(
        self,
        *,
        side: OrderSide,
        spec: MarketSpec,
        market_ref: str,
        market_payload: Dict[str, Any],
        position_details: Dict[str, Dict[str, Any]],
        payload: Dict[str, Any],
    ) -> float:
        orderbook = market_payload.get("orderbook") if isinstance(market_payload, dict) else {}
        bids = orderbook.get("bids") if isinstance(orderbook, dict) else None
        asks = orderbook.get("asks") if isinstance(orderbook, dict) else None
        price: Optional[float] = None
        if side == OrderSide.SELL and bids:
            try:
                price = float(bids[0][0])
            except (TypeError, ValueError, IndexError):
                price = None
        elif side == OrderSide.BUY and asks:
            try:
                price = float(asks[0][0])
            except (TypeError, ValueError, IndexError):
                price = None
        if price and price > 0:
            return price

        candidate_keys = ("avg_entry_price", "entry_price", "break_even_price", "last_price")
        for key in candidate_keys:
            value = payload.get(key)
            if value in (None, "", 0, "0"):
                continue
            try:
                price = float(value)
            except (TypeError, ValueError):
                continue
            if price > 0:
                return price

        detail = self._position_detail(market_ref, position_details)
        price = self._coerce_positive_float(detail.get("mark_price"))
        if price:
            return price

        price = self._coerce_positive_float(market_payload.get("mid_price"))
        if price:
            return price

        tick = float(getattr(spec, "tick_size", 0.0) or 0.0)
        if tick > 0:
            return tick
        return 1.0

    def _extract_position_units(
        self,
        payload: Dict[str, Any],
        spec: MarketSpec,
        current_pos: float,
    ) -> int:
        direct_fields = (
            "base_amount_int",
            "position_size_int",
            "quantity_int",
            "signed_base_amount_int",
        )
        for field in direct_fields:
            value = payload.get(field)
            if value in (None, "", 0, "0"):
                continue
            try:
                return max(1, abs(int(value)))
            except (TypeError, ValueError):
                continue

        decimal_fields = (
            "position",
            "base_position",
            "size",
            "quantity",
            "signed_position",
        )
        scale = int(getattr(spec, "base_scale", 1) or 1)
        for field in decimal_fields:
            value = payload.get(field)
            if value in (None, "", 0, "0"):
                continue
            try:
                amount = abs(float(value))
            except (TypeError, ValueError):
                continue
            units = int(math.floor(amount * scale + 1e-9))
            if units > 0:
                return units

        amount = abs(current_pos)
        units = int(math.floor(amount * scale + 1e-9))
        return max(1, units)

    def _map_positions(self, positions: List[Dict[str, Any]]) -> Tuple[Dict[str, float], Dict[str, Dict[str, Any]]]:
        sizes: Dict[str, float] = {}
        details: Dict[str, Dict[str, Any]] = {}
        for pos in positions:
            if not isinstance(pos, dict):
                continue
            index = pos.get("order_book_index") or pos.get("market_id") or pos.get("market_index")
            symbol_raw: Optional[str] = None
            if index is not None:
                try:
                    symbol_raw = self.exchange._market_index_to_symbol.get(int(index))  # type: ignore[attr-defined]
                except (TypeError, ValueError):
                    symbol_raw = None
            if not symbol_raw:
                symbol_raw = pos.get("symbol") or None
            primary_key = None
            if symbol_raw:
                primary_key = str(symbol_raw).split()[0]
            if not primary_key and index is not None:
                primary_key = str(index)
            if not primary_key and symbol_raw:
                primary_key = str(symbol_raw)
            if not primary_key:
                continue
            value = self._position_size_from_payload(pos)
            sizes[primary_key] = value
            details[primary_key] = pos
            if symbol_raw:
                symbol_key = str(symbol_raw)
                details[symbol_key] = pos
            base_symbol = primary_key.split()[0] if primary_key else ""
            if base_symbol:
                details[base_symbol] = pos
            if index is not None:
                idx_str = str(index)
                details[idx_str] = pos
        return sizes, details
