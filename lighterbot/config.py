# lighterbot/config.py
from __future__ import annotations
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


def _env(key: str, default: Optional[str] = None) -> Optional[str]:
    v = os.getenv(key)
    return v if v is not None and v != "" else default


def _env_float(key: str, default: float) -> float:
    try:
        return float(_env(key, None))
    except (TypeError, ValueError):
        return float(default)


def _env_int(key: str, default: int) -> int:
    try:
        return int(_env(key, None))
    except (TypeError, ValueError):
        return int(default)


def _env_bool(key: str, default: bool) -> bool:
    v = _env(key, None)
    if v is None:
        return bool(default)
    return str(v).strip().lower() in {"1", "true", "yes", "on"}


def _env_json(key: str, default: Any) -> Any:
    raw = _env(key, None)
    if raw is None:
        return default
    try:
        return json.loads(raw)
    except Exception:
        return default


def _env_list(key: str, default: List[str]) -> List[str]:
    raw = _env(key, None)
    if raw is None:
        return list(default)
    parts = [p.strip() for p in raw.split(",") if p.strip() != ""]
    return parts or list(default)


@dataclass
class StrategyConfig:
    name: str
    weight: float = 1.0
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RiskConfig:
    margin_per_trade_usd: float = 200.0
    use_max_leverage: bool = True
    min_trade_notional: float = 0.0
    max_trade_notional: float = 0.0


@dataclass
class BotConfig:
    base_url: str
    account_index: int
    api_key_index: int
    api_key_private_key: str

    # polling + universe
    poll_interval: float = 0.5
    scan_market_batch_size: int = 20
    watch_markets: List[str] = field(default_factory=list)
    market_blacklist: List[str] = field(default_factory=list)

    # candles + orders
    candle_resolution: str = "1m"
    order_type: str = "MARKET"
    time_in_force: str = "IOC"

    # execution
    rest_min_interval: float = 0.25
    order_submit_min_interval: float = 0.10
    execution_max_concurrency: int = 24

    # optional features
    performance_log_interval_sec: float = 300.0
    force_flatten_interval_sec: float = 0.0

    # strategies
    strategies: List[StrategyConfig] = field(default_factory=list)

    # risk
    risk: RiskConfig = field(default_factory=RiskConfig)

    # scalping bracket (optional)
    scalping_bracket_enabled: bool = False
    scalping_bracket_tp_pct: float = 0.0
    scalping_bracket_sl_pct: float = 0.0

    # overrides
    max_leverage_overrides: Dict[int, float] = field(default_factory=dict)


def load_config() -> BotConfig:
    # core creds
    base_url = _env("LIGHTER_REST_URL", "https://mainnet.zklighter.elliot.ai")
    account_index = _env_int("ACCOUNT_INDEX", 0)
    api_key_index = _env_int("API_KEY_INDEX", 0)
    api_key_private_key = _env("API_KEY_PRIVATE_KEY", "") or ""

    cfg = BotConfig(
        base_url=base_url,
        account_index=account_index,
        api_key_index=api_key_index,
        api_key_private_key=api_key_private_key,
    )

    # polling + universe
    cfg.poll_interval = _env_float("SCAN_INTERVAL_SEC", 0.50)
    cfg.scan_market_batch_size = _env_int("SCAN_MARKET_BATCH_SIZE", 20)
    cfg.watch_markets = _env_list("WATCH_MARKETS", [])
    cfg.market_blacklist = _env_list("MARKET_BLACKLIST", [])

    # candles + orders
    cfg.candle_resolution = _env("CANDLE_RESOLUTION", "1m") or "1m"
    cfg.order_type = _env("ORDER_TYPE", "MARKET") or "MARKET"
    cfg.time_in_force = _env("TIME_IN_FORCE", "IOC") or "IOC"

    # execution
    cfg.rest_min_interval = _env_float("REST_MIN_INTERVAL_SEC", 0.25)
    cfg.order_submit_min_interval = _env_float("ORDER_SUBMIT_MIN_INTERVAL_SEC", 0.10)
    cfg.execution_max_concurrency = _env_int("EXECUTION_MAX_CONCURRENCY", 24)

    # optional features
    cfg.performance_log_interval_sec = _env_float("PERF_LOG_INTERVAL_SEC", 300.0)
    cfg.force_flatten_interval_sec = _env_float("FORCE_FLATTEN_INTERVAL_SEC", 0.0)

    # risk
    cfg.risk = RiskConfig(
        margin_per_trade_usd=_env_float("RISK_MARGIN_PER_TRADE_USD", 200.0),
        use_max_leverage=_env_bool("RISK_USE_MAX_LEVERAGE", True),
        min_trade_notional=_env_float("RISK_MIN_TRADE_NOTIONAL", 0.0),
        max_trade_notional=_env_float("RISK_MAX_TRADE_NOTIONAL", 0.0),
    )

    # scalping bracket
    cfg.scalping_bracket_enabled = _env_bool("SCALPING_BRACKET_ENABLED", False)
    cfg.scalping_bracket_tp_pct = _env_float("SCALPING_BRACKET_TP_PCT", 0.0)
    cfg.scalping_bracket_sl_pct = _env_float("SCALPING_BRACKET_SL_PCT", 0.0)

    # overrides
    cfg.max_leverage_overrides = _env_json("MAX_LEVERAGE_OVERRIDES", {})

    # strategies
    names = _env_list("STRATEGIES", [])
    weights = _env_json("STRATEGY_WEIGHTS", {})
    params = _env_json("STRATEGY_PARAMS", {})
    cfg.strategies = [
        StrategyConfig(name=n, weight=float(weights.get(n, 1.0)), params=dict(params.get(n, {})))
        for n in names
        if n
    ]
    return cfg
