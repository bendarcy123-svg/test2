# lighterbot/exchange/api_shim.py
# Minimal exchange dataclasses/enums used by the engine.
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    LIMIT = "limit"
    MARKET = "market"
    STOP = "stop"


class TimeInForce(str, Enum):
    GTC = "gtc"
    IOC = "ioc"
    FOK = "fok"


@dataclass(frozen=True)
class MarketMeta:
    index: int
    market_id: str
    leverage_supported: bool = True


@dataclass(frozen=True)
class MarketSpec:
    index: int
    market_id: str
    base_scale: int = 4
    price_scale: int = 2
    tick_size: float = 0.01
    lot_size: float = 0.0  # 0 => treat as 1 unit min in engine helpers
