from __future__ import annotations
from dataclasses import dataclass
from enum import Enum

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
    market_id: str
    index: int
    leverage_supported: bool = True

@dataclass(frozen=True)
class MarketSpec:
    price_scale: int = 0
    base_scale: int = 0
    tick_size: float = 0.0
    lot_size: float = 0.0
