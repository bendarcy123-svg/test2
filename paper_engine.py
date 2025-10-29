from dataclasses import dataclass
from typing import Dict

@dataclass
class Position:
    side: int
    entry: float
    size: float
    stop: float
    take: float

class Portfolio:
    def __init__(self, equity: float, cash: float):
        self.equity = float(equity)
        self.cash = float(cash)
        self.positions: Dict[int, Position] = {}

    def open(self, key: int, side: int, entry: float, size: float, stop: float, take: float):
        if key in self.positions: return
        self.positions[key] = Position(side, entry, size, stop, take)

    def close(self, key: int, px: float):
        if key not in self.positions: return
        p = self.positions.pop(key)
        pnl = (px - p.entry) * (1 if p.side>0 else -1) * (p.size / max(p.entry,1e-12))
        self.cash += pnl

    def close_if_hit(self, key: int, px: float):
        if key not in self.positions: return
        p = self.positions[key]
        hit_stop = (px <= p.stop and p.side>0) or (px >= p.stop and p.side<0)
        hit_take = (px >= p.take and p.side>0) or (px <= p.take and p.side<0)
        if hit_stop or hit_take:
            self.close(key, px)

    def mark_to_market(self, prices: Dict[int, float]) -> float:
        eq = self.cash
        for k,p in self.positions.items():
            px = prices.get(k, p.entry)
            eq += (px - p.entry) * (1 if p.side>0 else -1) * (p.size / max(p.entry,1e-12))
        return eq

def size_from_equity(equity: float, px: float, frac: float) -> float:
    frac = max(0.0, min(1.0, frac))
    budget = equity * frac
    return max(0.0, budget)
