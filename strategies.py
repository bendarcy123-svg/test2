import numpy as np
import pandas as pd
from dataclasses import dataclass

@dataclass
class Signal:
    side: int        # +1 long, -1 short, 0 none
    strength: float  # 0..1
    stop: float
    take: float
    reason: str

def _ema(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(span=n, adjust=False).mean()

def _rsi(x: pd.Series, n: int = 14) -> pd.Series:
    d = x.diff()
    up = d.clip(lower=0.0); dn = -d.clip(upper=0.0)
    rs = up.ewm(alpha=1/n, adjust=False).mean() / (dn.ewm(alpha=1/n, adjust=False).mean() + 1e-12)
    return 100 - (100 / (1 + rs))

def _atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    h, l, c = df["high"], df["low"], df["close"]
    tr = pd.concat([(h-l), (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False).mean()

def _norm(v, lo, hi):
    if hi <= lo: return 0.0
    return float(np.clip((v - lo) / (hi - lo), 0.0, 1.0))

def _mk(side: int, s: float, px: float, atr: float, k_stop: float, k_take: float, reason: str) -> Signal:
    if side > 0:
        stop = px - max(1e-9, k_stop*atr); take = px + max(1e-9, k_take*atr)
    else:
        stop = px + max(1e-9, k_stop*atr); take = px - max(1e-9, k_take*atr)
    return Signal(side, float(np.clip(s,0,1)), float(stop), float(take), reason)

def strat_micro_breakout(df: pd.DataFrame) -> Signal:
    c = df["close"]; px = c.iloc[-1]; atr = _atr(df,14).iloc[-1]
    hi20 = df["high"].rolling(20).max().iloc[-2]
    lo20 = df["low"].rolling(20).min().iloc[-2]
    rng = max(1e-9, hi20 - lo20)
    e8, e21 = _ema(c,8).iloc[-1], _ema(c,21).iloc[-1]
    if px > hi20 and e8 >= e21:
        s = 0.4 + 0.6*_norm(px-hi20, 0, rng)
        return _mk(+1, s, px, atr, 0.8, 1.2, "micro_breakout_up")
    if px < lo20 and e8 <= e21:
        s = 0.4 + 0.6*_norm(lo20-px, 0, rng)
        return _mk(-1, s, px, atr, 0.8, 1.2, "micro_breakout_down")
    return Signal(0,0,px,px,"none")

def strat_ema_cross_scalp(df: pd.DataFrame) -> Signal:
    c = df["close"]; px = c.iloc[-1]; atr = _atr(df,14).iloc[-1]
    e3, e8, e21 = _ema(c,3), _ema(c,8), _ema(c,21)
    slope = (e3.iloc[-1]-e3.iloc[-3]) / max(1e-9, e3.iloc[-3])
    if e3.iloc[-1] > e8.iloc[-1] > e21.iloc[-1] and slope > 0:
        return _mk(+1, 0.4+0.6*_norm(slope,0,0.01), px, atr, 0.6, 0.9, "ema_scalp_up")
    if e3.iloc[-1] < e8.iloc[-1] < e21.iloc[-1] and slope < 0:
        return _mk(-1, 0.4+0.6*_norm(-slope,0,0.01), px, atr, 0.6, 0.9, "ema_scalp_down")
    return Signal(0,0,px,px,"none")

def strat_rsi_reversion(df: pd.DataFrame) -> Signal:
    c = df["close"]; px = c.iloc[-1]; atr = _atr(df,14).iloc[-1]; r = _rsi(c,3).iloc[-1]
    if r <= 10: return _mk(+1, 0.3+0.5*_norm(10-r,0,10), px, atr, 0.7, 0.9, "rsi3_reversion_up")
    if r >= 90: return _mk(-1, 0.3+0.5*_norm(r-90,0,10), px, atr, 0.7, 0.9, "rsi3_reversion_down")
    return Signal(0,0,px,px,"none")

def strat_vwap_bounce(df: pd.DataFrame) -> Signal:
    c, v = df["close"], df["volume"].replace(0, np.nan).ffill().fillna(1.0)
    px = c.iloc[-1]; atr = _atr(df,14).iloc[-1]
    w = min(len(df), 300)
    vwap = (c.mul(v)).rolling(w).sum().div(v.rolling(w).sum().add(1e-9)).iloc[-1]
    d = px - vwap
    if d > 0: return _mk(-1, 0.4+0.6*_norm(d,0,0.25*atr), px, atr, 0.8, 1.0, "vwap_fade_down")
    else:     return _mk(+1, 0.4+0.6*_norm(-d,0,0.25*atr), px, atr, 0.8, 1.0, "vwap_fade_up")

def best_trade(df_1m: pd.DataFrame, df_5m: pd.DataFrame = None) -> Signal:
    cands = [strat_micro_breakout(df_1m), strat_ema_cross_scalp(df_1m),
             strat_rsi_reversion(df_1m), strat_vwap_bounce(df_1m)]
    best = max(cands, key=lambda s: s.strength)
    if best.side == 0 or df_5m is None or len(df_5m) < 50: return best
    e8_5 = _ema(df_5m["close"],8).iloc[-1]; e21_5 = _ema(df_5m["close"],21).iloc[-1]
    if best.side < 0 and e8_5 > e21_5 and best.strength < 0.7: return Signal(0,0,best.stop,best.take,"mtf_veto_uptrend")
    if best.side > 0 and e8_5 < e21_5 and best.strength < 0.7: return Signal(0,0,best.stop,best.take,"mtf_veto_downtrend")
    return best
