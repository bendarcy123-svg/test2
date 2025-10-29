import numpy as np
import pandas as pd

def ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()

def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def zscore(series: pd.Series, lookback: int = 20) -> pd.Series:
    mu = series.rolling(lookback).mean()
    sd = series.rolling(lookback).std(ddof=0)
    return (series - mu) / (sd.replace(0, np.nan))

def vwap(high: pd.Series, low: pd.Series, close: pd.Series, vol: pd.Series) -> pd.Series:
    typical = (high + low + close) / 3.0
    cum_pv = (typical * vol).cumsum()
    cum_v = vol.cumsum().replace(0, np.nan)
    return cum_pv / cum_v

def returns(close: pd.Series, period: int = 1) -> pd.Series:
    return close.pct_change(periods=period).fillna(0.0)
