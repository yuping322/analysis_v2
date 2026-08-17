"""Quant Lab: trend factors (MA, EMA, bbic) — wide panel math."""

from __future__ import annotations

import pandas as pd


def ma_signal(close: pd.DataFrame, n: int) -> pd.DataFrame:
    ma = close.rolling(n).mean()
    return close / ma - 1


def ema_trend(close: pd.DataFrame, n: int = 120) -> pd.DataFrame:
    ema = close.ewm(span=n, adjust=False).mean()
    return (close > ema).astype(float) * 2 - 1


def bbic(close: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    ma = close.rolling(n).mean()
    sd = close.rolling(n).std()
    return (close - ma) / (2 * sd.replace(0, None))
