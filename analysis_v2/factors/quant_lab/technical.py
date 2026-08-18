"""Quant Lab: technical factors (rsi, macd) — wide panel math."""

from __future__ import annotations

import pandas as pd


def rsi(close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    delta = close.diff()
    up = delta.where(delta > 0, 0).rolling(n).mean()
    down = (-delta.where(delta < 0, 0)).rolling(n).mean()
    rs = up / down.replace(0, None)
    return 100 - 100 / (1 + rs)


def rsi_deviation(close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    r = rsi(close, n)
    return -(r - 50)


def macd_hist(
    close: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    ef = close.ewm(span=fast, adjust=False).mean()
    es = close.ewm(span=slow, adjust=False).mean()
    macd = ef - es
    sig = macd.ewm(span=signal, adjust=False).mean()
    return macd - sig
