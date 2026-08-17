"""Quant Lab: money flow / turnover / imbalance factors — wide panel math."""

from __future__ import annotations

import pandas as pd


def turnover(turn: pd.DataFrame, n: int) -> pd.DataFrame:
    return turn.rolling(n).mean()


def turnover_inv(turn: pd.DataFrame, n: int) -> pd.DataFrame:
    return -turn.rolling(n).mean()


def baker_wurgler_proxy(turn: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    return -turn.rolling(n).mean()


def order_imbalance_proxy(
    open_: pd.DataFrame, close: pd.DataFrame, n: int = 10
) -> pd.DataFrame:
    denom = (close + open_).replace(0, None)
    daily = (close - open_) / denom
    return daily.rolling(n).mean()


def price_volume_corr(
    close: pd.DataFrame, amount: pd.DataFrame, n: int = 20
) -> pd.DataFrame:
    corr = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    for c in close.columns:
        corr[c] = close[c].rolling(n).corr(amount[c])
    return -corr
