"""Quant Lab: volatility factors — wide panel math."""

from __future__ import annotations

import pandas as pd


def volatility(close: pd.DataFrame, n: int) -> pd.DataFrame:
    r = close.pct_change(fill_method=None)
    return r.rolling(n).std()


def volatility_inv(close: pd.DataFrame, n: int) -> pd.DataFrame:
    return -volatility(close, n)


def volume_amplitude(
    close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, n: int = 20
) -> pd.DataFrame:
    a = (high - low) / close
    return a.rolling(n).std()


def amihud_illiquidity(
    close: pd.DataFrame, amount: pd.DataFrame, n: int = 20
) -> pd.DataFrame:
    r = close.pct_change(fill_method=None)
    s = amount.replace(0, None)
    d = (r.abs() / s) * 1e9
    return d.rolling(n).mean()


def amount_std(amount: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    return amount.pct_change().rolling(n).std()


def vol_exchange_ratio(amount: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    return amount.rolling(n).std() / amount.rolling(n).mean()
