"""Quant Lab: momentum and reversal factors — wide panel math."""

from __future__ import annotations

import pandas as pd


def momentum(close: pd.DataFrame, n: int) -> pd.DataFrame:
    return close.pct_change(n, fill_method=None)


def reversal(close: pd.DataFrame, n: int) -> pd.DataFrame:
    return -close.pct_change(n, fill_method=None)


def price_10d_momentum(close: pd.DataFrame) -> pd.DataFrame:
    return close.pct_change(10, fill_method=None)


def price_10d_reversal(close: pd.DataFrame) -> pd.DataFrame:
    return -close.pct_change(10, fill_method=None)


def long_term_reversal(close: pd.DataFrame, n: int = 504) -> pd.DataFrame:
    return -close.pct_change(n, fill_method=None)
