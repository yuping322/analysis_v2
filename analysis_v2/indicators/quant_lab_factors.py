"""Quant Lab factor primitives — pure functions on wide DataFrames (date x symbol)."""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "amihud_illiquidity",
    "amount_std",
    "baker_wurgler_proxy",
    "bbic",
    "ema_trend",
    "long_term_reversal",
    "ma_signal",
    "macd_hist",
    "momentum",
    "order_imbalance_proxy",
    "price_10d_momentum",
    "price_10d_reversal",
    "price_volume_corr",
    "process_factor",
    "reversal",
    "rsi",
    "rsi_deviation",
    "standardize",
    "turnover",
    "turnover_inv",
    "vol_exchange_ratio",
    "volatility",
    "volatility_inv",
    "volume_amplitude",
    "winsorize",
]


def momentum(close: pd.DataFrame, n: int) -> pd.DataFrame:
    return close.pct_change(n, fill_method=None)


def reversal(close: pd.DataFrame, n: int) -> pd.DataFrame:
    return -close.pct_change(n, fill_method=None)


def ma_signal(close: pd.DataFrame, n: int) -> pd.DataFrame:
    ma = close.rolling(n).mean()
    return close / ma - 1


def volatility(close: pd.DataFrame, n: int) -> pd.DataFrame:
    ret = close.pct_change(fill_method=None)
    return ret.rolling(n).std()


def volatility_inv(close: pd.DataFrame, n: int) -> pd.DataFrame:
    return -volatility(close, n)


def turnover(turn: pd.DataFrame, n: int) -> pd.DataFrame:
    return turn.rolling(n).mean()


def turnover_inv(turn: pd.DataFrame, n: int) -> pd.DataFrame:
    return -turnover(turn, n)


def rsi(close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    delta = close.diff()
    up = delta.where(delta > 0, 0).rolling(n).mean()
    down = (-delta.where(delta < 0, 0)).rolling(n).mean()
    rs = up / down.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def macd_hist(
    close: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9
) -> pd.DataFrame:
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    sig = macd.ewm(span=signal, adjust=False).mean()
    return macd - sig


def volume_amplitude(
    close: pd.DataFrame, high: pd.DataFrame, low: pd.DataFrame, n: int = 20
) -> pd.DataFrame:
    amp = (high - low) / close
    return amp.rolling(n).std()


def amihud_illiquidity(
    close: pd.DataFrame, amount: pd.DataFrame, n: int = 20
) -> pd.DataFrame:
    ret = close.pct_change(fill_method=None)
    safe_amt = amount.replace(0, np.nan)
    daily = (ret.abs() / safe_amt) * 1e9
    return daily.rolling(n).mean()


def amount_std(amount: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    return amount.pct_change().rolling(n).std()


def vol_exchange_ratio(amount: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    return amount.rolling(n).std() / amount.rolling(n).mean()


def ema_trend(close: pd.DataFrame, n: int = 120) -> pd.DataFrame:
    ema = close.ewm(span=n, adjust=False).mean()
    return (close > ema).astype(float) * 2 - 1


def bbic(close: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    ma = close.rolling(n).mean()
    sd = close.rolling(n).std()
    return (close - ma) / (2 * sd.replace(0, np.nan))


def baker_wurgler_proxy(turn: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    return -turn.rolling(n).mean()


def long_term_reversal(close: pd.DataFrame, n: int = 504) -> pd.DataFrame:
    return -close.pct_change(n, fill_method=None)


def price_10d_momentum(close: pd.DataFrame) -> pd.DataFrame:
    return close.pct_change(10, fill_method=None)


def price_10d_reversal(close: pd.DataFrame) -> pd.DataFrame:
    return -close.pct_change(10, fill_method=None)


def order_imbalance_proxy(
    open_: pd.DataFrame, close: pd.DataFrame, n: int = 10
) -> pd.DataFrame:
    denom = (close + open_).replace(0, np.nan)
    daily = (close - open_) / denom
    return daily.rolling(n).mean()


def price_volume_corr(
    close: pd.DataFrame, amount: pd.DataFrame, n: int = 20
) -> pd.DataFrame:
    corr = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)
    for c in close.columns:
        corr[c] = close[c].rolling(n).corr(amount[c])
    return -corr


def rsi_deviation(close: pd.DataFrame, n: int = 14) -> pd.DataFrame:
    r = rsi(close, n)
    return -(r - 50)


def standardize(factor: pd.DataFrame) -> pd.DataFrame:
    return factor.sub(factor.mean(axis=1), axis=0).div(
        factor.std(axis=1).replace(0, np.nan), axis=0
    )


def winsorize(factor: pd.DataFrame, q: float = 0.01) -> pd.DataFrame:
    lower = factor.quantile(q, axis=1)
    upper = factor.quantile(1 - q, axis=1)
    return factor.clip(lower=lower, upper=upper, axis=0)


def process_factor(factor: pd.DataFrame) -> pd.DataFrame:
    return winsorize(standardize(factor))
