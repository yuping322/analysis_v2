"""Performance metrics — sharpe, max drawdown, calmar, etc.

Single source of truth for portfolio/factor performance metric computations.
All evaluation/ modules should import from here instead of computing inline.

Distinction from ic_core.py:
  - ic_core.py: cross-sectional IC, IC statistics, IC decay/half-life
  - metrics.py: time-series performance metrics (sharpe, maxdd, calmar, vol)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def annualized_return(returns: pd.Series, periods: int = 252) -> float:
    """Arithmetic annualized return (mean_return * periods).

    Args:
        returns: Daily return series.
        periods: Number of periods per year (252 for daily).

    Returns:
        Annualized return as a float.
    """
    valid = returns.dropna()
    if len(valid) < 2:
        return 0.0
    return float(valid.mean() * periods)


def annualized_vol(returns: pd.Series, periods: int = 252) -> float:
    """Annualized volatility (std * sqrt(periods)).

    Uses ddof=0 (population std) to match legacy evaluation implementations.

    Args:
        returns: Daily return series.
        periods: Number of periods per year (252 for daily).

    Returns:
        Annualized volatility as a float.
    """
    valid = returns.dropna()
    if len(valid) < 2:
        return 0.0
    return float(np.std(valid.to_numpy()) * np.sqrt(periods))


def sharpe_ratio(
    returns: pd.Series,
    periods: int = 252,
    rf: float = 0.0,
) -> float:
    """Sharpe ratio = (mean_return - rf) / std * sqrt(periods).

    Uses the arithmetic Sharpe ratio (matching existing evaluation code behavior).
    Uses ddof=0 (population std) to match legacy evaluation implementations.

    Args:
        returns: Daily return series.
        periods: Number of periods per year (252 for daily).
        rf: Annual risk-free rate (default 0.0).

    Returns:
        Sharpe ratio as a float.
    """
    valid = returns.dropna()
    if len(valid) < 2:
        return 0.0
    arr = valid.to_numpy()
    daily_rf = rf / periods
    excess_arr = arr - daily_rf
    mean_r = float(np.mean(excess_arr))
    std_r = float(np.std(excess_arr))
    if std_r < 1e-15:
        return 0.0
    return mean_r / std_r * np.sqrt(periods)


def max_drawdown(
    returns: pd.Series,
    method: str = "geometric",
) -> float:
    """Maximum drawdown (negative value, e.g. -0.15 for 15% drawdown).

    Args:
        returns: Daily return series.
        method: 'geometric' (wealth-based, standard) or 'arithmetic' (return-based).
            Use 'arithmetic' to match enhanced_metrics.py legacy behavior.

    Returns:
        Maximum drawdown as a negative float.
    """
    valid = returns.dropna()
    if len(valid) < 2:
        return 0.0

    if method == "arithmetic":
        cum = valid.cumsum()
        peak = cum.cummax()
        return float((cum - peak).min())
    # geometric (default)
    cum = (1 + valid).cumprod()
    peak = cum.cummax()
    return float((cum / peak - 1).min())


def calmar_ratio(
    returns: pd.Series,
    periods: int = 252,
) -> float:
    """Calmar ratio = annualized_return / |max_drawdown|.

    Args:
        returns: Daily return series.
        periods: Number of periods per year (252 for daily).

    Returns:
        Calmar ratio as a float.
    """
    valid = returns.dropna()
    if len(valid) < 2:
        return 0.0
    ann_ret = annualized_return(valid, periods)
    mdd = max_drawdown(valid)
    if abs(mdd) < 1e-15:
        return 0.0
    return ann_ret / abs(mdd)
