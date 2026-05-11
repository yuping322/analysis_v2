"""Test data fixtures for integration modules.

Provides sample OHLCV data, factor panels, and market data for testing
backtesting, mining, generation, portfolio, and strategy modules.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def sample_ohlcv_data(
    n_stocks: int = 5,
    n_days: int = 252,
    start_date: str = "2024-01-01",
    seed: int = 42,
) -> pd.DataFrame:
    """Generate sample multi-index OHLCV data.

    Returns a MultiIndex (date, symbol) DataFrame with OHLCV columns.
    """
    rng = np.random.default_rng(seed)
    symbols = [f"S{i:04d}" for i in range(n_stocks)]
    dates = pd.bdate_range(start_date, periods=n_days)

    records: list[dict[str, Any]] = []
    for sym in symbols:
        price = 100.0
        for d in dates:
            ret = rng.normal(0.001, 0.02)
            close = price * (1 + ret)
            high = close * (1 + abs(rng.normal(0, 0.01)))
            low = close * (1 - abs(rng.normal(0, 0.01)))
            open_ = low + rng.uniform(0, 1) * (high - low)
            volume = rng.integers(100000, 10000000)
            records.append(
                {
                    "date": d,
                    "symbol": sym,
                    "open": round(open_, 2),
                    "high": round(high, 2),
                    "low": round(low, 2),
                    "close": round(close, 2),
                    "volume": volume,
                    "returns": ret,
                }
            )
            price = close

    df = pd.DataFrame(records)
    df = df.set_index(["date", "symbol"])
    return df


def sample_factor_panel(
    n_stocks: int = 5,
    n_days: int = 252,
    n_factors: int = 3,
    start_date: str = "2024-01-01",
    seed: int = 123,
) -> dict[str, pd.DataFrame]:
    """Generate a dict of factor DataFrames (index=date, columns=symbols)."""
    rng = np.random.default_rng(seed)
    symbols = [f"S{i:04d}" for i in range(n_stocks)]
    dates = pd.bdate_range(start_date, periods=n_days)

    panels: dict[str, pd.DataFrame] = {}
    for f_idx in range(n_factors):
        data = rng.normal(0, 1, size=(n_days, n_stocks))
        df = pd.DataFrame(data, index=dates, columns=symbols)
        panels[f"factor_{f_idx}"] = df

    return panels


def sample_returns_panel(
    n_stocks: int = 5,
    n_days: int = 252,
    start_date: str = "2024-01-01",
    seed: int = 456,
) -> pd.DataFrame:
    """Generate returns panel (index=date, columns=symbols)."""
    rng = np.random.default_rng(seed)
    symbols = [f"S{i:04d}" for i in range(n_stocks)]
    dates = pd.bdate_range(start_date, periods=n_days)

    data = rng.normal(0.001, 0.02, size=(n_days, n_stocks))
    df = pd.DataFrame(data, index=dates, columns=symbols)
    return df


def sample_industry_map(n_stocks: int = 5) -> dict[str, str]:
    """Generate a stock-to-industry mapping."""
    industries = ["Tech", "Finance", "Health", "Energy", "Consumer"]
    symbols = [f"S{i:04d}" for i in range(n_stocks)]
    return {sym: industries[i % len(industries)] for i, sym in enumerate(symbols)}


def sample_market_caps(n_stocks: int = 5, seed: int = 789) -> pd.Series:
    """Generate sample market cap data."""
    rng = np.random.default_rng(seed)
    symbols = [f"S{i:04d}" for i in range(n_stocks)]
    caps = rng.uniform(1e8, 1e11, size=n_stocks)
    return pd.Series(caps, index=symbols, name="market_cap")


def validate_backtest_data(df: pd.DataFrame) -> dict[str, Any]:
    """Validate OHLCV data format for backtesting."""
    issues: list[str] = []
    required_cols = {"open", "high", "low", "close", "volume"}
    missing = required_cols - set(df.columns)
    if missing:
        issues.append(f"Missing columns: {missing}")

    if df.isnull().any().any():
        issues.append("Data contains NaN values")

    if isinstance(df.index, pd.MultiIndex):
        issues.append("MultiIndex detected - backtesting expects single index")
    elif not isinstance(df.index, pd.DatetimeIndex):
        issues.append("Index is not DatetimeIndex")

    return {
        "valid": len(issues) == 0,
        "issues": issues,
    }


def ohlcv_to_multiindex(df: pd.DataFrame) -> pd.DataFrame:
    """Convert wide-format OHLCV (MultiIndex columns) to flat format.

    If columns are a MultiIndex with (date, symbol), stack and tidy.
    """
    if isinstance(df.columns, pd.MultiIndex):
        return df.stack(level=-1).reset_index()
    return df
