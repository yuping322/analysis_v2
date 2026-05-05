"""DataSource adapter layer for integration modules.

Bridges analysis_v2's DataSource interface to the format expected by
backtesting, mining, generation, and portfolio modules.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def prepare_ohlcv_for_backtest(
    df: pd.DataFrame,
    close_col: str = "close",
    forward_fill: bool = True,
) -> pd.DataFrame:
    """Prepare OHLCV DataFrame for vectorbt backtesting.

    Expects a MultiIndex (date, symbol) or single-index DataFrame.
    Returns a wide-format DataFrame (index=date, column=close_col per symbol).

    If df has MultiIndex, it pivots to wide format.
    If df has single DatetimeIndex, returns as-is.
    """
    if isinstance(df.index, pd.MultiIndex):
        if close_col in df.columns:
            result = df[close_col].unstack(level="symbol")
        else:
            cols = [c for c in ["close", close_col] if c in df.columns]
            if not cols:
                msg = f"No suitable close column found. Available: {list(df.columns)}"
                raise ValueError(msg)
            result = df[cols[0]].unstack(level="symbol")
    else:
        result = df

    if forward_fill:
        result = result.ffill()

    return result


def prepare_broad_ohlcv(
    df: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Extract each OHLCV field as a wide-format DataFrame.

    Returns dict like {'open': DataFrame, 'high': DataFrame, ...}.
    """
    fields = ["open", "high", "low", "close", "volume"]
    result: dict[str, pd.DataFrame] = {}
    for f in fields:
        if f in df.columns:
            if isinstance(df.index, pd.MultiIndex):
                result[f] = df[f].unstack(level="symbol")
            else:
                result[f] = df[[f]]
    return result


def prepare_factor_for_backtest(
    factor_data: pd.Series | pd.DataFrame,
    factor_name: str | None = None,
) -> pd.DataFrame:
    """Prepare factor data for backtesting.

    Converts to wide format (index=date, columns=symbols).
    Expects factor_data with MultiIndex (date, symbol) or aligned index.
    """
    if isinstance(factor_data, pd.Series):
        if isinstance(factor_data.index, pd.MultiIndex):
            result = factor_data.unstack(level="symbol")
        else:
            result = factor_data.to_frame(factor_name or "factor")
    elif isinstance(factor_data, pd.DataFrame):
        if isinstance(factor_data.index, pd.MultiIndex):
            result = factor_data.iloc[:, 0].unstack(level="symbol")
        else:
            result = factor_data
    else:
        raise TypeError(f"Unexpected factor_data type: {type(factor_data)}")

    return result


def prepare_universe_for_mining(
    factor_values: pd.DataFrame,
    forward_returns: pd.Series,
) -> pd.DataFrame:
    """Align factor values and forward returns for GA mining.

    Both inputs should have MultiIndex (date, symbol).
    Returns a single DataFrame with both factor and return columns.
    """
    if isinstance(factor_values.index, pd.MultiIndex) and isinstance(forward_returns.index, pd.MultiIndex):
        combined = factor_values.copy()
        combined["returns"] = forward_returns
        return combined.dropna()

    msg = "Both factor_values and forward_returns must have MultiIndex (date, symbol)"
    raise ValueError(msg)


def validate_backtest_data(df: pd.DataFrame) -> dict[str, Any]:
    """Validate that data is suitable for backtesting."""
    issues: list[str] = []
    required_cols = {"open", "high", "low", "close", "volume"}
    missing = required_cols - set(df.columns) if not isinstance(df.columns, pd.MultiIndex) else set()

    if isinstance(df.index, pd.MultiIndex):
        has_close = "close" in df.columns
    else:
        has_close = False

    if missing:
        issues.append(f"Missing columns: {missing}")
    if df.isnull().any().any():
        issues.append("Data contains NaN values - consider forward-fill")
    if not has_close and not isinstance(df.index, pd.DatetimeIndex):
        issues.append("Data should have 'close' column for return computation")

    return {
        "valid": len(issues) == 0,
        "issues": issues,
    }
