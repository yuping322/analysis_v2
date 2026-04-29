"""DataFrame utilities."""

import pandas as pd
import numpy as np
from typing import Union, Optional, Callable
from ..types import DataFrame, Series, ArrayLike


def ensure_dataframe(data: Union[DataFrame, Series, ArrayLike],
                    columns: Optional[list] = None) -> DataFrame:
    """Ensure input is a DataFrame."""
    if isinstance(data, pd.DataFrame):
        return data
    elif isinstance(data, pd.Series):
        return data.to_frame()
    elif isinstance(data, (list, np.ndarray)):
        if columns:
            return pd.DataFrame(data, columns=columns)
        else:
            return pd.DataFrame(data)
    else:
        raise ValueError(f"Cannot convert {type(data)} to DataFrame")


def rolling_window(df: DataFrame,
                  window: int,
                  func: Callable,
                  min_periods: Optional[int] = None) -> Series:
    """Apply function over rolling window."""
    if min_periods is None:
        min_periods = window

    return df.rolling(window=window, min_periods=min_periods).apply(func, raw=False)


def compute_returns(prices: Union[Series, np.ndarray],
                   method: str = "simple") -> Union[Series, np.ndarray]:
    """Compute returns from price series."""
    if method == "simple":
        returns = prices.pct_change()
    elif method == "log":
        returns = np.log(prices / prices.shift(1))
    else:
        raise ValueError(f"Unknown return method: {method}")

    return returns


def fill_missing_values(df: DataFrame,
                       method: str = "ffill",
                       limit: Optional[int] = None) -> DataFrame:
    """Fill missing values in DataFrame."""
    if method == "ffill":
        return df.fillna(method='ffill', limit=limit)
    elif method == "bfill":
        return df.fillna(method='bfill', limit=limit)
    elif method == "interpolate":
        return df.interpolate(limit=limit)
    else:
        raise ValueError(f"Unknown fill method: {method}")


def detect_outliers(series: Series,
                   method: str = "iqr",
                   threshold: float = 1.5) -> Series:
    """Detect outliers in series."""
    if method == "iqr":
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - threshold * IQR
        upper_bound = Q3 + threshold * IQR
        return (series < lower_bound) | (series > upper_bound)
    elif method == "zscore":
        z_scores = (series - series.mean()) / series.std()
        return np.abs(z_scores) > threshold
    else:
        raise ValueError(f"Unknown outlier detection method: {method}")


def align_dataframes(*dfs: DataFrame,
                    method: str = "outer",
                    fill_value: Optional[float] = None) -> tuple[DataFrame, ...]:
    """Align multiple DataFrames by index."""
    if len(dfs) < 2:
        return dfs

    aligned = []
    for df in dfs:
        aligned_df, _ = df.align(dfs[0], join=method, fill_value=fill_value)
        aligned.append(aligned_df)

    return tuple(aligned)