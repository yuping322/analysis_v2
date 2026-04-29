"""Data processing utilities."""

import numpy as np
import pandas as pd
from typing import Optional, Union, Dict, Any
from datetime import datetime, date

from ..types import OHLCV, DataFrame


def safe_divide(a: Union[float, np.ndarray, pd.Series],
                b: Union[float, np.ndarray, pd.Series],
                default: float = 0.0) -> Union[float, np.ndarray, pd.Series]:
    """Safe division that handles division by zero."""
    with np.errstate(divide='ignore', invalid='ignore'):
        result = np.divide(a, b)
        if isinstance(result, np.ndarray):
            result = np.where(np.isfinite(result), result, default)
        elif isinstance(result, pd.Series):
            result = result.replace([np.inf, -np.inf, np.nan], default)
        else:
            result = default if not np.isfinite(result) else result
    return result


def validate_ohlcv(df: DataFrame) -> bool:
    """Validate OHLCV dataframe structure."""
    required_cols = ['open', 'high', 'low', 'close', 'volume']
    return all(col in df.columns for col in required_cols)


def extract_ohlcv(df: DataFrame) -> Dict[str, pd.Series]:
    """Extract OHLCV columns from dataframe."""
    if not validate_ohlcv(df):
        raise ValueError("DataFrame must contain OHLCV columns")

    return {
        'open': df['open'],
        'high': df['high'],
        'low': df['low'],
        'close': df['close'],
        'volume': df['volume']
    }


def normalize_date(date_input: Union[str, datetime, date, pd.Timestamp]) -> pd.Timestamp:
    """Normalize various date inputs to pandas Timestamp."""
    if isinstance(date_input, pd.Timestamp):
        return date_input
    elif isinstance(date_input, (datetime, date)):
        return pd.Timestamp(date_input)
    elif isinstance(date_input, str):
        return pd.Timestamp(date_input)
    else:
        raise ValueError(f"Unsupported date type: {type(date_input)}")


def is_trading_time(timestamp: pd.Timestamp,
                   market: str = "cn") -> bool:
    """Check if timestamp is during trading hours."""
    if market == "cn":
        # Chinese market: 9:30-11:30, 13:00-15:00
        hour = timestamp.hour
        minute = timestamp.minute
        time_minutes = hour * 60 + minute

        morning_start = 9 * 60 + 30  # 9:30
        morning_end = 11 * 60 + 30   # 11:30
        afternoon_start = 13 * 60    # 13:00
        afternoon_end = 15 * 60      # 15:00

        return (morning_start <= time_minutes <= morning_end or
                afternoon_start <= time_minutes <= afternoon_end)
    else:
        # Default to always trading for other markets
        return True


def resample_ohlcv(df: DataFrame,
                  freq: str,
                  how: str = "last") -> DataFrame:
    """Resample OHLCV data to different frequency."""
    if not validate_ohlcv(df):
        raise ValueError("DataFrame must contain OHLCV columns")

    # Ensure datetime index
    if not isinstance(df.index, pd.DatetimeIndex):
        df = df.set_index(pd.to_datetime(df.index))

    ohlc_dict = {
        'open': 'first',
        'high': 'max',
        'low': 'min',
        'close': 'last',
        'volume': 'sum'
    }

    return df.resample(freq).agg(ohlc_dict).dropna()