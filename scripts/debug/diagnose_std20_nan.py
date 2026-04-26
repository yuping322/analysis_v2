#!/usr/bin/env python3
"""验证 alpha191_021 问题的根本原因"""

import sys
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

import pandas as pd
import numpy as np

from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext


def _sma(series: pd.Series, n: int, m: int) -> pd.Series:
    """Exponential moving average in the style of Chinese SMA"""
    result = pd.Series(np.nan, index=series.index, dtype=float)
    if len(series) == 0:
        return result
    result.iloc[0] = series.iloc[0]
    for i in range(1, len(series)):
        result.iloc[i] = (m * series.iloc[i] + (n - m) * result.iloc[i - 1]) / n
    return result


def _sma_fixed(series: pd.Series, n: int, m: int) -> pd.Series:
    """Fixed SMA that handles NaN properly"""
    result = pd.Series(np.nan, index=series.index, dtype=float)
    if len(series) == 0:
        return result
    result.iloc[0] = series.iloc[0]
    for i in range(1, len(series)):
        val = series.iloc[i]
        prev = result.iloc[i - 1]
        if np.isnan(val) or np.isnan(prev):
            result.iloc[i] = np.nan
        else:
            result.iloc[i] = (m * val + (n - m) * prev) / n
    return result


def ts_std(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window).std()


def main():
    ds = MockDataSource(seed=42)
    DataSourceContext.set_data_source(ds)

    symbol = "000001.XSHE"
    end_date = "2026-04-25"
    count = 310

    df = ds.get_stock_daily(symbol, end_date=end_date, count=count, adjust="qfq")
    close = df["close"].astype(float)
    std20 = ts_std(close, 20)

    print("std20 前25个值:")
    for i, v in enumerate(std20.head(25).values):
        print(f"  [{i:2d}]: {v}")

    print(f"\nstd20 前25个值中 NaN 的数量: {std20.head(25).isna().sum()}")

    # 原始 SMA
    sma_orig = _sma(std20, 20, 1)
    print(f"\n原始 _sma(std20) 前25个值:")
    for i, v in enumerate(sma_orig.head(25).values):
        print(f"  [{i:2d}]: {v}")

    # 修复后的 SMA
    sma_fixed = _sma_fixed(std20, 20, 1)
    print(f"\n修复后的 _sma(std20) 前25个值:")
    for i, v in enumerate(sma_fixed.head(25).values):
        print(f"  [{i:2d}]: {v}")


if __name__ == "__main__":
    main()
