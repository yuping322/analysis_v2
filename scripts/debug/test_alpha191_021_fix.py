#!/usr/bin/env python3
"""验证 alpha191_021 问题与预热数据的关系"""

import sys
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

import pandas as pd
import numpy as np

from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext


def _sma(series: pd.Series, n: int, m: int) -> pd.Series:
    """原始 SMA 实现"""
    result = pd.Series(np.nan, index=series.index, dtype=float)
    if len(series) == 0:
        return result
    result.iloc[0] = series.iloc[0]
    for i in range(1, len(series)):
        result.iloc[i] = (m * series.iloc[i] + (n - m) * result.iloc[i - 1]) / n
    return result


def _sma_skipnan(series: pd.Series, n: int, m: int) -> pd.Series:
    """跳过 NaN 的 SMA 实现 - 使用 ewm 近似"""
    # 使用 ewm 来模拟 SMA 的效果
    return series.ewm(alpha=m/n, adjust=False).mean()


def ts_std(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window).std()


def _ternary(condition: pd.Series, true_val: pd.Series, false_val: pd.Series) -> pd.Series:
    return pd.Series(np.where(condition, true_val, false_val), index=condition.index)


def delay(series: pd.Series, days: int) -> pd.Series:
    return series.shift(days)


def safe_divide(a: pd.Series, b: pd.Series, fill_value: float = 0.0) -> pd.Series:
    with np.errstate(divide='ignore', invalid='ignore'):
        result = a / b
        result = result.where(np.isfinite(result), fill_value)
    return result


def main():
    ds = MockDataSource(seed=42)
    DataSourceContext.set_data_source(ds)

    symbol = "000001.XSHE"

    # 获取足够的数据（应该包含预热期）
    count = 310
    fetch_count = 500  # 尝试获取更多数据作为预热

    df = ds.get_stock_daily(symbol, end_date="2026-04-25", count=fetch_count, adjust="qfq")
    print(f"获取数据: {len(df)} 行")
    print(f"日期范围: {df.index[0]} 到 {df.index[-1]}")

    close = df["close"].astype(float)
    ref_close = delay(close, 1)
    std20 = ts_std(close, 20)

    cond = close > ref_close
    numerator = _ternary(cond, std20, 0)
    denominator = (_ternary(cond, std20, 0) + _ternary(close <= ref_close, std20, 0))

    # 使用原始 _sma
    sma_num_orig = _sma(numerator, 20, 1)
    sma_den_orig = _sma(denominator, 20, 1)
    result_orig = safe_divide(sma_num_orig, sma_den_orig) * 100

    # 使用 skipnan 版本的 _sma (ewm)
    sma_num_skip = _sma_skipnan(numerator, 20, 1)
    sma_den_skip = _sma_skipnan(denominator, 20, 1)
    result_skip = safe_divide(sma_num_skip, sma_den_skip) * 100

    print(f"\n原始 _sma 结果:")
    print(f"  有效值数量: {result_orig.notna().sum()}")
    print(f"  最后10个值: {result_orig.tail(10).values}")

    print(f"\n使用 ewm 的结果:")
    print(f"  有效值数量: {result_skip.notna().sum()}")
    print(f"  最后10个值: {result_skip.tail(10).values}")

    # 找到第一个有效值的位置
    first_valid_orig = result_orig.first_valid_index()
    first_valid_skip = result_skip.first_valid_index()
    print(f"\n第一个有效值位置:")
    print(f"  原始: {first_valid_orig}")
    print(f"  ewm: {first_valid_skip}")


if __name__ == "__main__":
    main()
