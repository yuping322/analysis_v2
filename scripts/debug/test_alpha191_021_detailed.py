#!/usr/bin/env python3
"""验证 alpha191_021 问题的根本原因 - 预热期分析"""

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

    # 模拟因子获取数据的方式
    count = 310
    fetch_count = count + 60  # 370

    df = ds.get_stock_daily(symbol, end_date="2026-04-25", count=fetch_count, adjust="qfq")
    print(f"获取数据: {len(df)} 行")
    print(f"日期范围: {df.index[0]} 到 {df.index[-1]}")

    close = df["close"].astype(float)
    ref_close = delay(close, 1)
    std20 = ts_std(close, 20)

    print(f"\nstd20 NaN 数量: {std20.isna().sum()}")
    print(f"std20 第一个有效值位置: {std20.first_valid_index()}")

    # 找到 std20 第一个有效值的位置
    first_valid_idx = None
    for i, v in enumerate(std20.values):
        if not np.isnan(v):
            first_valid_idx = i
            break

    print(f"std20 第一个有效值的整数索引: {first_valid_idx}")

    # 检查 numerator 和 denominator 的 NaN 分布
    cond = close > ref_close
    numerator = _ternary(cond, std20, 0)
    denominator = (_ternary(cond, std20, 0) + _ternary(close <= ref_close, std20, 0))

    print(f"\nnumerator NaN 数量: {numerator.isna().sum()}")
    print(f"denominator NaN 数量: {denominator.isna().sum()}")

    # 检查 _sma 对 NaN 的处理
    sma_numerator = _sma(numerator, 20, 1)
    sma_denominator = _sma(denominator, 20, 1)

    print(f"\n_sma(numerator) NaN 数量: {sma_numerator.isna().sum()}")
    print(f"_sma(denominator) NaN 数量: {sma_denominator.isna().sum()}")

    # 找到 _sma 第一个有效值的位置
    print(f"\n_sma(numerator) 第一个有效值: {sma_numerator.first_valid_index()}")
    print(f"_sma(denominator) 第一个有效值: {sma_denominator.first_valid_index()}")

    # 计算结果
    result = safe_divide(sma_numerator, sma_denominator) * 100

    print(f"\n最终结果:")
    print(f"  NaN 数量: {result.isna().sum()}")
    print(f"  第一个有效值: {result.first_valid_index()}")
    print(f"  最后10个值: {result.tail(10).values}")


if __name__ == "__main__":
    main()
