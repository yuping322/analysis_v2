#!/usr/bin/env python3
"""诊断 alpha191_021 的问题"""

import sys
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

import pandas as pd
import numpy as np

from analysis_v2.data.mock_adapter import MockDataSource
from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factors.base import FactorRegistry


def _sma(series: pd.Series, n: int, m: int) -> pd.Series:
    """Exponential moving average in the style of Chinese SMA"""
    result = pd.Series(np.nan, index=series.index, dtype=float)
    if len(series) == 0:
        return result
    result.iloc[0] = series.iloc[0]
    for i in range(1, len(series)):
        result.iloc[i] = (m * series.iloc[i] + (n - m) * result.iloc[i - 1]) / n
    return result


def _ternary(condition: pd.Series, true_val: pd.Series, false_val: pd.Series) -> pd.Series:
    return pd.Series(np.where(condition, true_val, false_val), index=condition.index)


def delay(series: pd.Series, days: int) -> pd.Series:
    return series.shift(days)


def ts_std(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window).std()


def safe_divide(a: pd.Series, b: pd.Series, fill_value: float = 0.0) -> pd.Series:
    with np.errstate(divide='ignore', invalid='ignore'):
        result = a / b
        result = result.where(np.isfinite(result), fill_value)
    return result


def main():
    ds = MockDataSource(seed=42)
    DataSourceContext.set_data_source(ds)

    symbol = "000001.XSHE"
    end_date = "2026-04-25"
    count = 310

    # 获取数据
    df = ds.get_stock_daily(symbol, end_date=end_date, count=count, adjust="qfq")
    print(f"获取数据: {len(df)} 行")
    print(f"列: {list(df.columns)}")
    print(f"日期范围: {df.index[0]} 到 {df.index[-1]}")

    close = df["close"].astype(float)
    ref_close = delay(close, 1)
    std20 = ts_std(close, 20)

    print(f"\nclose 最后10个值:\n{close.tail(10).values}")
    print(f"\nref_close 最后10个值:\n{ref_close.tail(10).values}")
    print(f"\nstd20 最后10个值:\n{std20.tail(10).values}")

    cond = close > ref_close
    print(f"\n条件 (close > ref_close) 最后10个值:\n{cond.tail(10).values}")

    numerator = _ternary(cond, std20, 0)
    denominator = (_ternary(cond, std20, 0) + _ternary(close <= ref_close, std20, 0))

    print(f"\nnumerator 最后10个值:\n{numerator.tail(10).values}")
    print(f"\ndenominator 最后10个值:\n{denominator.tail(10).values}")

    # 检查 denominator 是否全为 0
    print(f"\ndenominator 全为0? {(denominator == 0).all()}")
    print(f"denominator 有NaN? {denominator.isna().any()}")
    print(f"numerator 有NaN? {numerator.isna().any()}")

    # 检查 denominator 的组成
    part1 = _ternary(cond, std20, 0)
    part2 = _ternary(close <= ref_close, std20, 0)
    print(f"\npart1 (cond?std20:0) 最后10个:\n{part1.tail(10).values}")
    print(f"part2 (close<=ref?std20:0) 最后10个:\n{part2.tail(10).values}")
    print(f"part1 + part2 = denominator, 检查: {(part1 + part2 - denominator).abs().max()}")

    # 检查条件逻辑
    print(f"\ncond 和 (close <= ref_close) 应该是互斥的:")
    print(f"  cond = (close > ref_close): {(~cond).sum()} False, {cond.sum()} True")
    print(f"  (close <= ref_close): {(close <= ref_close).sum()} True, {(close > ref_close).sum()} False")
    print(f"  互斥检查: {((cond.astype(int) + (close <= ref_close).astype(int)) == 1).sum()}/{len(cond)}")

    # 计算SMA
    sma_num = _sma(numerator, 20, 1)
    sma_den = _sma(denominator, 20, 1)

    print(f"\nsma_num 最后10个:\n{sma_num.tail(10).values}")
    print(f"sma_den 最后10个:\n{sma_den.tail(10).values}")

    result = safe_divide(sma_num, sma_den) * 100
    print(f"\nresult 最后10个:\n{result.tail(10).values}")
    print(f"result 全为NaN? {result.isna().all()}")


if __name__ == "__main__":
    main()
