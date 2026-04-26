#!/usr/bin/env python3
"""日内因子数据检查脚本"""

import sys
sys.path.insert(0, '/Users/fengzhi/Downloads/git2/analysis_v2')

import pandas as pd
from datetime import datetime, timedelta

from analysis_v2.data import get_stock_minute, AKShareDataSource
from analysis_v2.factors.base import FactorRegistry

import analysis_v2.factors.intraday
import analysis_v2.factors.intraday_volatility
import analysis_v2.factors.intraday_distribution
import analysis_v2.factors.intraday_autocorr
import analysis_v2.factors.intraday_pattern
import analysis_v2.factors.intraday_price_volume

TEST_SECURITIES = ["000001.XSHE", "600519.XSHG", "000002.XSHE", "600036.XSHG", "000858.XSHE"]
TEST_DATES = ["2026-04-20", "2026-04-21", "2026-04-22", "2026-04-23", "2026-04-24", "2026-04-25"]

INTRA_DAY_FACTORS = {
    "intraday.py": [
        ("realized_volatility", "已实现波动率"),
        ("intraday_skewness", "日内偏度"),
    ],
    "intraday_volatility.py": [
        ("realized_variance", "已实现方差"),
        ("bipower_variation", "双幂变差"),
        ("jump_indicator", "跳跃指示器"),
        ("jump_ratio", "跳跃占比"),
        ("quantile_volatility", "分位数波动率"),
        ("intermittency", "间歇性"),
    ],
    "intraday_distribution.py": [
        ("intraday_kurtosis", "日内峰度"),
        ("return_range_ratio", "涨跌区间比"),
        ("up_down_ratio", "上涨下跌比"),
        ("tail_ratio", "肥尾比率"),
    ],
    "intraday_autocorr.py": [
        ("return_autocorr", "收益率自相关"),
        ("abs_return_autocorr", "绝对收益自相关"),
        ("volatility_clustering", "波动率聚类"),
        ("half_life", "均值回复半衰期"),
        ("intraday_high_low_ratio", "日内高低点比"),
        ("open_to_high_low", "开盘相对位置"),
    ],
    "intraday_pattern.py": [
        ("opening_return", "开盘收益率"),
        ("closing_return", "收盘收益率"),
        ("intraday_reversal", "日内反转"),
        ("midday_return", "午间收益"),
    ],
    "intraday_price_volume.py": [
        ("vwap_deviation", "量价偏离"),
        ("price_impact", "价格冲击系数"),
        ("amihud_illiquidity", "日内非流动性"),
        ("intraday_turnover", "日内换手率"),
        ("volume_skewness", "成交量偏度"),
        ("volume_kurtosis", "成交量峰度"),
    ],
}

def check_minute_data(ds, symbol, date):
    """检查分时数据是否可用"""
    try:
        df = ds.get_stock_minute(symbol, date=date, freq="5min")
        if df.empty:
            return False, 0, []
        return True, len(df), list(df.columns)
    except Exception as e:
        return False, 0, []

def main():
    print("=" * 80)
    print("日内因子数据检查报告")
    print("=" * 80)
    print(f"测试股票: {TEST_SECURITIES}")
    print(f"测试日期: {TEST_DATES}")
    print()

    ds = AKShareDataSource()

    print("=" * 80)
    print("一、分时数据可用性检查")
    print("=" * 80)

    for symbol in TEST_SECURITIES:
        print(f"\n股票 {symbol}:")
        for date in TEST_DATES:
            available, rows, cols = check_minute_data(ds, symbol, date)
            status = "✓" if available else "✗"
            cols_str = ", ".join(cols) if cols else "无"
            print(f"  {status} {date}: {rows}行, 列: {cols_str}")

    print("\n" + "=" * 80)
    print("二、日内因子计算测试 (每因子测试1次)")
    print("=" * 80)

    all_factors = []
    for file_name, factors in INTRA_DAY_FACTORS.items():
        for factor_name, factor_alias in factors:
            all_factors.append((file_name, factor_name, factor_alias))

    print(f"\n共 {len(all_factors)} 个因子\n")

    success_count = 0
    fail_count = 0
    results = []

    test_symbol = TEST_SECURITIES[0]
    test_date = TEST_DATES[0]

    available, _, _ = check_minute_data(ds, test_symbol, test_date)
    if not available:
        print(f"错误: 分时数据不可用 for {test_symbol} on {test_date}")
        return 1

    for file_name, factor_name, factor_alias in all_factors:
        try:
            factor = FactorRegistry.get(factor_name)
            if factor is None:
                results.append((file_name, factor_name, factor_alias, False, "因子未注册"))
                fail_count += 1
                print(f"✗ {factor_name} ({factor_alias}): 因子未注册")
                continue

            success, msg = True, ""
            result = factor.compute(test_symbol, end_date=test_date)
            if result.empty or (isinstance(result.iloc[0], float) and pd.isna(result.iloc[0])):
                success = False
                msg = "返回空值或NaN"
            else:
                success = True
                try:
                    msg = f"OK: {result.iloc[0]:.6f}"
                except:
                    msg = f"OK: {result.iloc[0]}"

            if success:
                success_count += 1
                status = "✓"
            else:
                fail_count += 1
                status = "✗"
            results.append((file_name, factor_name, factor_alias, success, msg))
            print(f"{status} {factor_name} ({factor_alias}): {msg}")
        except Exception as e:
            fail_count += 1
            results.append((file_name, factor_name, factor_alias, False, f"错误: {str(e)[:60]}"))
            print(f"✗ {factor_name} ({factor_alias}): 错误: {str(e)[:60]}")

    print("\n" + "=" * 80)
    print("三、汇总报告")
    print("=" * 80)
    print(f"总因子数: {len(all_factors)}")
    print(f"可计算: {success_count}")
    print(f"不可计算: {fail_count}")

    print("\n按文件分组:")
    for file_name, factors in INTRA_DAY_FACTORS.items():
        file_results = [(f, a, s, m) for f, fn, a, s, m in results if f == file_name]
        ok = sum(1 for _, _, _, s in file_results if s)
        ng = sum(1 for _, _, _, s in file_results if not s)
        print(f"  {file_name}: {ok}/{len(factors)} 可用")

    print("\n不可用因子详情:")
    for file_name, factor_name, factor_alias, success, msg in results:
        if not success:
            print(f"  ✗ {factor_name} ({factor_alias}): {msg}")

    return 0 if fail_count == 0 else 1

if __name__ == "__main__":
    sys.exit(main())