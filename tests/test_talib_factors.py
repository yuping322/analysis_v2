#!/usr/bin/env python3
"""测试所有 talib 因子是否可以正常获取数据"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analysis_v2.factors import FactorRegistry, create_factor
from analysis_v2.factors.base import compute_factor, compute_factors
from analysis_v2.data.fetcher import get_ohlcv
import pandas as pd

# 测试股票
SYMBOL = "000001.SZ"
COUNT = 250

def main():
    print(f"=" * 80)
    print(f"测试 talib 因子 - 股票: {SYMBOL}, 数据量: {COUNT}")
    print(f"=" * 80)

    # 先获取 OHLCV 数据
    print(f"\n1. 获取 OHLCV 数据...")
    df = get_ohlcv(SYMBOL, count=COUNT)
    print(f"   数据行数: {len(df)}, 列: {list(df.columns)}")
    print(f"   日期范围: {df.index[0]} ~ {df.index[-1]}")

    # 列出所有 talib 因子
    all_factors = FactorRegistry.list_factors()
    talib_factors = [f for f in all_factors if f.startswith("talib_")]
    print(f"\n2. 已注册的 talib 因子数量: {len(talib_factors)}")
    print(f"   因子列表:")
    for i, f in enumerate(sorted(talib_factors)):
        print(f"      {f}", end="")
        if (i + 1) % 4 == 0:
            print()
    print()

    # 测试常用因子
    print(f"\n3. 测试常用 talib 因子...")
    common_factors = [
        "talib_SMA_5", "talib_SMA_10", "talib_SMA_20", "talib_SMA_60",
        "talib_EMA_12", "talib_EMA_26",
        "talib_RSI_6", "talib_RSI_14", "talib_RSI_21",
        "talib_MACD",
        "talib_BBANDS_20",
        "talib_ATR_14", "talib_ATR_21",
        "talib_STOCH",
        "talib_ADX_14",
        "talib_MOM_10",
        "talib_ROC_12",
        "talib_CCI_20",
        "talib_WILLR_14",
        "talib_OBV",
        "talib_MFI_14",
        "talib_AROON_14",
        "talib_STDDEV_20",
    ]

    results = {}
    success_count = 0
    fail_count = 0

    for factor_name in common_factors:
        try:
            factor = FactorRegistry.get(factor_name)
            if factor is None:
                print(f"   [未找到] {factor_name}")
                fail_count += 1
                continue

            result = factor.compute(SYMBOL, count=COUNT)

            if isinstance(result, pd.DataFrame):
                # 多输出因子 (如 MACD, BBANDS)
                for col in result.columns:
                    col_name = f"{factor_name}_{col}"
                    results[col_name] = result[col]
                cols_str = ", ".join([f"{factor_name}_{c}" for c in result.columns])
                print(f"   [成功] {factor_name} -> {cols_str} (多输出)")
            else:
                results[factor_name] = result
                print(f"   [成功] {factor_name} -> 最新值: {result.iloc[-1]:.4f}")

            success_count += 1
        except Exception as e:
            print(f"   [失败] {factor_name} -> {e}")
            fail_count += 1

    print(f"\n4. 测试结果: 成功 {success_count}, 失败 {fail_count}")

    # 展示部分结果
    if results:
        print(f"\n5. 因子数据示例 (最后5行):")
        result_df = pd.DataFrame(results).tail(5)
        # 只显示部分列
        cols = result_df.columns[:10].tolist()
        print(result_df[cols].to_string())

    # 测试批量计算
    print(f"\n6. 测试批量计算 (compute_factors)...")
    batch_factors = ["talib_RSI_14", "talib_SMA_20", "talib_ATR_14"]
    try:
        batch_result = compute_factors(batch_factors, SYMBOL)
        print(f"   批量计算成功，结果形状: {batch_result.shape}")
        print(batch_result.tail(3).to_string())
    except Exception as e:
        print(f"   批量计算失败: {e}")

    # 测试 talib 包装器直接调用
    print(f"\n7. 测试 talib 包装器直接调用...")
    try:
        from analysis_v2.indicators import talib_RSI, talib_MACD, talib_BBANDS, talib_ATR

        rsi = talib_RSI(df['close'], timeperiod=14)
        print(f"   talib_RSI 最新值: {rsi.iloc[-1]:.4f}")

        macd = talib_MACD(df['close'])
        print(f"   talib_MACD 最新值: DIF={macd[0].iloc[-1]:.4f}, DEA={macd[1].iloc[-1]:.4f}, HIST={macd[2].iloc[-1]:.4f}")

        bbands = talib_BBANDS(df['close'], timeperiod=20)
        print(f"   talib_BBANDS 最新值: UPPER={bbands[0].iloc[-1]:.4f}, MID={bbands[1].iloc[-1]:.4f}, LOWER={bbands[2].iloc[-1]:.4f}")

        atr = talib_ATR(df['high'], df['low'], df['close'], timeperiod=14)
        print(f"   talib_ATR 最新值: {atr.iloc[-1]:.4f}")

        print("   talib 包装器测试成功!")
    except Exception as e:
        print(f"   talib 包装器测试失败: {e}")

    print(f"\n" + "=" * 80)
    print(f"测试完成!")
    print(f"=" * 80)

if __name__ == "__main__":
    main()
