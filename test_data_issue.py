#!/usr/bin/env python3
"""测试数据问题：akshare vs eastmoney 的数据对比"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from analysis_v2.data.akshare_adapter import AKShareDataSource
from analysis_v2.data.eastmoney_adapter import EastMoneyDataSource


def test_stock_daily(symbol: str = "600519.SH", count: int = 5):
    """对比两只数据源的日线数据"""
    print(f"\n=== 测试股票: {symbol} ===")

    ak_ds = AKShareDataSource()
    em_ds = EastMoneyDataSource()

    print("\n--- 获取 akshare 数据 ---")
    try:
        ak_df = ak_ds.get_stock_daily(symbol, count=count, adjust="qfq")
        print(f"成功！数据行数: {len(ak_df)}")
        print(ak_df[["open", "high", "low", "close", "volume", "amount"]])
    except Exception as e:
        print(f"akshare 失败: {e}")
        ak_df = None

    print("\n--- 获取 eastmoney 数据 ---")
    try:
        em_df = em_ds.get_stock_daily(symbol, count=count, adjust="qfq")
        print(f"成功！数据行数: {len(em_df)}")
        print(em_df[["open", "high", "low", "close", "volume", "amount"]])
    except Exception as e:
        print(f"eastmoney 失败: {e}")
        em_df = None

    # 对比分析
    if ak_df is not None and em_df is not None and not ak_df.empty and not em_df.empty:
        print("\n--- 对比分析 ---")
        merged = ak_df[["open", "high", "low", "close", "volume", "amount"]].join(
            em_df[["open", "high", "low", "close", "volume", "amount"]],
            lsuffix="_ak",
            rsuffix="_em",
            how="inner"
        )

        print("\nmerged:")
        print(merged)

        # 查看成交量比例
        print("\n成交量比例 (ak/em):")
        merged["vol_ratio"] = merged["volume_ak"] / merged["volume_em"]
        print(merged[["volume_ak", "volume_em", "vol_ratio"]])

        print("\n成交额比例 (ak/em):")
        merged["amt_ratio"] = merged["amount_ak"] / merged["amount_em"]
        print(merged[["amount_ak", "amount_em", "amt_ratio"]])


if __name__ == "__main__":
    test_stock_daily("600519.SH", count=5)
