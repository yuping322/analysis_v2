#!/usr/bin/env python3
"""测试 AKShare 的两个函数区别"""

import akshare as ak

symbol = "600519"

print("=== ak.stock_zh_a_hist (东方财富) ===")
df1 = ak.stock_zh_a_hist(symbol=symbol, period="daily", start_date="20260424", end_date="20260430", adjust="qfq")
print(df1)

print("\n=== ak.stock_zh_a_daily (新浪) ===")
df2 = ak.stock_zh_a_daily(symbol=f"sh{symbol}", adjust="qfq")
print(df2[df2.index >= "2026-04-24"])
