#!/usr/bin/env python
"""快速修复 05-07 因子数据的滞后列问题"""

from pathlib import Path

import pandas as pd

from analysis_v2.core.cache.store import FactorStore
from analysis_v2.core.config import FACTOR_CACHE_DIR
from analysis_v2.factor_compute.raw_formatter import format_raw_data

# 读取现有的因子数据
fp = Path(f"{FACTOR_CACHE_DIR}/2026/2026-05-07/factors.parquet")

if not fp.exists():
    print(f"文件不存在: {fp}")
    exit(1)

df = pd.read_parquet(fp)
print(f"现有数据: {len(df)} 行, {len(df.columns)} 列")

# 获取股票列表
symbols = df["symbol"].tolist()
print(f"股票数量: {len(symbols)}")

# 逐个生成滞后列数据
print("生成滞后列数据...")
all_rows = []
for i, sym in enumerate(symbols):
    if i % 100 == 0:
        print(f"  处理 {i}/{len(symbols)}...")

    row_data = {"date": "2026-05-07", "symbol": sym}
    raw_df = format_raw_data("2026-05-07", [sym])
    if not raw_df.empty:
        for col in raw_df.columns:
            if col not in ("date", "symbol"):
                row_data[col] = raw_df.iloc[0][col]
    all_rows.append(row_data)

print("合并数据...")
raw_combined = pd.DataFrame(all_rows)

# 合并
combined = df.merge(raw_combined, on=["date", "symbol"], how="left", suffixes=("", "_new"))

# 覆盖旧列
for col in raw_combined.columns:
    if col not in ("date", "symbol"):
        if col in raw_combined.columns:
            combined[col] = raw_combined[col].values

print(f"合并后: {len(combined)} 行, {len(combined.columns)} 列")

# 保存
store = FactorStore(FACTOR_CACHE_DIR)
combined, _ = store.merge_and_write("2026-05-07", combined, force=True)

# 验证
fp_new = Path(f"{FACTOR_CACHE_DIR}/2026/2026-05-07/factors.parquet")
df_new = pd.read_parquet(fp_new)
non_null = df_new["raw_daily_close_lag0"].notna().sum()
print(f"验证: raw_daily_close_lag0 非空: {non_null} / {len(df_new)}")
