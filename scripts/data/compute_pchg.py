"""计算自建因子的 pchg（周收益率）"""

import logging
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

base = Path("data_cache/factors/2026")
dates = sorted([d.name for d in base.iterdir() if d.is_dir()])
logger.info(f"共 {len(dates)} 个交易日")

# 加载所有文件（用 pyarrow 读取避免列选择问题）
dfs = []
for i, d in enumerate(dates):
    pf = pq.ParquetFile(base / d / "factors.parquet")
    # 只取存在的列
    schema_names = pf.schema_arrow.names
    cols_needed = [c for c in ["date", "symbol", "close"] if c in schema_names]
    if cols_needed:
        df = pf.read(columns=cols_needed).to_pandas()
        dfs.append(df)
    if (i + 1) % 20 == 0:
        logger.info(f"已加载 {i + 1}/{len(dates)}")

df_all = pd.concat(dfs, ignore_index=True)
logger.info(f"总行数: {len(df_all)}, close 非空: {df_all['close'].notna().sum()}")

# 排序
df_all = df_all.sort_values(["symbol", "date"]).reset_index(drop=True)

# 计算 pchg：相对于上一行（同一个股票的上一条记录）
df_all["pchg"] = df_all.groupby("symbol")["close"].pct_change()

logger.info(f"pchg 非空: {df_all['pchg'].notna().sum()}/{len(df_all)}")
logger.info(f"date range: {df_all['date'].min()} ~ {df_all['date'].max()}")

# 样本
print("\n样本数据:")
print(df_all[df_all["pchg"].notna()][["date", "symbol", "close", "pchg"]].head(20))

# 检查周频率
print("\n每周数据量:")
df_all["week"] = (
    pd.to_datetime(df_all["date"]).dt.isocalendar().week.astype(str)
    + "-"
    + pd.to_datetime(df_all["date"]).dt.year.astype(str)
)
print(df_all.groupby("week").size().head(10))
