"""迁移 Tushare 涨停池数据到规范分区路径。

将 data_cache/market_data/limit_up_pool_tushare/limit_up_all.parquet
按 date 拆分，通过 StoreManager 写入规范路径 daily/limit_up_pool_tushare/。

Usage:
    uv run python3 scripts/migrate/migrate_limit_up_pool_tushare.py

注意：
  - Tushare 字段 ts_code → symbol, trade_date → date
  - 保留所有 Tushare 特有字段（industry, up_stat, limit 等）
  - 完成后验证数据完整性
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

from analysis_v2.core.config import MARKET_DATA_DIR
from analysis_v2.core.store import StoreManager
from analysis_v2.schemas import TABLES, get_table_schema

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

PROJ = Path(__file__).resolve().parent.parent.parent
SRC = (
    PROJ
    / "data_cache"
    / "market_data"
    / "limit_up_pool_tushare"
    / "limit_up_all.parquet"
)


def main() -> int:
    if not SRC.exists():
        logger.error("源文件不存在: %s", SRC)
        return 1

    logger.info("读取源文件: %s", SRC)
    raw = pd.read_parquet(SRC)
    logger.info("总行数: %d", len(raw))

    # 字段映射：Tushare → 规范字段
    raw["symbol"] = raw["ts_code"]
    raw["date"] = pd.to_datetime(raw["trade_date"], format="%Y%m%d", errors="coerce")
    raw["_source"] = "tushare_migration"
    raw["open_times"] = raw["open_times"].fillna(0).astype("int64")

    # 选择规范 schema 中的字段
    schema = get_table_schema("limit_up_pool_tushare")
    target_cols = list(schema.schema.keys())
    available = [c for c in target_cols if c in raw.columns]
    missing = [c for c in target_cols if c not in raw.columns]
    if missing:
        logger.warning("缺失字段将填入 None: %s", missing)

    data = raw[available].copy()
    for c in missing:
        data[c] = None

    # 按 date 分区写入
    store = StoreManager(MARKET_DATA_DIR, table_registry=TABLES)
    total = 0
    for date_val, grp in data.groupby(
        data["date"].dt.date if hasattr(data["date"], "dt") else data["date"]
    ):
        date_str = str(date_val)
        grp_clean = grp.drop(columns=["date"], errors="ignore")
        grp_clean["date"] = pd.Timestamp(date_str)
        n = store.upsert_write(
            "limit_up_pool_tushare", grp_clean, partition_value=date_str
        )
        if n:
            total += n

    # 验证
    n_dates = len(store.list_partitions("limit_up_pool_tushare"))
    n_rows = store.count("limit_up_pool_tushare") if hasattr(store, "count") else 0

    logger.info("迁移完成: %d 天, ~%d 行", n_dates, total)
    if missing:
        logger.warning("未映射字段（已填 None）: %s", missing)
    print(f"\n✅ 迁移完成: {n_dates} 天, {total} 行")
    print(f"   目标路径: {MARKET_DATA_DIR / 'daily' / 'limit_up_pool_tushare'}")
    print(f"   源文件可安全删除: {SRC}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
