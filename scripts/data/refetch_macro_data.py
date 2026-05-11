#!/usr/bin/env python3
"""重新拉取所有宏观数据表（修复 API 映射后使用）

删除旧的 Parquet 分区并重新通过数据源适配器拉取数据，
确保数据列与 schema 定义一致。
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_CACHE = PROJECT_ROOT / "data_cache" / "market_data" / "daily"

# 需要重新拉取的宏观表: table_name → (adapter_method_or_lambda, is_daily)
# 对于 cpi 和 m2，AKShareDataSource 没有 get_cpi_data/get_m2_supply 方法，
# 需要用 get_macro_indicator("cpi") / get_macro_indicator("m2")
MACRO_TABLES: dict[str, tuple[str, bool] | tuple[str, bool, str]] = {
    # 通过 get_macro_indicator 获取的表
    "cpi_data": ("macro_cpi", False),
    "m2_supply": ("macro_m2", False),
    # 有独立方法的表
    "ppi_data": ("get_ppi_data", False),
    "gdp_data": ("get_gdp", False),
    "shibor_rate": ("get_shibor_rate", False),
    "gold_price": ("get_gold_price", True),
    "crude_oil": ("get_crude_oil", True),
    "foreign_trade": ("get_foreign_trade", False),
    "currency_exchange_rate": ("get_currency_exchange_rate", True),
    "social_financing": ("get_social_financing", False),
}


def call_adapter(adapter, table_name: str):
    """调用适配器方法获取数据"""
    method_key, _ = MACRO_TABLES[table_name]
    if method_key == "macro_cpi":
        return adapter.get_macro_indicator("cpi")
    if method_key == "macro_m2":
        return adapter.get_macro_indicator("m2")
    method = getattr(adapter, method_key)
    return method()


def delete_table_dir(table_name: str) -> bool:
    """删除表的所有分区数据"""
    table_dir = DATA_CACHE / table_name
    if not table_dir.exists():
        logger.info("  %s: 目录不存在，跳过删除", table_name)
        return False
    shutil.rmtree(table_dir)
    logger.info("  %s: 已删除 %s", table_name, table_dir)
    return True


def refetch_table(table_name: str, adapter) -> pd.DataFrame | None:
    """通过数据源适配器重新拉取数据"""
    try:
        df = call_adapter(adapter, table_name)
        if df is None or df.empty:
            logger.warning("  %s: 拉取结果为空", table_name)
            return None
        logger.info(
            "  %s: 拉取 %d 行, 列=%s, 日期=%s ~ %s",
            table_name,
            len(df),
            list(df.columns),
            df.index.min().date(),
            df.index.max().date(),
        )
        return df
    except Exception as e:
        logger.error("  %s: 拉取失败: %s", table_name, e)
        import traceback

        traceback.print_exc()
        return None


def write_partitioned(table_name: str, df: pd.DataFrame) -> None:
    """按 date 列分区写入 parquet（与现有存储格式一致）"""
    if df is None or df.empty:
        return

    # 确保 date 是一个列（不是 index）
    if isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index()
    elif "date" not in df.columns:
        df.index = pd.DatetimeIndex(df.index)
        df = df.reset_index()

    # 确保 date 是日期类型
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    table_dir = DATA_CACHE / table_name
    table_dir.mkdir(parents=True, exist_ok=True)

    # 按日期分组写入
    written = 0
    for date_val, group in df.groupby(df["date"].dt.date):
        part_dir = table_dir / f"date={date_val}"
        part_dir.mkdir(parents=True, exist_ok=True)
        fp = part_dir / "data.parquet"
        group = group.copy()
        group.to_parquet(fp, index=False)
        written += 1

    logger.info("  %s: 已写入 %d 个分区", table_name, written)


def main():
    import sys

    sys.path.insert(0, str(PROJECT_ROOT))

    from analysis_v2.data.akshare_adapter import AKShareDataSource

    logger.info("=== 宏观数据表重新拉取 ===")

    adapter = AKShareDataSource()

    for table_name in MACRO_TABLES:
        logger.info("[%s]", table_name)
        delete_table_dir(table_name)
        df = refetch_table(table_name, adapter)
        if df is not None and not df.empty:
            write_partitioned(table_name, df)
        logger.info("")

    logger.info("=== 完成 ===")


if __name__ == "__main__":
    main()
