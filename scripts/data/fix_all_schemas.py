#!/usr/bin/env python3
"""
全面修复 analysis_v2/data_cache/market_data 下的 Parquet schema 不一致问题。

覆盖表 & 问题：
  - north_money (3 schemas): 裁剪 32 个文件多余的 tushare 列 → 7 列
  - bond_yield (2 schemas): 裁剪 1699 个文件多余的列 → 5 列
  - block_trade (3 schemas): 统一列顺序、裁剪无用列
  - stock_daily (3 schemas): 将 2158 个空文件统一为 15 列 schema
  - limit_data (2 schemas): 统一列顺序
  - limit_up_pool (3 schemas): 统一列顺序、裁剪空文件
  - limit_up_pool_enriched (3 schemas): 中文列名 → 英文
  - market_spot (2 schemas): 统一为 11 列
  - stock_valuation (1 个空文件): 统一为 15 列

用法: python3 scripts/data/fix_all_schemas.py [--dry-run]
"""

from __future__ import annotations

import glob
import os
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ── 路径 ──────────────────────────────────────────────────────────
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE_DIR = os.path.join(PROJECT_DIR, "data_cache")
MARKET_DATA_DIR = os.path.join(CACHE_DIR, "market_data")
BACKUP_DIR = os.path.join(CACHE_DIR, "_backups_fix_all_schemas")
DRY_RUN = "--dry-run" in sys.argv

# ── 期望的列名（以 schema 定义为准）─────────────────────────────
EXPECTED_COLS = {
    # daily 层
    "north_money": ["date", "net_inflow", "sh_north_net_inflow", "sz_north_net_inflow",
                     "north_net_inflow", "south_net_inflow", "_source"],
    "bond_yield": ["date", "yield_1y", "yield_5y", "yield_10y", "yield_30y"],
    "stock_daily": ["symbol", "date", "open", "high", "low", "close", "pre_close",
                     "change", "change_pct", "amplitude", "volume", "amount",
                     "turnover_rate", "adjust", "_source"],
    "stock_valuation": ["symbol", "date", "pe_ratio", "pb_ratio", "ps_ratio",
                         "pcf_ratio", "peg_ratio", "market_cap",
                         "circulating_market_cap", "total_shares",
                         "circulating_shares", "dv_ratio", "dv_ttm",
                         "turnover_ratio", "_source"],
    "block_trade": ["symbol", "date", "price", "close", "change_pct", "volume",
                     "amount", "amount_to_float_ratio", "trade_count",
                     "premium_rate", "buyer_broker", "seller_broker", "rank", "name"],
    "limit_data": ["date", "symbol", "limit_type", "limit_times", "first_time",
                    "last_time", "open_times", "turnover_rate", "float_mkt_cap", "_source"],
    "limit_up_pool": ["date", "symbol", "name", "first_limit_time", "last_limit_time",
                       "limit_times", "open_times", "turnover_rate", "float_mkt_cap",
                       "limit_reason", "pool_type", "_source"],
    "limit_up_pool_enriched": ["rank", "symbol", "name", "change_pct", "close",
                                "limit_up_price", "amount", "float_mkt_cap",
                                "total_market_cap", "turnover_rate", "speed",
                                "amplitude", "yesterday_limit_time",
                                "yesterday_limit_times", "limit_stats_str", "industry"],
    "market_spot": ["symbol", "date", "close", "change_pct", "volume", "amount",
                     "market_cap", "circulating_market_cap", "pe_ratio", "pb_ratio",
                     "turnover_rate"],
    # quarterly 层需要单独检查
}

# ── 中文列名 → 英文映射（补充）───────────────────────────────────
CN_TO_EN = {
    "封板资金": "limit_up_capital",
    "首次封板时间": "first_limit_time",
    "最后封板时间": "last_limit_time",
    "炸板次数": "open_times",
    "连板数": "limit_times",
    # limit_up_pool_enriched 特有的
    "涨速": "speed",
    "昨日封板时间": "yesterday_limit_time",
    "昨日连板数": "yesterday_limit_times",
}

# ── 清理列配置（要删除的列）──────────────────────────────────────────
DROP_COLS = {
    "bond_yield": {
        "yield_cn_2y", "yield_cn_5y", "yield_cn_10y", "yield_cn_30y",
        "yield_cn_spread_10_2", "cn_gdp_yoy", "yield_us_2y", "yield_us_5y",
        "yield_us_10y", "yield_us_30y", "yield_us_spread_10_2", "us_gdp_yoy",
    },
    "block_trade": {
        "ts_code", "trade_date", "vol", "buyer", "seller",
    },
    "north_money": {
        "trade_date", "ggt_ss", "ggt_sz", "hgt", "sgt", "north_money", "south_money",
    },
    "market_spot": {
        "rank", "name", "change", "amplitude", "high", "low", "open",
        "prev_close", "volume_ratio", "speed", "change_5min", "change_60d", "change_ytd",
    },
}

# ── 列映射（重命名）───────────────────────────────────────────────
RENAME_MAP = {
    "stock_daily": {"pct_chg": "change_pct", "outstanding_share": None},
}


def timestamp() -> str:
    return datetime.now().strftime("%H:%M:%S")


def log(msg: str) -> None:
    print(f"[{timestamp()}] {msg}")


def backup_file(src: str) -> None:
    """备份文件到备份目录。"""
    if DRY_RUN:
        return
    rel = os.path.relpath(src, CACHE_DIR)
    dst = os.path.join(BACKUP_DIR, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


def atomic_write(df: pd.DataFrame, path: str) -> None:
    """原子写入 parquet。"""
    if DRY_RUN:
        return
    tmp = path + ".tmp"
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def normalize_file(filepath: str, expected_cols: list[str],
                   drop_set: set[str] | None = None,
                   rename_map: dict[str, str | None] | None = None) -> bool:
    """规范化单个 parquet 文件的列。
    
    Returns: True if the file was changed, False otherwise.
    """
    try:
        pf = pq.ParquetFile(filepath)
        actual_cols = list(pf.schema.names)
    except Exception as e:
        log(f"  ERROR reading {filepath}: {e}")
        return False

    # 如果已经符合期望，跳过
    if actual_cols == expected_cols:
        return False

    # 如果是空文件（0行），重建为期望 schema
    if pf.metadata.num_rows == 0:
        df = pd.DataFrame({c: pd.Series(dtype=EXPECTED_COLS_DTYPE.get(c, "float64"))
                          for c in expected_cols})
        backup_file(filepath)
        atomic_write(df, filepath)
        return True

    df = pf.read()
    df = df.to_pandas()
    changed = False

    # 列重命名
    if rename_map:
        for old, new in rename_map.items():
            if old in df.columns:
                if new is None:
                    # 删除列
                    df = df.drop(columns=[old])
                else:
                    df = df.rename(columns={old: new})
                changed = True

    # 中文列名 → 英文
    for cn, en in CN_TO_EN.items():
        if cn in df.columns:
            df = df.rename(columns={cn: en})
            changed = True

    # 删除不需要的列
    if drop_set:
        cols_to_drop = [c for c in df.columns if c in drop_set]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)
            changed = True

    # 补全缺失列
    missing = [c for c in expected_cols if c not in df.columns]
    if missing:
        for c in missing:
            df[c] = EXPECTED_COLS_DTYPE.get(c, float("nan"))
        changed = True

    # 裁剪到期望列
    if sorted(df.columns.tolist()) != sorted(expected_cols):
        # Try to reorder
        pass

    # 只保留期望列并排序
    available = [c for c in expected_cols if c in df.columns]
    df = df[available]
    
    # 修复 _source 列
    if "_source" in expected_cols and "_source" in df.columns:
        df["_source"] = df["_source"].fillna("normalized")
    
    # 确保 date 列是 datetime
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])

    if changed or available != actual_cols:
        backup_file(filepath)
        atomic_write(df, filepath)
        return True

    return False


# ── 数据类型映射 ──────────────────────────────────────────────────
EXPECTED_COLS_DTYPE = {
    "date": "datetime64[ns]",
    "symbol": "string",
    "_source": "string",
    "adjust": "string",
    "name": "string",
    "limit_type": "string",
    "first_time": "string",
    "last_time": "string",
    "limit_reason": "string",
    "pool_type": "string",
    "buyer_broker": "string",
    "seller_broker": "string",
    "rank": "int64",
    "trade_count": "int64",
    "limit_times": "int64",
    "open_times": "int64",
}


def fix_table(table: str, layer: str = "daily") -> dict:
    """修复指定表的所有 schema 不一致。"""
    base = os.path.join(MARKET_DATA_DIR, layer, table)
    if not os.path.isdir(base):
        log(f"  SKIP: {layer}/{table} not found")
        return {"table": table, "total": 0, "fixed": 0, "skipped": 0, "errors": 0}

    parquet_files = sorted(glob.glob(os.path.join(base, "**", "*.parquet"), recursive=True))
    if not parquet_files:
        return {"table": table, "total": 0, "fixed": 0, "skipped": 0, "errors": 0}

    expected_cols = EXPECTED_COLS.get(table, [])
    drop_set = DROP_COLS.get(table, None)
    rename_map = RENAME_MAP.get(table, None)

    if not expected_cols:
        log(f"  SKIP: no expected cols defined for {table}")
        return {"table": table, "total": 0, "fixed": 0, "skipped": 0, "errors": 0}

    fixed = 0
    errors = 0
    skipped = 0

    for fp in parquet_files:
        try:
            if normalize_file(fp, expected_cols, drop_set, rename_map):
                fixed += 1
            else:
                skipped += 1
        except Exception as e:
            log(f"  ERROR {fp}: {e}")
            errors += 1

    result = {"table": table, "total": len(parquet_files), "fixed": fixed,
              "skipped": skipped, "errors": errors}
    if fixed > 0:
        log(f"  {table}: {fixed} fixed, {skipped} skipped, {errors} errors ({len(parquet_files)} total)")
    else:
        log(f"  {table}: all {len(parquet_files)} files already consistent")
    return result


def fix_quarterly_table(table: str) -> dict:
    """修复季度表的 schema 一致性问题。
    
    季度表的列名可能以 end_date 或 report_date 命名，统一检查。
    """
    base = os.path.join(MARKET_DATA_DIR, "quarterly", table)
    if not os.path.isdir(base):
        log(f"  SKIP: quarterly/{table} not found")
        return {"table": table, "total": 0, "fixed": 0, "skipped": 0, "errors": 0}

    # 对于季度表，先收集所有 partition，检查每个 partition 内的 schema 一致性
    partitions = sorted([d for d in os.listdir(base) if d.startswith("date=") or d.startswith("report_date=") or d.startswith("end_date=")])
    
    total = 0
    fixed = 0
    errors = 0
    
    for part in partitions:
        pp = os.path.join(base, part)
        files = sorted(glob.glob(os.path.join(pp, "*.parquet")))
        total += len(files)
        
        # Get expected cols from first file
        if not files:
            continue
        
        try:
            pf = pq.ParquetFile(files[0])
            expected_order = list(pf.schema.names)
        except:
            errors += 1
            continue
        
        for fp in files[1:]:
            try:
                pf2 = pq.ParquetFile(fp)
                if list(pf2.schema.names) != expected_order:
                    # Rewrite to match first file's schema
                    df = pf2.read().to_pandas()
                    # Reorder columns
                    df = df[[c for c in expected_order if c in df.columns]]
                    backup_file(fp)
                    atomic_write(df, fp)
                    fixed += 1
            except Exception as e:
                log(f"  ERROR {fp}: {e}")
                errors += 1
    
    if fixed > 0:
        log(f"  quarterly/{table}: {fixed} fixed, {total-fixed-errors} ok, {errors} err")
    else:
        log(f"  quarterly/{table}: all {total} files consistent")
    
    return {"table": table, "total": total, "fixed": fixed, "skipped": total - fixed - errors, "errors": errors}


def main():
    log(f"Starting schema fix script (DRY_RUN={DRY_RUN})")

    if not DRY_RUN:
        os.makedirs(BACKUP_DIR, exist_ok=True)
        log(f"Backups will be stored in: {BACKUP_DIR}")

    results = []

    # ===== 1. Daily 层问题表 =====
    tables_to_fix = [
        "north_money",
        "bond_yield",
        "stock_daily",
        "stock_valuation",
        "block_trade",
        "limit_data",
        "limit_up_pool",
        "limit_up_pool_enriched",
        "market_spot",
    ]

    for table in tables_to_fix:
        result = fix_table(table, "daily")
        results.append(result)

    # ===== 2. Quarterly 层 =====
    quarterly_tables = [
        "financial_balance", "financial_cashflow", "financial_income",
        "finance_indicators", "analyst_forecast", "institution_holdings",
        "shareholder", "top_shareholders", "top10_float_shareholders", "goodwill",
    ]
    for table in quarterly_tables:
        result = fix_quarterly_table(table)
        results.append(result)

    # ===== 总结 =====
    total_fixed = sum(r["fixed"] for r in results)
    total_files = sum(r["total"] for r in results)
    total_errors = sum(r["errors"] for r in results)
    
    log("=" * 60)
    log(f"Summary: {total_fixed} files fixed, {total_files} total, {total_errors} errors")
    
    # 列出每个表的结果
    for r in results:
        status = "✅" if r["fixed"] == 0 and r["errors"] == 0 else "⚠️" if r["fixed"] > 0 else "❌" if r["errors"] > 0 else "✅"
        log(f"  {status} {r['table']:35s}: {r['fixed']:5d} fixed, {r['errors']:5d} errors ({r['total']:5d} files)")


if __name__ == "__main__":
    main()
