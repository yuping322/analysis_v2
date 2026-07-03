#!/usr/bin/env python3
"""
统一的 Schema 修复 + 数据填充脚本（完整版本）

Step 1: Schema 统一（修复字段类型漂移）
Step 2: 全量数据填充（daily_basic, stk_limit_price, adj_factor）
Step 3: 数据完整性验证

用法:
  python3 scripts/data/unify_schemas_and_fill_gaps.py --preview     # 预览
  python3 scripts/data/unify_schemas_and_fill_gaps.py --fix-schemas # 修 schema
  python3 scripts/data/unify_schemas_and_fill_gaps.py --fill-data   # 填数据
  python3 scripts/data/unify_schemas_and_fill_gaps.py --validate    # 验证
  python3 scripts/data/unify_schemas_and_fill_gaps.py --all         # 全流程
"""

import os, re, sys, time, logging, json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, date, timedelta
from pathlib import Path
from typing import Any
import argparse
import shutil

import pandas as pd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"
BACKUP_DIR = PROJECT_ROOT / "data_cache" / "_backups_fix_all_schemas"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("unify_data")

TUSHARE_TOKEN = "4b33969578cd316eb788f60605711745360834aded78ac672f2a0537"

# ── Helpers ───────────────────────────────────────────────────────────────

def normalize_symbol(s: str) -> str:
    """统一 symbol 格式为 000001.SZ / 600000.SH / 688000.SH / 830000.BJ"""
    if not isinstance(s, str):
        return ""
    s = s.upper().strip()
    if s in ("", "NAN", "<NA>", "NONE", "NULL", "nan", "none"):
        return ""
    if re.match(r"^\d{6}\.(SH|SZ|BJ)$", s):
        return s
    for prefix, exch in [("SZ", ".SZ"), ("SH", ".SH"), ("BJ", ".BJ")]:
        if s.startswith(prefix) and len(s) > 2 and s[2:].isdigit():
            return s[2:].zfill(6) + exch
    m = re.match(r"^(\d{6})\.(sh|sz|bj)$", s, re.IGNORECASE)
    if m:
        return m.group(1) + "." + m.group(2).upper()
    if s.isdigit() and len(s) >= 6:
        c = s[:6]
        if c.startswith(("6", "5")):
            return c + ".SH"
        if c.startswith(("0", "3", "2")):
            return c + ".SZ"
        if c.startswith(("8", "4", "9")):
            return c + ".BJ"
    if s.endswith(".XSHE"):
        return s[:-5] + ".SZ"
    if s.endswith(".XSHG"):
        return s[:-5] + ".SH"
    logger.warning("Cannot normalize symbol: %r", s)
    return s


def get_trading_days(start="20130101", end="20260703") -> list[str]:
    """获取交易日历"""
    import tushare as ts
    ts.set_token(TUSHARE_TOKEN)
    pro = ts.pro_api(timeout=30)
    cal = pro.trade_cal(start_date=start, end_date=end)
    days = sorted(cal[cal["is_open"] == 1]["cal_date"].tolist())
    return [f"{d[:4]}-{d[4:6]}-{d[6:8]}" for d in days]


def get_existing_dates(table: str) -> set[str]:
    """获取已有分区日期"""
    tdir = DATA_DIR / table
    if not tdir.exists():
        return set()
    return {p.name.replace("date=", "") for p in tdir.iterdir()
            if p.name.startswith("date=") and p.is_dir()}


# =========================================================================
# Step 1: Schema 统一
# =========================================================================

def backup_partition(table: str, date_key: str):
    src = DATA_DIR / table / f"date={date_key}" / "data.parquet"
    if not src.exists():
        return False
    dst = BACKUP_DIR / table / date_key
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst / "data.parquet")
    return True


def fix_daily_basic_schema():
    """统一 daily_basic date 字段为 timestamp[ns]"""
    tdir = DATA_DIR / "daily_basic"
    if not tdir.exists():
        return 0, 0
    date_dirs = sorted([d for d in tdir.iterdir() if d.name.startswith("date=")])
    fixed = 0
    errors = 0
    for dd in date_dirs:
        pq_file = dd / "data.parquet"
        if not pq_file.exists():
            continue
        try:
            pf = pq.ParquetFile(pq_file)
            schema = pf.schema_arrow
            date_field = schema.field("date")
            if pa.types.is_string(date_field.type):
                table = pf.read()
                backup_partition("daily_basic", dd.name.replace("date=", ""))
                date_col = table.column("date")
                new_date = pc.strptime(date_col, format="%Y-%m-%d", unit="s")
                date_idx = schema.get_field_index("date")
                new_schema = schema.set(date_idx, pa.field("date", pa.timestamp("ns")))
                table = table.set_column(date_idx, "date", new_date)
                new_date_col = table.column("date")
                if pa.types.is_timestamp(new_date_col.type) and new_date_col.type.unit != "ns":
                    new_date = new_date_col.cast(pa.timestamp("ns"))
                    table = table.set_column(date_idx, "date", new_date)
                pq.write_table(table, str(pq_file))
                fixed += 1
            elif pa.types.is_timestamp(date_field.type) and date_field.type.unit != "ns":
                backup_partition("daily_basic", dd.name.replace("date=", ""))
                table = pf.read()
                date_idx = schema.get_field_index("date")
                new_date = table.column("date").cast(pa.timestamp("ns"))
                table = table.set_column(date_idx, "date", new_date)
                pq.write_table(table, str(pq_file))
                fixed += 1
        except Exception as e:
            logger.warning("  Error fixing %s: %s", dd.name, e)
            errors += 1
    logger.info("daily_basic schema fix: %d partitions fixed, %d errors", fixed, errors)
    return fixed, errors


def fix_cast_column_int64(table_name: str, column: str):
    """统一 double 列到 int64"""
    tdir = DATA_DIR / table_name
    if not tdir.exists():
        return 0, 0
    date_dirs = sorted([d for d in tdir.iterdir() if d.name.startswith("date=")])
    fixed = 0
    errors = 0
    for dd in date_dirs:
        pq_file = dd / "data.parquet"
        if not pq_file.exists():
            continue
        try:
            pf = pq.ParquetFile(pq_file)
            schema = pf.schema_arrow
            if column not in schema.names:
                continue
            field = schema.field(column)
            if pa.types.is_floating(field.type) and not pa.types.is_null(field.type):
                backup_partition(table_name, dd.name.replace("date=", ""))
                table = pf.read()
                col_idx = schema.get_field_index(column)
                new_col = table.column(column).cast(pa.int64())
                table = table.set_column(col_idx, column, new_col)
                pq.write_table(table, str(pq_file))
                fixed += 1
        except Exception as e:
            logger.warning("  Error fixing %s/%s/%s: %s", table_name, dd.name, column, e)
            errors += 1
    logger.info("%s/%s cast to int64: %d partitions fixed, %d errors", table_name, column, fixed, errors)
    return fixed, errors


def fix_unify_limit_time():
    """统一 limit_data 的 last_time/first_time 为 string"""
    tdir = DATA_DIR / "limit_data"
    if not tdir.exists():
        return 0, 0
    date_dirs = sorted([d for d in tdir.iterdir() if d.name.startswith("date=")])
    fixed = 0
    errors = 0
    for dd in date_dirs:
        pq_file = dd / "data.parquet"
        if not pq_file.exists():
            continue
        try:
            pf = pq.ParquetFile(pq_file)
            schema = pf.schema_arrow
            table = pf.read()
            needs_rewrite = False
            for col_name in ("last_time", "first_time"):
                if col_name not in schema.names:
                    continue
                field = schema.field(col_name)
                if pa.types.is_floating(field.type):
                    if not needs_rewrite:
                        backup_partition("limit_data", dd.name.replace("date=", ""))
                        needs_rewrite = True
                    col_idx = schema.get_field_index(col_name)
                    col_data = table.column(col_name)
                    mask = pc.is_null(col_data)
                    str_col = col_data.cast(pa.string())
                    str_col = pc.if_else(mask, pa.array([None] * len(col_data), type=pa.string()), str_col)
                    table = table.set_column(col_idx, col_name, str_col)
            if needs_rewrite:
                pq.write_table(table, str(pq_file))
                fixed += 1
        except Exception as e:
            logger.warning("  Error fixing limit_data %s: %s", dd.name, e)
            errors += 1
    logger.info("limit_data time columns fix: %d partitions, %d errors", fixed, errors)
    return fixed, errors


def fix_cast_null_to_string(table_name: str, columns: list[str]):
    """修复 null 类型的列为 string"""
    tdir = DATA_DIR / table_name
    if not tdir.exists():
        return 0, 0
    date_dirs = sorted([d for d in tdir.iterdir() if d.name.startswith("date=")])
    fixed = 0
    errors = 0
    for dd in date_dirs:
        pq_file = dd / "data.parquet"
        if not pq_file.exists():
            continue
        try:
            pf = pq.ParquetFile(pq_file)
            schema = pf.schema_arrow
            table = pf.read()
            needs_rewrite = False
            for col_name in columns:
                if col_name not in schema.names:
                    continue
                field = schema.field(col_name)
                if pa.types.is_null(field.type):
                    if not needs_rewrite:
                        backup_partition(table_name, dd.name.replace("date=", ""))
                        needs_rewrite = True
                    col_idx = schema.get_field_index(col_name)
                    str_array = pa.array([None] * len(table), type=pa.string())
                    table = table.set_column(col_idx, col_name, str_array)
            if needs_rewrite:
                pq.write_table(table, str(pq_file))
                fixed += 1
        except Exception as e:
            logger.warning("  Error fixing %s/%s: %s", table_name, dd.name, e)
            errors += 1
    logger.info("%s null->string fix: %d partitions, %d errors", table_name, fixed, errors)
    return fixed, errors


def fix_cast_null_to_double(table_name: str, column: str):
    """修复 null 类型的列为 double"""
    tdir = DATA_DIR / table_name
    if not tdir.exists():
        return 0, 0
    date_dirs = sorted([d for d in tdir.iterdir() if d.name.startswith("date=")])
    fixed = 0
    errors = 0
    for dd in date_dirs:
        pq_file = dd / "data.parquet"
        if not pq_file.exists():
            continue
        try:
            pf = pq.ParquetFile(pq_file)
            schema = pf.schema_arrow
            table = pf.read()
            needs_rewrite = False
            if column in schema.names:
                field = schema.field(column)
                if pa.types.is_null(field.type):
                    if not needs_rewrite:
                        backup_partition(table_name, dd.name.replace("date=", ""))
                        needs_rewrite = True
                    col_idx = schema.get_field_index(column)
                    dbl_array = pa.array([None] * len(table), type=pa.float64())
                    table = table.set_column(col_idx, column, dbl_array)
            if needs_rewrite:
                pq.write_table(table, str(pq_file))
                fixed += 1
        except Exception as e:
            logger.warning("  Error fixing %s/%s/%s: %s", table_name, dd.name, column, e)
            errors += 1
    logger.info("%s/%s null->double fix: %d partitions, %d errors", table_name, column, fixed, errors)
    return fixed, errors


def fix_unify_industry_daily():
    """统一 industry_daily: industry_code string, volume int64"""
    tdir = DATA_DIR / "industry_daily"
    if not tdir.exists():
        return 0, 0
    date_dirs = sorted([d for d in tdir.iterdir() if d.name.startswith("date=")])
    fixed = 0
    errors = 0
    for dd in date_dirs:
        pq_file = dd / "data.parquet"
        if not pq_file.exists():
            continue
        try:
            pf = pq.ParquetFile(pq_file)
            schema = pf.schema_arrow
            table = pf.read()
            needs_rewrite = False
            if "industry_code" in schema.names:
                field = schema.field("industry_code")
                if pa.types.is_floating(field.type):
                    if not needs_rewrite:
                        backup_partition("industry_daily", dd.name.replace("date=", ""))
                        needs_rewrite = True
                    col_idx = schema.get_field_index("industry_code")
                    float_col = table.column("industry_code")
                    mask = pc.is_null(float_col)
                    int_col = float_col.cast(pa.int64())
                    str_col = int_col.cast(pa.string())
                    str_col = pc.if_else(mask, pa.array([None] * len(table), type=pa.string()), str_col)
                    table = table.set_column(col_idx, "industry_code", str_col)
            if "volume" in schema.names:
                field = schema.field("volume")
                if pa.types.is_floating(field.type):
                    if not needs_rewrite:
                        backup_partition("industry_daily", dd.name.replace("date=", ""))
                        needs_rewrite = True
                    col_idx = schema.get_field_index("volume")
                    vol_col = table.column("volume")
                    int_col = vol_col.cast(pa.int64())
                    table = table.set_column(col_idx, "volume", int_col)
            if needs_rewrite:
                pq.write_table(table, str(pq_file))
                fixed += 1
        except Exception as e:
            logger.warning("  Error fixing industry_daily %s: %s", dd.name, e)
            errors += 1
    logger.info("industry_daily fix: %d partitions, %d errors", fixed, errors)
    return fixed, errors


def fix_schemas():
    """Run all schema fixes"""
    logger.info("=" * 60)
    logger.info("Step 1: Schema 统一")
    logger.info("=" * 60)
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    f, e = fix_daily_basic_schema()
    results["daily_basic_date"] = {"fixed": f, "errors": e}
    f, e = fix_cast_column_int64("block_trade", "rank")
    results["block_trade_rank"] = {"fixed": f, "errors": e}
    f, e = fix_unify_limit_time()
    results["limit_data_time"] = {"fixed": f, "errors": e}
    f, e = fix_cast_null_to_string("limit_up_pool", ["limit_reason", "last_limit_time", "first_limit_time", "name"])
    results["limit_up_pool_strings"] = {"fixed": f, "errors": e}
    f, e = fix_unify_industry_daily()
    results["industry_daily"] = {"fixed": f, "errors": e}
    f, e = fix_cast_null_to_double("cpi_data", "cpi_yoy")
    results["cpi_data_cpi_yoy"] = {"fixed": f, "errors": e}
    total_fixed = sum(r["fixed"] for r in results.values())
    total_errors = sum(r["errors"] for r in results.values())
    logger.info("\nSchema fix complete: %d partitions fixed, %d errors", total_fixed, total_errors)
    logger.info("Backups saved in: %s", BACKUP_DIR)
    return total_errors == 0


# =========================================================================
# Step 2: 数据填充
# =========================================================================

def fill_daily_basic(workers: int = 4) -> bool:
    """全量补全 daily_basic: 从 2018-01-01 到 2026-07-03"""
    logger.info("\n" + "=" * 60)
    logger.info("Fill daily_basic via tushare (2018-01-01 -> 2026-07-03)")
    logger.info("=" * 60)

    import tushare as ts
    ts.set_token(TUSHARE_TOKEN)
    pro = ts.pro_api(timeout=60)

    # Only target 2018-01-01 onwards (that's when daily_basic data starts)
    all_days = get_trading_days("20180101", "20260703")
    existing = get_existing_dates("daily_basic")
    missing = sorted(set(all_days) - existing)
    logger.info("daily_basic: %d existing, %d missing (from 2018)", len(existing), len(missing))

    if not missing:
        logger.info("daily_basic: already complete!")
        return True

    # Tushare daily_basic can do bulk by date range
    # Group into monthly batches for API efficiency
    batches = []
    current_batch = []
    for d in missing:
        current_batch.append(d)
        if len(current_batch) >= 63:  # ~3 months
            batches.append(current_batch)
            current_batch = []
    if current_batch:
        batches.append(current_batch)

    logger.info("Processing %d dates in %d batches with %d workers", len(missing), len(batches), workers)
    total_written = 0
    batch_errors = 0

    def process_batch(batch_dates):
        import tushare as ts2
        ts2.set_token(TUSHARE_TOKEN)
        p = ts2.pro_api(timeout=60)
        start = batch_dates[0].replace("-", "")
        end = batch_dates[-1].replace("-", "")
        local_written = 0
        try:
            df = p.daily_basic(start_date=start, end_date=end)
            if df is None or df.empty:
                return 0
            df = df.rename(columns={"ts_code": "symbol", "trade_date": "date"})
            df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
            df = df.dropna(subset=["date"])

            out = pd.DataFrame()
            out["symbol"] = df["symbol"].astype(str).map(normalize_symbol)
            out["date"] = df["date"]
            field_map = {
                "pe_ttm": "pe_ttm", "pb": "pb", "ps_ttm": "ps_ttm",
                "dv_ratio": "dv_ratio", "dv_ttm": "dv_ttm",
                "total_mv": "total_mv", "circ_mv": "circ_mv",
                "turnover_rate": "turnover_rate", "turnover_rate_f": "turnover_rate_f",
                "volume_ratio": "volume_ratio",
                "total_share": "total_share", "float_share": "float_share",
                "free_share": "free_share",
            }
            for tcol, outcol in field_map.items():
                if tcol in df.columns:
                    out[outcol] = pd.to_numeric(df[tcol], errors="coerce")
                else:
                    out[outcol] = None
            out["pe_lyr"] = None
            out["pcf_ttm"] = None
            out = out.dropna(subset=["symbol"])
            out = out[out["symbol"] != ""]
            if out.empty:
                return 0

            tdir = DATA_DIR / "daily_basic"
            for date_key, grp in out.groupby(out["date"].dt.strftime("%Y-%m-%d")):
                pdir = tdir / f"date={date_key}"
                pdir.mkdir(parents=True, exist_ok=True)
                write_df = grp.drop(columns=["date"])
                write_df.to_parquet(pdir / "data.parquet", index=False)
                local_written += len(write_df)
            time.sleep(0.5)
            return local_written
        except Exception as e:
            logger.warning("  Batch %s - %s error: %s", start, end, e)
            return -1

    with ThreadPoolExecutor(max_workers=min(workers, 2)) as pool:
        futures = {pool.submit(process_batch, b): b for b in batches}
        for future in as_completed(futures):
            result = future.result()
            if result < 0:
                batch_errors += 1
            else:
                total_written += result
            progress = sum(1 for f in futures if f.done())
            logger.info("  daily_basic: %d/%d batches, %d rows written",
                        progress, len(batches), total_written)

    logger.info("daily_basic fill complete: %d rows written, %d batch errors", total_written, batch_errors)
    return batch_errors == 0


def fill_stk_limit_price(workers: int = 4) -> bool:
    """补全 stk_limit_price: 所有交易日"""
    logger.info("\n" + "=" * 60)
    logger.info("Fill stk_limit_price via tushare (all trading days)")
    logger.info("=" * 60)

    import tushare as ts
    ts.set_token(TUSHARE_TOKEN)
    pro = ts.pro_api(timeout=60)

    all_days = get_trading_days("20130101", "20260703")
    existing = get_existing_dates("stk_limit_price")
    missing = sorted(set(all_days) - existing)
    logger.info("stk_limit_price: %d existing, %d missing", len(existing), len(missing))

    if not missing:
        logger.info("stk_limit_price: already complete!")
        return True

    # stk_limit API takes single trade_date, so process each day
    # But we can parallelize
    total_written = 0
    batch_errors = 0

    def process_single_day(date_str: str):
        import tushare as ts2
        ts2.set_token(TUSHARE_TOKEN)
        p = ts2.pro_api(timeout=60)
        ts_date = date_str.replace("-", "")
        try:
            df = p.stk_limit(trade_date=ts_date)
            if df is not None and not df.empty:
                out = pd.DataFrame()
                out["symbol"] = df["ts_code"].astype(str).map(normalize_symbol)
                out["date"] = pd.to_datetime(date_str)
                out["limit_up_price"] = pd.to_numeric(df["up_limit"], errors="coerce")
                out["limit_down_price"] = pd.to_numeric(df["down_limit"], errors="coerce")
                out = out.dropna(subset=["symbol"])
                out = out[out["symbol"] != ""]
                if not out.empty:
                    pdir = DATA_DIR / "stk_limit_price" / f"date={date_str}"
                    pdir.mkdir(parents=True, exist_ok=True)
                    write_df = out.drop(columns=["date"])
                    write_df.to_parquet(pdir / "data.parquet", index=False)
                    return len(write_df)
            time.sleep(0.3)
            return 0
        except Exception as e:
            logger.warning("  stk_limit %s error: %s", date_str, e)
            return -1

    tdir = DATA_DIR / "stk_limit_price"
    tdir.mkdir(parents=True, exist_ok=True)

    # Only fill the first 2000 days (stk_limit returns large data per day)
    fill_days = missing  # all of them
    logger.info("Processing %d days with %d workers", len(fill_days), workers)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_single_day, d): d for d in fill_days}
        for future in as_completed(futures):
            result = future.result()
            if result < 0:
                batch_errors += 1
            elif result > 0:
                total_written += result
            progress = sum(1 for f in futures if f.done())
            if progress % 100 == 0:
                logger.info("  stk_limit: %d/%d days, %d rows", progress, len(fill_days), total_written)

    logger.info("stk_limit_price fill complete: %d rows written", total_written)
    return batch_errors == 0


def fill_adj_factor(workers: int = 4) -> bool:
    """补全 adj_factor 从 2020 起缺失的日期"""
    logger.info("\n" + "=" * 60)
    logger.info("Fill adj_factor via tushare")
    logger.info("=" * 60)

    import tushare as ts
    ts.set_token(TUSHARE_TOKEN)
    pro = ts.pro_api(timeout=60)

    all_days = get_trading_days("20200101", "20260703")
    existing = get_existing_dates("adj_factor")
    missing = sorted(set(all_days) - existing)
    logger.info("adj_factor: %d existing, %d missing", len(existing), len(missing))

    if not missing:
        logger.info("adj_factor: already complete!")
        return True

    # Group into larger batches since adj_factor returns per date
    batches = [missing[i:i + 30] for i in range(0, len(missing), 30)]
    total_written = 0

    def process_batch(batch_dates):
        import tushare as ts2
        ts2.set_token(TUSHARE_TOKEN)
        p = ts2.pro_api(timeout=60)
        local_written = 0
        for date_str in batch_dates:
            ts_date = date_str.replace("-", "")
            try:
                df = p.adj_factor(trade_date=ts_date)
                if df is not None and not df.empty:
                    out = pd.DataFrame()
                    out["symbol"] = df["ts_code"].astype(str).map(normalize_symbol)
                    out["date"] = pd.to_datetime(date_str)
                    out["adj_factor"] = pd.to_numeric(df["adj_factor"], errors="coerce")
                    out = out.dropna(subset=["symbol", "adj_factor"])
                    out = out[out["symbol"] != ""]
                    if not out.empty:
                        pdir = DATA_DIR / "adj_factor" / f"date={date_str}"
                        pdir.mkdir(parents=True, exist_ok=True)
                        write_df = out.drop(columns=["date"])
                        write_df.to_parquet(pdir / "data.parquet", index=False)
                        local_written += len(write_df)
                time.sleep(0.3)
            except Exception as e:
                logger.warning("  adj_factor %s error: %s", date_str, e)
        return local_written

    tdir = DATA_DIR / "adj_factor"
    tdir.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process_batch, b): b for b in batches}
        for future in as_completed(futures):
            result = future.result()
            total_written += result
            progress = sum(1 for f in futures if f.done())
            logger.info("  adj_factor: %d/%d batches, %d rows", progress, len(batches), total_written)

    logger.info("adj_factor fill complete: %d rows written", total_written)
    return True


def fill_data():
    """Fill all critical data gaps"""
    ok1 = fill_stk_limit_price(workers=2)
    ok2 = fill_daily_basic(workers=2)
    ok3 = fill_adj_factor(workers=2)
    return ok1 and ok2 and ok3


# =========================================================================
# Step 3: 验证
# =========================================================================

def validate_all():
    """验证所有数据集完整性"""
    logger.info("\n" + "=" * 60)
    logger.info("Step 3: 数据完整性验证")
    logger.info("=" * 60)

    all_days = set(get_trading_days())

    tables_to_check = [
        "stock_daily", "index_daily", "daily_basic", "stk_limit_price",
        "adj_factor", "block_trade", "dragon_tiger", "limit_data",
        "limit_up_pool", "limit_down_pool", "margin_trading", "money_flow",
        "north_holdings", "north_money", "stock_valuation", "stock_weekly",
        "stock_monthly", "industry_daily", "etf_hist",
    ]

    results = {}
    for table in tables_to_check:
        existing = get_existing_dates(table)
        # Calculate reasonable coverage
        if existing:
            sorted_ex = sorted(existing)
            # Use the actual start/end dates for coverage calc
            start_date = sorted_ex[0]
            end_date = sorted_ex[-1]
            full_range = set(d for d in all_days if start_date <= d <= end_date)
            coverage_pct = len(existing) / len(full_range) * 100 if full_range else 0
        else:
            coverage_pct = 0
            sorted_ex = []

        # Check schema consistency
        schema_issues = 0
        tdir = DATA_DIR / table
        if tdir.exists():
            date_dirs = sorted([d for d in tdir.iterdir() if d.name.startswith("date=")])
            ref_schema = None
            for dd in date_dirs:
                pq_file = dd / "data.parquet"
                if not pq_file.exists():
                    continue
                try:
                    schema = pq.ParquetFile(pq_file).schema_arrow
                    field_types = {f.name: str(f.type) for f in schema}
                    if ref_schema is None:
                        ref_schema = field_types
                    elif field_types != ref_schema:
                        schema_issues += 1
                except Exception:
                    schema_issues += 1

        results[table] = {
            "partitions": len(existing),
            "coverage_pct": round(coverage_pct, 1),
            "schema_issues": schema_issues,
            "range": f"{sorted_ex[0] if sorted_ex else 'N/A'} -> {sorted_ex[-1] if sorted_ex else 'N/A'}",
        }

    print()
    header = f"{'Table':<25} {'Partitions':<10} {'Coverage%':<12} {'Schema':<10} {'Range'}"
    print(header)
    print("-" * len(header) + 50)
    for table, info in sorted(results.items()):
        schema_str = f"{info['schema_issues']} issues" if info['schema_issues'] > 0 else "OK"
        print(f"{table:<25} {info['partitions']:<10} {info['coverage_pct']:<12.1f} {schema_str:<10} {info['range']}")

    return results


# =========================================================================
# Main
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="Unify schemas and fill data gaps")
    parser.add_argument("--all", action="store_true", help="Run all steps")
    parser.add_argument("--preview", action="store_true", help="Preview only")
    parser.add_argument("--fix-schemas", action="store_true", help="Fix schema inconsistencies")
    parser.add_argument("--fill-data", action="store_true", help="Fill data gaps")
    parser.add_argument("--validate", action="store_true", help="Validate data")
    parser.add_argument("--workers", type=int, default=4, help="Concurrent workers")
    args = parser.parse_args()

    if args.preview:
        print("Run --validate to check current state after schema fixes.")
        return

    if args.all or args.fix_schemas:
        fix_schemas()
    if args.all or args.fill_data:
        fill_data()
    if args.all or args.validate:
        validate_all()

    if not any([args.preview, args.all, args.fix_schemas, args.fill_data, args.validate]):
        print("Usage: see --help")


if __name__ == "__main__":
    main()
