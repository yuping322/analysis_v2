#!/usr/bin/env python3
"""批量补全 daily_basic + stk_limit_price

用 tushare 批量下载、规范化列名、写入正确分区格式。

用法:
  # 预览缺失日期
  python3 scripts/data/fill_all_tushare_batch.py --preview
  # 执行填充（默认 concurrent）
  python3 scripts/data/fill_all_tushare_batch.py [--workers 4]
  # 只处理某个表
  python3 scripts/data/fill_all_tushare_batch.py --table daily_basic
  python3 scripts/data/fill_all_tushare_batch.py --table stk_limit_price
"""

import os, re, sys, time, logging
from analysis_v2.core.config import TUSHARE_TOKEN
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, date
from pathlib import Path
from typing import Any

import pandas as pd
import numpy as np
from analysis_v2.core.field_mapping import normalize_symbol


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"
TOKEN = "4b33969578cd316eb788f60605711745360834aded78ac672f2a0537"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    stream=sys.stderr,
)
logger = logging.getLogger("fill_tushare")


def _normalize_symbol(s):
    if not isinstance(s, str):
        return ""
    s = s.upper().strip()
    if s in ("", "NAN", "<NA>", "NONE", "NULL"):
        return ""
    # Already correct format
    if re.match(r"^\d{6}\.(SH|SZ|BJ)$", s):
        return s
    # SZ000001 -> 000001.SZ
    for prefix, exch in [("SZ", ".SZ"), ("SH", ".SH"), ("BJ", ".BJ")]:
        if s.startswith(prefix) and s[2:].isdigit():
            return s[2:].zfill(6) + exch
    # 000001.SZ (ensure uppercase)
    m = re.match(r"^(\d{6})\.(sh|sz|bj)$", s, re.IGNORECASE)
    if m:
        return m.group(1) + "." + m.group(2).upper()
    # Pure digit
    if s.isdigit() and len(s) >= 6:
        c = s[:6]
        if c.startswith(("6", "5")):
            return c + ".SH"
        if c.startswith(("0", "3", "2")):
            return c + ".SZ"
        if c.startswith(("8", "4", "9")):
            return c + ".BJ"
    # XSHE/XSHG suffixes
    if s.endswith(".XSHE"):
        return s[:-5] + ".SZ"
    if s.endswith(".XSHG"):
        return s[:-5] + ".SH"
    logger.warning("Cannot normalize symbol: %r", s)
    return s


def get_trading_days(pro) -> list[str]:
    """获取交易日历，返回 YYYY-MM-DD 列表"""
    cal = pro.trade_cal(start_date="20130101", end_date="20260703")
    days = sorted(cal[cal["is_open"] == 1]["cal_date"].tolist())
    return [f"{d[:4]}-{d[4:6]}-{d[6:8]}" for d in days]


def get_table_dir(table: str) -> Path:
    p = DATA_DIR / table
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_existing_dates(table: str) -> set[str]:
    tdir = get_table_dir(table)
    return {p.name.replace("date=", "") for p in tdir.iterdir()
            if p.name.startswith("date=") and p.is_dir()}


def write_partition(df: pd.DataFrame, table: str):
    """写入分区 parquet，按 schema 规范化列"""
    tdir = get_table_dir(table)

    if table == "daily_basic":
        # Schema columns (from core/schemas/daily.py)
        schema_cols = [
            "symbol", "date",
            "pe_ttm", "pe_lyr", "pb", "ps_ttm", "pcf_ttm",
            "dv_ratio", "dv_ttm",
            "total_mv", "circ_mv",
            "turnover_rate", "turnover_rate_f", "volume_ratio",
            "total_share", "float_share", "free_share",
        ]
    elif table == "stk_limit_price":
        schema_cols = ["symbol", "date", "limit_up_price", "limit_down_price"]
    else:
        schema_cols = list(df.columns)

    for col in schema_cols:
        if col not in df.columns:
            df[col] = None

    # Keep only schema columns
    keep = [c for c in schema_cols if c in df.columns]
    df = df[keep].copy()

    # Normalize date
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date

    # Drop rows with invalid dates
    df = df.dropna(subset=["date"])
    if df.empty:
        return 0

    # Normalize symbols
    df["symbol"] = df["symbol"].astype(str).map(normalize_symbol)
    df = df[df["symbol"] != ""]

    # Write by partition
    written = 0
    for date_key, grp in df.groupby(df["date"].astype(str)):
        pdir = tdir / f"date={date_key}"
        pdir.mkdir(parents=True, exist_ok=True)
        out = grp.drop(columns=["date"])
        out.to_parquet(pdir / "data.parquet", index=False)
        written += len(out)
    return written


def fetch_date_batch(trade_dates: list[str], offset: int, batch_size: int):
    """Fetch a batch of dates and write them."""
    import tushare as ts
    ts.set_token(TOKEN)
    pro = ts.pro_api(timeout=60)

    batch = trade_dates[offset:offset + batch_size]
    start = batch[0].replace("-", "")
    end = batch[-1].replace("-", "")

    results = {}
    for date_str in batch:
        # Process one date at a time (tushare daily_basic and stk_limit both support single date)
        ts_date = date_str.replace("-", "")
        results[date_str] = {"daily_basic": None, "stk_limit_price": None}
    return results


def fetch_fill_daily_basic(pro, missing_dates: list[str], workers: int = 4) -> int:
    """填充 daily_basic 缺失日期，每次批量调用 3 个月"""
    total = 0

    # Group into 3-month batches for efficient API calls
    batch_size = 63  # ~3 trading months
    batches = [missing_dates[i:i+batch_size] for i in range(0, len(missing_dates), batch_size)]

    def process_batch(batch):
        import tushare as ts
        ts.set_token(TOKEN)
        p = ts.pro_api(timeout=60)

        start = batch[0].replace("-", "")
        end = batch[-1].replace("-", "")
        local_total = 0
        try:
            df = p.daily_basic(start_date=start, end_date=end)
            if df is None or df.empty:
                return 0

            df = df.rename(columns={
                "ts_code": "symbol",
                "trade_date": "date",
            })
            df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce").dt.date
            df = df.dropna(subset=["date"])

            # Build schema-compatible columns
            out = pd.DataFrame()
            out["symbol"] = df["symbol"].astype(str).map(normalize_symbol)
            out["date"] = df["date"]

            # Map fields from tushare to schema
            field_map = {
                "pe_ttm": "pe_ttm", "pb": "pb", "ps_ttm": "ps_ttm",
                "dv_ratio": "dv_ratio", "dv_ttm": "dv_ttm",
                "total_mv": "total_mv", "circ_mv": "circ_mv",
                "turnover_rate": "turnover_rate", "turnover_rate_f": "turnover_rate_f",
                "volume_ratio": "volume_ratio",
                "total_share": "total_share", "float_share": "float_share",
                "free_share": "free_share",
            }
            for tushare_col, schema_col in field_map.items():
                if tushare_col in df.columns:
                    out[schema_col] = pd.to_numeric(df[tushare_col], errors="coerce")

            # Schema fields not available from tushare -> NaN
            out["pe_lyr"] = None
            out["pcf_ttm"] = None

            out = out.dropna(subset=["symbol"])
            out = out[out["symbol"] != ""]

            # Write partitioned
            for date_key, grp in out.groupby(out["date"].astype(str)):
                tdir = get_table_dir("daily_basic")
                pdir = tdir / f"date={date_key}"
                pdir.mkdir(parents=True, exist_ok=True)
                grp_out = grp.drop(columns=["date"])
                grp_out.to_parquet(pdir / "data.parquet", index=False)
                local_total += len(grp_out)

            logger.info("  daily_basic batch %s..%s: %d rows", start, end, local_total)
        except Exception as e:
            logger.error("  daily_basic batch %s..%s FAILED: %s", start, end, e)
            # Fallback to per-date fetch for this batch
            for d in batch:
                try:
                    dfs = p.daily_basic(trade_date=d.replace("-", ""))
                    if dfs is None or dfs.empty:
                        continue
                    dfs = dfs.rename(columns={"ts_code": "symbol", "trade_date": "date"})
                    dfs["date"] = d
                    out = pd.DataFrame()
                    out["symbol"] = dfs["symbol"].astype(str).map(normalize_symbol)
                    out["date"] = d
                    for tc, sc in field_map.items():
                        if tc in dfs.columns:
                            out[sc] = pd.to_numeric(dfs[tc], errors="coerce")
                    out["pe_lyr"] = None
                    out["pcf_ttm"] = None
                    out = out[out["symbol"] != ""]

                    tdir = get_table_dir("daily_basic")
                    pdir = tdir / f"date={d}"
                    pdir.mkdir(parents=True, exist_ok=True)
                    out_drop = out.drop(columns=["date"])
                    out_drop.to_parquet(pdir / "data.parquet", index=False)
                    local_total += len(out)
                    logger.debug("  daily_basic %s: %d rows (fallback)", d, len(out))
                except Exception as e2:
                    logger.error("  daily_basic %s FAILED: %s", d, e2)
                time.sleep(0.3)
        return local_total

    with ThreadPoolExecutor(max_workers=workers) as exc:
        futs = {exc.submit(process_batch, b): b for b in batches}
        for fut in as_completed(futs):
            total += fut.result()

    return total


def fetch_fill_stk_limit(pro, missing_dates: list[str], workers: int = 4) -> int:
    """填充 stk_limit_price 缺失日期"""
    total = 0
    batch_size = 63
    batches = [missing_dates[i:i+batch_size] for i in range(0, len(missing_dates), batch_size)]

    def process_batch(batch):
        import tushare as ts
        ts.set_token(TOKEN)
        p = ts.pro_api(timeout=60)

        start = batch[0].replace("-", "")
        end = batch[-1].replace("-", "")
        local_total = 0
        try:
            df = p.stk_limit(start_date=start, end_date=end)
            if df is None or df.empty:
                return 0

            df = df.rename(columns={"ts_code": "symbol", "trade_date": "date"})
            df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce").dt.date
            df = df.dropna(subset=["date"])

            out = pd.DataFrame()
            out["symbol"] = df["symbol"].astype(str).map(normalize_symbol)
            out["date"] = df["date"]
            out["limit_up_price"] = pd.to_numeric(df.get("up_limit", None), errors="coerce")
            out["limit_down_price"] = pd.to_numeric(df.get("down_limit", None), errors="coerce")

            out = out.dropna(subset=["symbol"])
            out = out[out["symbol"] != ""]

            for date_key, grp in out.groupby(out["date"].astype(str)):
                tdir = get_table_dir("stk_limit_price")
                pdir = tdir / f"date={date_key}"
                pdir.mkdir(parents=True, exist_ok=True)
                grp_out = grp.drop(columns=["date"])
                grp_out.to_parquet(pdir / "data.parquet", index=False)
                local_total += len(grp_out)

            logger.info("  stk_limit batch %s..%s: %d rows", start, end, local_total)
        except Exception as e:
            logger.error("  stk_limit batch %s..%s FAILED: %s", start, end, e)
            for d in batch:
                try:
                    dfs = p.stk_limit(trade_date=d.replace("-", ""))
                    if dfs is None or dfs.empty:
                        continue
                    dfs = dfs.rename(columns={"ts_code": "symbol", "trade_date": "date"})
                    out = pd.DataFrame()
                    out["symbol"] = dfs["symbol"].astype(str).map(normalize_symbol)
                    out["date"] = d
                    out["limit_up_price"] = pd.to_numeric(dfs.get("up_limit", None), errors="coerce")
                    out["limit_down_price"] = pd.to_numeric(dfs.get("down_limit", None), errors="coerce")
                    out = out[out["symbol"] != ""]

                    tdir = get_table_dir("stk_limit_price")
                    pdir = tdir / f"date={d}"
                    pdir.mkdir(parents=True, exist_ok=True)
                    out_drop = out.drop(columns=["date"])
                    out_drop.to_parquet(pdir / "data.parquet", index=False)
                    local_total += len(out)
                except Exception as e2:
                    logger.error("  stk_limit %s FAILED: %s", d, e2)
                time.sleep(0.3)
        return local_total

    with ThreadPoolExecutor(max_workers=workers) as exc:
        futs = {exc.submit(process_batch, b): b for b in batches}
        for fut in as_completed(futs):
            total += fut.result()

    return total


def fix_existing_daily_basic_schema():
    """重写所有已有 daily_basic 分区，去掉 schema 中不存在的列"""
    import pyarrow.parquet as pq

    tdir = get_table_dir("daily_basic")
    partitions = sorted([p for p in os.listdir(str(tdir))
                         if p.startswith("date=") and (tdir / p).is_dir()])

    fixed = 0
    schema_cols = [
        "symbol", "pe_ttm", "pe_lyr", "pb", "ps_ttm", "pcf_ttm",
        "dv_ratio", "dv_ttm", "total_mv", "circ_mv",
        "turnover_rate", "turnover_rate_f", "volume_ratio",
        "total_share", "float_share", "free_share",
    ]

    for part in partitions:
        pfile = tdir / part / "data.parquet"
        if not pfile.exists():
            continue
        try:
            pf = pq.ParquetFile(pfile)
            cols = [f.name for f in pf.schema]
            extra = [c for c in cols if c not in schema_cols and c != "date"]
            if not extra:
                continue
            df = pf.read().to_pandas()
            for c in extra:
                if c in df.columns:
                    df = df.drop(columns=[c])
            for c in schema_cols:
                if c not in df.columns:
                    df[c] = None
            df = df[schema_cols]
            # Ensure date column exists and is correct
            date_key = part.replace("date=", "")
            df["date"] = date_key

            out_cols = schema_cols  # date separate for partition
            df[out_cols].to_parquet(pfile, index=False)
            fixed += 1
        except Exception as e:
            logger.warning("  fix %s: %s", part, str(e)[:80])

    if fixed:
        logger.info("Fixed %d/%d partitions with extra columns", fixed, len(partitions))
    else:
        logger.info("All partitions already have correct schema (%d checked)", len(partitions))
    return fixed


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Tushare 批量数据下载")
    parser.add_argument("--preview", action="store_true", help="仅预览缺失日期")
    parser.add_argument("--table", choices=["daily_basic", "stk_limit_price", "all"],
                        default="all", help="要处理的表")
    parser.add_argument("--workers", type=int, default=4, help="并发数")
    args = parser.parse_args()

    import tushare as ts
    ts.set_token(TOKEN)
    pro = ts.pro_api(timeout=60)

    all_dates = get_trading_days(pro)
    logger.info("Total trading days (2013-01 to 2026-07): %d", len(all_dates))

    tables_to_process = ["daily_basic", "stk_limit_price"] if args.table == "all" else [args.table]

    for table in tables_to_process:
        existing = get_existing_dates(table)
        # Only consider dates from 2018-01-01 (when stock_daily data is comprehensive)
        relevant = [d for d in all_dates if d >= "2018-01-01"]
        missing = sorted(set(relevant) - existing)
        logger.info("%s: %d existing, %d missing", table, len(existing), len(missing))

        if args.preview:
            if missing:
                logger.info("  Missing: %s ... %s (%d missing)",
                            missing[0], missing[-1], len(missing))
            continue

        if not missing:
            logger.info("  No missing dates for %s", table)
            continue

        if table == "daily_basic":
            logger.info("Filling %s ...", table)
            # First fix existing schema
            fix_existing_daily_basic_schema()
            total = fetch_fill_daily_basic(pro, missing, workers=args.workers)
            logger.info("Daily basic: %d rows added", total)
        elif table == "stk_limit_price":
            logger.info("Filling %s ...", table)
            total = fetch_fill_stk_limit(pro, missing, workers=args.workers)
            logger.info("Stk limit: %d rows added", total)

    # Verify results
    for table in tables_to_process:
        existing = get_existing_dates(table)
        relevant = [d for d in all_dates if d >= "2018-01-01"]
        still_missing = sorted(set(relevant) - existing)
        logger.info("%s: %d/%d dates covered, %d still missing",
                    table, len(existing), len(relevant), len(still_missing))
        if still_missing and args.preview is False:
            logger.warning("  Still missing: %s ... %s", still_missing[0], still_missing[-1])

    # Fix once more for any new daily_basic dates
    if "daily_basic" in tables_to_process and not args.preview:
        fix_existing_daily_basic_schema()

    logger.info("Done")


if __name__ == "__main__":
    main()
