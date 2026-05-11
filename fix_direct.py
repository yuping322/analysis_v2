#!/usr/bin/env python3
"""
Fast direct fix: bypass StoreManager, write parquet directly.
Uses pro.query('daily', trade_date=X) for speed.

Strategy:
1. Fetch fresh data from Tushare (single API call per date)
2. Compute all 3 adjust types
3. Write directly to data.parquet with pyarrow
"""

from __future__ import annotations

import logging
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

sys.path.insert(0, "/Users/fengzhi/Downloads/git2/analysis_v2")
warnings.filterwarnings("ignore", category=FutureWarning, module="tushare")

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import tushare as ts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    force=True,
)
logger = logging.getLogger(__name__)

STORE_DIR = "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data"
ADJUST_TYPES = ("qfq", "hfq", "none")
SCHEMA_COLS = [
    "symbol",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "turnover_rate",
    "adjust",
    "_source",
]


def load_symbols() -> list[str]:
    path = "/Users/fengzhi/Downloads/git2/analysis_v2/analysis_v2/core/all_symbols.txt"
    with open(path) as f:
        symbols = [line.strip() for line in f if line.strip()]
    logger.info("Loaded %d symbols", len(symbols))
    return symbols


def _init_pro():
    from analysis_v2.core.config import TUSHARE_TOKEN

    if not TUSHARE_TOKEN:
        raise RuntimeError("TUSHARE_TOKEN not found")
    ts.set_token(TUSHARE_TOKEN)
    return ts.pro_api()


def _normalize_date(d: str) -> str:
    return d.replace("-", "")


def fetch_all_daily(pro_obj, target_date: str) -> pd.DataFrame | None:
    dt = _normalize_date(target_date)
    try:
        df = pro_obj.query("daily", trade_date=dt)
    except Exception as e:
        logger.warning("  pro.query('daily', %s) failed: %s", dt, e)
        return None
    if df is None or df.empty:
        return None
    df = df.rename(columns={"trade_date": "date", "vol": "volume"})
    df["date"] = pd.to_datetime(df["date"])
    for col in ["open", "high", "low", "close", "volume", "amount"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    if "amount" in df.columns:
        df["amount"] = df["amount"] * 1000
    if "volume" in df.columns:
        df["volume"] = df["volume"] * 100
    return df


def fetch_adj_factor(pro_obj, target_date: str) -> pd.DataFrame | None:
    dt = _normalize_date(target_date)
    try:
        adj = pro_obj.query("adj_factor", trade_date=dt)
    except Exception:
        return None
    if adj is None or adj.empty:
        return None
    adj["adj_factor"] = pd.to_numeric(adj["adj_factor"], errors="coerce")
    return adj


def get_trading_days(pro_obj, start_date: str, end_date: str) -> list[str]:
    start = _normalize_date(start_date)
    end = _normalize_date(end_date)
    try:
        df = pro_obj.query("trade_cal", exchange="SSE", start_date=start, end_date=end)
        if df is not None and not df.empty:
            trading = df[df["is_open"] == 1]["cal_date"]
            # cal_date is in YYYYMMDD format as string
            dates = []
            for d in trading:
                ds = str(d)
                dates.append(f"{ds[:4]}-{ds[4:6]}-{ds[6:8]}")
            return sorted(dates)
    except Exception as e:
        logger.warning("  get_trading_days error: %s", e)
    return []


def fix_date_direct(
    target_date: str, symbols: list[str], pro_obj, latest_adj_df: pd.DataFrame | None
) -> dict:
    """Fix one date: fetch, compute 3 adjusts, write directly to parquet."""
    t0 = time.time()
    symbol_set = set(symbols)

    daily_raw = fetch_all_daily(pro_obj, target_date)
    if daily_raw is None or daily_raw.empty:
        return {"date": target_date, "result": "skip", "reason": "no daily data"}

    daily_raw = daily_raw[daily_raw["ts_code"].isin(symbol_set)]
    if daily_raw.empty:
        return {"date": target_date, "result": "skip", "reason": "no matching symbols"}

    adj_df = fetch_adj_factor(pro_obj, target_date)

    all_frames = []
    for adj_type in ADJUST_TYPES:
        result = daily_raw.copy()
        if adj_type == "none":
            result["adjust"] = "none"
        else:
            if adj_df is not None and not adj_df.empty:
                factor_map = dict(zip(adj_df["ts_code"], adj_df["adj_factor"]))
                result["adj_factor"] = result["ts_code"].map(factor_map).fillna(1.0)
                af = result["adj_factor"]
                if adj_type == "hfq":
                    for col in ["open", "high", "low", "close"]:
                        if col in result.columns:
                            result[col] = result[col] * af
                elif adj_type == "qfq":
                    if latest_adj_df is not None and not latest_adj_df.empty:
                        latest_map = dict(
                            zip(latest_adj_df["ts_code"], latest_adj_df["adj_factor"])
                        )
                        latest_af = result["ts_code"].map(latest_map).fillna(1.0)
                    else:
                        latest_af = af
                    for col in ["open", "high", "low", "close"]:
                        if col in result.columns:
                            result[col] = result[col] * af / latest_af
                result = result.drop(columns=["adj_factor"])
            result["adjust"] = adj_type

        # Rename ts_code → symbol
        if "ts_code" in result.columns and "symbol" not in result.columns:
            result = result.rename(columns={"ts_code": "symbol"})

        # Add missing schema columns
        for col in SCHEMA_COLS:
            if col not in result.columns:
                result[col] = None

        # Keep only schema columns
        result = result[SCHEMA_COLS]
        all_frames.append(result)

    combined = pd.concat(all_frames, ignore_index=True)

    # Write directly to parquet
    part_path = Path(STORE_DIR) / "daily" / "stock_daily" / f"date={target_date}"
    part_path.mkdir(parents=True, exist_ok=True)
    target_file = part_path / "data.parquet"

    # Convert types for pyarrow compatibility
    combined["date"] = pd.to_datetime(combined["date"]).dt.date
    for col in ["open", "high", "low", "close", "volume", "amount", "turnover_rate"]:
        if col in combined.columns:
            combined[col] = pd.to_numeric(combined[col], errors="coerce")

    # Write
    table = pa.Table.from_pandas(combined, preserve_index=False)
    pq.write_table(table, str(target_file), compression="snappy")

    t1 = time.time()
    # Verify
    verify = pd.read_parquet(str(target_file))
    adj_dist = verify["adjust"].value_counts(dropna=False).to_dict()
    nan_count = verify["adjust"].isna().sum()
    col_count = len(verify.columns)
    total_rows = len(verify)
    logger.info(
        "  %s: %d rows, %d cols, NaN=%d, dist=%s (%.0fs)",
        target_date,
        total_rows,
        col_count,
        nan_count,
        adj_dist,
        t1 - t0,
    )
    return {
        "date": target_date,
        "result": "ok",
        "rows": total_rows,
        "columns": col_count,
        "nan_adjust": nan_count,
        "adjusts": adj_dist,
        "elapsed_s": t1 - t0,
    }


if __name__ == "__main__":
    symbols = load_symbols()
    pro_obj = _init_pro()

    # Preload latest adj_factor
    latest_adj_df = fetch_adj_factor(pro_obj, datetime.now().strftime("%Y-%m-%d"))
    if latest_adj_df is None:
        latest_adj_df = fetch_adj_factor(pro_obj, "2026-05-08")
    if latest_adj_df is not None:
        logger.info("Latest adj_factor: %d stocks", len(latest_adj_df))

    all_results = []

    # === FIX 1: 33 NaN adjust partitions ===
    logger.info("\n%s", "=" * 60)
    logger.info("FIX 1: 33 NaN adjust partitions in 2026 Q1")
    q1_nan = [
        "2026-01-05",
        "2026-01-06",
        "2026-01-07",
        "2026-01-08",
        "2026-01-12",
        "2026-01-13",
        "2026-01-14",
        "2026-01-20",
        "2026-01-21",
        "2026-01-22",
        "2026-01-23",
        "2026-01-26",
        "2026-01-27",
        "2026-01-28",
        "2026-01-29",
        "2026-01-30",
        "2026-02-02",
        "2026-02-03",
        "2026-02-04",
        "2026-02-05",
        "2026-02-06",
        "2026-02-10",
        "2026-02-11",
        "2026-02-12",
        "2026-02-13",
        "2026-02-24",
        "2026-02-25",
        "2026-02-26",
        "2026-02-27",
        "2026-03-02",
        "2026-03-03",
        "2026-03-04",
        "2026-03-05",
    ]
    for dt in q1_nan:
        all_results.append(fix_date_direct(dt, symbols, pro_obj, latest_adj_df))

    # === FIX 2: 2007-09~12 historical gap ===
    logger.info("\n%s", "=" * 60)
    logger.info("FIX 2: 2007-09~12 historical gap")
    days = get_trading_days(pro_obj, "2007-09-01", "2007-12-31")
    logger.info("  Found %d trading days", len(days))
    for dt in days:
        all_results.append(fix_date_direct(dt, symbols, pro_obj, latest_adj_df))

    # === FIX 3: 2004 refresh ===
    logger.info("\n%s", "=" * 60)
    logger.info("FIX 3: 2004 full year refresh")
    days = get_trading_days(pro_obj, "2004-01-01", "2004-12-31")
    logger.info("  Found %d trading days", len(days))
    for dt in days:
        all_results.append(fix_date_direct(dt, symbols, pro_obj, latest_adj_df))

    # === FIX 4: 2002-2003 probe ===
    logger.info("\n%s", "=" * 60)
    logger.info("FIX 4: 2002-2003 gaps")
    for year in ["2002", "2003"]:
        days = get_trading_days(pro_obj, f"{year}-01-01", f"{year}-12-31")
        if days:
            logger.info("  %s: %d trading days found", year, len(days))
            for dt in days:
                all_results.append(fix_date_direct(dt, symbols, pro_obj, latest_adj_df))
        else:
            logger.info("  %s: No trading days from Tushare", year)

    # === Summary ===
    logger.info("\n%s", "=" * 60)
    logger.info("SUMMARY")
    ok = [r for r in all_results if r.get("result") == "ok"]
    skip = [r for r in all_results if r.get("result") == "skip"]
    total_nan = sum(r.get("nan_adjust", 0) for r in ok)
    total_rows = sum(r.get("rows", 0) for r in ok)
    min_cols = min(r.get("columns", 99) for r in ok) if ok else 0
    max_cols = max(r.get("columns", 0) for r in ok) if ok else 0
    logger.info("  OK: %d dates, Skip: %d dates", len(ok), len(skip))
    logger.info("  Total rows written: %d", total_rows)
    logger.info("  Remaining NaN adjust: %d", total_nan)
    logger.info("  Column range: %d-%d", min_cols, max_cols)
    if skip:
        logger.info("  Sample skips:")
        for r in skip[:5]:
            logger.info("    %s: %s", r["date"], r.get("reason", ""))
    total_time = sum(r.get("elapsed_s", 0) for r in ok)
    logger.info("  Total time: %.0fs (%.1f min)", total_time, total_time / 60)
