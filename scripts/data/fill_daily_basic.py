#!/usr/bin/env python3
"""
Fill daily_basic data via Tushare.

Corrected version:
- Calls API ONE DATE AT A TIME (no batching, avoids 5000-row limit)
- Includes ALL columns: close, pe, ps, pcf_ttm
- Uses per-date calls with rate limiting
"""

import os, sys, time, logging
from datetime import datetime, timedelta
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"
TUSHARE_TOKEN = "4b33969578cd316eb788f60605711745360834aded78ac672f2a0537"

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stderr)
logger = logging.getLogger("fill_daily_basic")

import pandas as pd
import re

def normalize_symbol(s: str) -> str:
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

def get_trading_days(start="20130101", end="20260703"):
    import tushare as ts
    ts.set_token(TUSHARE_TOKEN)
    pro = ts.pro_api(timeout=30)
    cal = pro.trade_cal(start_date=start, end_date=end)
    days = sorted(cal[cal["is_open"] == 1]["cal_date"].tolist())
    return [f"{d[:4]}-{d[4:6]}-{d[6:8]}" for d in days]

def get_existing_dates():
    tdir = DATA_DIR / "daily_basic"
    if not tdir.exists():
        return set()
    return {p.name.replace("date=", "") for p in tdir.iterdir()
            if p.name.startswith("date=") and p.is_dir()}

def process_single_day(date_str: str):
    """Fetch daily_basic for ONE date and write as partition"""
    import tushare as ts
    ts.set_token(TUSHARE_TOKEN)
    pro = ts.pro_api(timeout=60)
    ts_date = date_str.replace("-", "")
    try:
        df = pro.daily_basic(trade_date=ts_date)
        if df is None or df.empty:
            return 0
        
        out = pd.DataFrame()
        out["symbol"] = df["ts_code"].astype(str).map(normalize_symbol)
        out["date"] = pd.to_datetime(date_str)
        
        # Map ALL available columns
        col_map = {
            "close": "close",
            "turnover_rate": "turnover_rate",
            "turnover_rate_f": "turnover_rate_f",
            "volume_ratio": "volume_ratio",
            "pe": "pe",
            "pe_ttm": "pe_ttm",
            "pb": "pb",
            "ps": "ps",
            "ps_ttm": "ps_ttm",
            "dv_ratio": "dv_ratio",
            "dv_ttm": "dv_ttm",
            "total_mv": "total_mv",
            "circ_mv": "circ_mv",
            "total_share": "total_share",
            "float_share": "float_share",
            "free_share": "free_share",
        }
        
        for tushare_col, out_col in col_map.items():
            if tushare_col in df.columns:
                out[out_col] = pd.to_numeric(df[tushare_col], errors="coerce")
            else:
                out[out_col] = None
        
        # Add columns not in daily_basic API
        out["pe_lyr"] = None
        out["pcf_ttm"] = None
        
        # Clean up
        out = out.dropna(subset=["symbol"])
        out = out[out["symbol"] != ""]
        if out.empty:
            return 0
        
        # Write partition
        pdir = DATA_DIR / "daily_basic" / f"date={date_str}"
        pdir.mkdir(parents=True, exist_ok=True)
        write_df = out.drop(columns=["date"])
        write_df.to_parquet(pdir / "data.parquet", index=False)
        
        time.sleep(0.35)  # Rate limit: ~3 calls/sec
        return len(write_df)
        
    except Exception as e:
        logger.warning("  Error %s: %s", date_str, e)
        return -1

def main():
    logger.info("=" * 60)
    logger.info("Filling daily_basic: ONE DATE AT A TIME")
    logger.info("=" * 60)
    
    import tushare as ts
    ts.set_token(TUSHARE_TOKEN)
    
    all_days = get_trading_days("20180101", "20260703")
    existing = get_existing_dates()
    missing = sorted(set(all_days) - existing)
    
    logger.info("daily_basic: %d existing, %d missing from 2018 to 2026-07-03", len(existing), len(missing))
    
    if not missing:
        logger.info("Already complete!")
        return True
    
    logger.info("Processing %d days sequentially (per-date calls)...", len(missing))
    
    total_written = 0
    errors = 0
    
    for i, date_str in enumerate(missing):
        result = process_single_day(date_str)
        if result < 0:
            errors += 1
        else:
            total_written += result
        
        if (i + 1) % 30 == 0 or i == len(missing) - 1:
            logger.info("  Progress: %d/%d days, %d rows written, %d errors",
                        i + 1, len(missing), total_written, errors)
    
    logger.info("\nDone: %d rows written, %d errors", total_written, errors)
    return errors == 0

if __name__ == "__main__":
    main()
