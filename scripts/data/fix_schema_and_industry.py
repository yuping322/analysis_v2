#!/usr/bin/env python3
"""Phase A: Fix remaining schema issues + populate industry table

Fixes:
1. ah_premium: add _source column, fix date type → datetime64[us]
2. crude_oil: fix date type → datetime64[us]  
3. Build industry table from stock_basic (industry per stock)
"""

from __future__ import annotations

import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
dotenv.load_dotenv(PROJECT_ROOT / ".env", override=True)
sys.path.insert(0, str(PROJECT_ROOT))

LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

log_handler = logging.FileHandler(
    LOG_DIR / f"fix_schema_industry_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
    encoding="utf-8",
)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(), log_handler],
)
logger = logging.getLogger("fix_schema")

DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"

def get_pro():
    token = os.environ.get("ANALYSIS_TUSHARE_TOKEN")
    if not token:
        raise RuntimeError("ANALYSIS_TUSHARE_TOKEN not set")
    import tushare as ts
    ts.set_token(token)
    return ts.pro_api(timeout=30)


def fix_ah_premium():
    """Fix ah_premium: add _source column, fix date to datetime64[us]"""
    logger.info("=" * 60)
    logger.info("Fix: ah_premium — add _source + fix date type")
    logger.info("=" * 60)
    
    table_dir = DATA_DIR / "ah_premium"
    if not table_dir.exists():
        logger.warning("  ah_premium directory not found!")
        return
    
    partitions = sorted([d.name for d in table_dir.iterdir() if d.is_dir() and d.name.startswith("date=")])
    if not partitions:
        logger.warning("  ah_premium has no partitions!")
        return
    
    logger.info("  Found %d partitions", len(partitions))
    
    for p in partitions:
        fp = table_dir / p / "data.parquet"
        if not fp.exists():
            continue
        try:
            df = pd.read_parquet(fp)
            before_cols = list(df.columns)
            before_dtype = str(df["date"].dtype) if "date" in df.columns else "N/A"
            
            # Fix date type
            if "date" in df.columns and not pd.api.types.is_datetime64_any_dtype(df["date"]):
                df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df["date"] = df["date"].astype("datetime64[us]")
            
            # Add _source
            if "_source" not in df.columns:
                df["_source"] = "tushare"
            
            after_cols = list(df.columns)
            after_dtype = str(df["date"].dtype)
            
            # Write back
            df.to_parquet(fp, index=False, compression="zstd")
            
            changed = set(after_cols) - set(before_cols) or (before_dtype != after_dtype)
            if changed:
                logger.info("  Fixed %s: cols %s → %s, dtype %s → %s", 
                           p, before_cols, after_cols, before_dtype, after_dtype)
        except Exception as e:
            logger.error("  Error fixing %s: %s", p, e)
    
    logger.info("  ah_premium fix completed")


def fix_crude_oil_date_type():
    """Fix crude_oil: date type to datetime64[us]"""
    logger.info("=" * 60)
    logger.info("Fix: crude_oil — date type → datetime64[us]")
    logger.info("=" * 60)
    
    table_dir = DATA_DIR / "crude_oil"
    if not table_dir.exists():
        logger.warning("  crude_oil directory not found!")
        return
    
    partitions = sorted([d.name for d in table_dir.iterdir() if d.is_dir() and d.name.startswith("date=")])
    logger.info("  Found %d partitions", len(partitions))
    
    fixed_count = 0
    for p in partitions:
        fp = table_dir / p / "data.parquet"
        if not fp.exists():
            continue
        try:
            df = pd.read_parquet(fp)
            if "date" in df.columns:
                df["date"] = df["date"].astype("datetime64[us]")
                df.to_parquet(fp, index=False, compression="zstd")
                fixed_count += 1
        except Exception as e:
            logger.error("  Error fixing %s: %s", p, e)
    
    logger.info("  Fixed %d partitions", fixed_count)


def build_industry_table():
    """Build industry table from stock_basic (industry classification per stock)"""
    logger.info("=" * 60)
    logger.info("Build: industry table from stock_basic")
    logger.info("=" * 60)
    
    pro = get_pro()
    
    # Get all stocks with their industry classification
    try:
        sb = pro.query('stock_basic', exchange='', list_status='L')
        if sb.empty:
            # Try with all list statuses
            sb = pro.query('stock_basic', exchange='')
        logger.info("  stock_basic returned %d rows", len(sb))
        
        if 'industry' not in sb.columns:
            logger.warning("  stock_basic has no 'industry' column!")
            # Print available columns
            logger.info("  Available columns: %s", list(sb.columns))
            return
        
        # Also get delisted stocks for historical completeness
        try:
            sb_delist = pro.query('stock_basic', exchange='', list_status='D')
            if sb_delist is not None and not sb_delist.empty:
                logger.info("  Also got %d delisted stocks", len(sb_delist))
                sb = pd.concat([sb, sb_delist], ignore_index=True)
        except Exception as e:
            logger.debug("  Delisted stocks: %s", e)
        
        # Build industry table: each row = symbol + industry
        industry_records = []
        for _, row in sb.iterrows():
            ts_code = row.get("ts_code", "")
            industry = row.get("industry", "")
            if ts_code and industry and str(industry).strip():
                industry_records.append({
                    "symbol": ts_code,
                    "industry": str(industry).strip(),
                    "source": "stock_basic",
                    "_source": "tushare",
                })
        
        if not industry_records:
            logger.warning("  No industry records to save!")
            return
        
        df = pd.DataFrame(industry_records)
        logger.info("  Built %d industry records", len(df))
        
        # Save as a daily-partitioned dataset (single partition with a fixed date)
        # Use a reference date - industry classification changes infrequently
        ref_date = "2026-07-01"
        save_dir = DATA_DIR / "industry" / f"date={ref_date}"
        save_dir.mkdir(parents=True, exist_ok=True)
        
        df["date"] = pd.Timestamp(ref_date).asm8.astype("datetime64[us]")
        fp = save_dir / "data.parquet"
        
        # Check if existing data
        if fp.exists():
            old = pd.read_parquet(fp)
            merged = pd.concat([old, df], ignore_index=True)
            merged = merged.drop_duplicates(subset=["symbol"], keep="last")
            merged.to_parquet(fp, index=False, compression="zstd")
            logger.info("  Merged with existing: %d total rows", len(merged))
        else:
            df.to_parquet(fp, index=False, compression="zstd")
            logger.info("  Wrote %d rows to industry table", len(df))
        
        # Also print some stats
        ind_counts = df["industry"].value_counts()
        logger.info("  Industry distribution (top 10): %s", 
                    dict(ind_counts.head(10)))
        
    except Exception as e:
        logger.error("  Error building industry table: %s", e)
        import traceback
        traceback.print_exc()

    logger.info("  Industry table build completed")


def main():
    logger.info("=== Schema & Industry Fix started at %s ===", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    
    fix_ah_premium()
    fix_crude_oil_date_type()
    build_industry_table()
    
    logger.info("=== All done ===")


if __name__ == "__main__":
    main()
