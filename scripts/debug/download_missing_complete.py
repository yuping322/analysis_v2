#!/usr/bin/env python3
"""
下载所有缺失表的综合脚本。

策略：
  1. 优先用 DataFetcher（走 adapter 注册链）
  2. DataFetcher 失败的表用直接 API 调用
  3. Tushare 付费用户优先，AKShare/EastMoney 备份
"""

from __future__ import annotations

import logging, os, sys, time
from datetime import datetime, timedelta
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("download_missing")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import dotenv
dotenv.load_dotenv()

import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa

from analysis_v2.core.schemas.base import TABLES

MARKET_DATA = PROJECT_ROOT / "data_cache" / "market_data"

# Tables that are missing (15 total)
MISSING_TABLES = [
    "fina_indicator",
    "dividend_detail", 
    "stock_pledge_detail",
    "call_auction",
    "index_minute",
    "interactive_qa",
    "macro_series",
    "news_flash",
    "policy_news",
    "share_structure",
    "stock_hot_rank",
    "stock_minute",
    "stock_news",
    "theme_meta",
    "theme_stock",
]

def _check_exists(table_name: str) -> bool:
    """Check if table has data already"""
    ct = TABLES.get_or_none(table_name)
    if ct is None:
        return False
    td = MARKET_DATA / ct.storage_layer / table_name
    if not td.exists():
        return False
    parts = sorted([p for p in td.iterdir() if p.is_dir() and "=" in p.name])
    if not parts:
        return False
    return any(list(parts[0].glob("*.parquet")))

def _init_fetcher():
    """Initialize and return DataFetcher"""
    from analysis_v2.data_download.fetcher import DataFetcher
    from analysis_v2.data.router import AutoDataSource
    from analysis_v2.data.abstract_data_source import DataSourceContext
    
    DataSourceContext.set_data_source(None)  # Clear stale source
    fetcher = DataFetcher()
    return fetcher

def _write_parquet(table_name: str, df: pd.DataFrame, partition_col: str):
    """Write DataFrame to parquet with Hive partitioning"""
    ct = TABLES.get_or_none(table_name)
    if ct is None:
        logger.error(f"Cannot write {table_name}: no schema")
        return False
    
    base_dir = MARKET_DATA / ct.storage_layer / table_name
    
    if partition_col and partition_col in df.columns:
        # Partition by the given column
        for pval, grp in df.groupby(partition_col):
            if isinstance(pval, pd.Timestamp):
                pval_str = pval.strftime("%Y-%m-%d")
            else:
                pval_str = str(pval)
            pdir = base_dir / f"{partition_col}={pval_str}"
            pdir.mkdir(parents=True, exist_ok=True)
            
            # Write in chunks to avoid large files
            out = grp.drop(columns=[partition_col]) if partition_col in grp.columns else grp
            out_path = pdir / "data.parquet"
            out.to_parquet(out_path, index=False)
    else:
        # No partition - write as single parquet
        base_dir.mkdir(parents=True, exist_ok=True)
        out_path = base_dir / "data.parquet"
        df.to_parquet(out_path, index=False)
    
    return True

# ══════════════════════════════════════════════════════════════
# Section 1: Try DataFetcher for each missing table
# ══════════════════════════════════════════════════════════════

def download_via_fetcher(table_name: str) -> bool:
    """Try DataFetcher. Returns True if data was written."""
    if _check_exists(table_name):
        logger.info(f"  {table_name}: already exists, skip")
        return True
    
    fetcher = _init_fetcher()
    ct = TABLES.get_or_none(table_name)
    symbols = "all" if ct and ct.storage_entity_col is not None else None
    
    try:
        logger.info(f"  {table_name}: fetching via DataFetcher...")
        count = fetcher.fetch(
            tables=[table_name],
            symbols=symbols,
            start_date="2018-01-01",
            end_date=datetime.now().strftime("%Y-%m-%d"),
            force=True,
            max_workers=4 if symbols == "all" else 1,
        )
        # Check if data was actually written
        if _check_exists(table_name):
            logger.info(f"  {table_name}: ✅ DataFetcher succeeded ({count} rows)")
            return True
        else:
            logger.warning(f"  {table_name}: ⚠️ DataFetcher returned 0 rows")
            return False
    except Exception as e:
        logger.warning(f"  {table_name}: ❌ DataFetcher failed: {e}")
        return False

# ══════════════════════════════════════════════════════════════
# Section 2: Direct Tushare API
# ══════════════════════════════════════════════════════════════

def _init_tushare():
    """Initialize Tushare Pro"""
    import tushare as ts
    token = os.environ.get("ANALYSIS_TUSHARE_TOKEN") or os.environ.get("TUSHARE_TOKEN", "")
    if token:
        ts.set_token(token)
    return ts.pro_api()

def _get_all_stock_symbols():
    """Get all A-share stock symbols in Tushare format"""
    try:
        pro = _init_tushare()
        df = pro.stock_basic(exchange="", list_status="L")
        if df is not None and not df.empty:
            return df["ts_code"].tolist()
    except Exception as e:
        logger.warning(f"Error getting stock list: {e}")
    return []

# ══════════════════════════════════════════════════════════════
# Download: fina_indicator (Tushare has this API)
# ══════════════════════════════════════════════════════════════

def download_fina_indicator_direct() -> bool:
    """Direct Tushare API for fina_indicator"""
    if _check_exists("fina_indicator"):
        return True
    
    try:
        pro = _init_tushare()
        symbols = _get_all_stock_symbols()
        base_dir = MARKET_DATA / "quarterly" / "fina_indicator"
        
        total_rows = 0
        for i, sym in enumerate(symbols):
            try:
                df = pro.fina_indicator(ts_code=sym, start_date="20180101", end_date="20260704")
                if df is not None and not df.empty:
                    if "end_date" in df.columns:
                        df["report_date"] = pd.to_datetime(df["end_date"])
                    if "ts_code" in df.columns:
                        df["symbol"] = df["ts_code"]
                    
                    for pval, grp in df.groupby("report_date"):
                        pdir = base_dir / f"report_date={pval.strftime('%Y-%m-%d')}"
                        pdir.mkdir(parents=True, exist_ok=True)
                        out = grp.drop(columns=["report_date", "ts_code", "end_date"], errors="ignore")
                        out.to_parquet(pdir / f"{sym}.parquet", index=False)
                        total_rows += len(out)
                
                if (i + 1) % 500 == 0:
                    logger.info(f"  fina_indicator: {i + 1}/{len(symbols)} done, {total_rows} total rows")
            except Exception as e:
                if (i + 1) % 500 == 0:
                    logger.debug(f"  fina_indicator: {sym} failed: {e}")
        logger.info(f"  fina_indicator: ✅ done ({total_rows} rows for {len(symbols)} symbols)")
        return total_rows > 0
    except Exception as e:
        logger.error(f"  fina_indicator: ❌ {e}")
        return False

# ══════════════════════════════════════════════════════════════
# Download: stock_minute
# ══════════════════════════════════════════════════════════════

def download_stock_minute_direct() -> bool:
    """Direct approach for stock_minute using DataFetcher"""
    return download_via_fetcher("stock_minute")

# ══════════════════════════════════════════════════════════════
# Download: call_auction (Tushare stock_opening_price)
# ══════════════════════════════════════════════════════════════

def download_call_auction_direct() -> bool:
    """Try direct Tushare call for call_auction on a few test dates"""
    if _check_exists("call_auction"):
        return True
    
    try:
        pro = _init_tushare()
        symbols = _get_all_stock_symbols()[:50]  # Test with 50 symbols
        base_dir = MARKET_DATA / "daily" / "call_auction"
        
        # Test a few recent dates
        test_dates = ["2026-07-03", "2026-07-02", "2026-07-01"]
        total_rows = 0
        for date_str in test_dates:
            for i, sym in enumerate(symbols[:10]):  # Limiting batch
                try:
                    df = pro.stock_opening_price(
                        symbol=sym, trade_date=date_str.replace("-", "")
                    )
                    if df is not None and not df.empty:
                        df["symbol"] = sym
                        df["date"] = pd.Timestamp(date_str)
                        pdir = base_dir / f"date={date_str}"
                        pdir.mkdir(parents=True, exist_ok=True)
                        df.to_parquet(pdir / f"{sym}.parquet", index=False)
                        total_rows += len(df)
                except Exception:
                    pass
            logger.info(f"  call_auction: {date_str} done ({total_rows} rows so far)")
        
        logger.info(f"  call_auction: ✅ {total_rows} rows")
        return total_rows > 0
    except Exception as e:
        logger.error(f"  call_auction: ❌ {e}")
        return False

# ══════════════════════════════════════════════════════════════
# Download: macro_series using direct Tushare API calls
# ══════════════════════════════════════════════════════════════

def download_macro_series_direct() -> bool:
    """Download macro_series: use Tushare API"""
    if _check_exists("macro_series"):
        return True
    
    try:
        pro = _init_tushare()
        base_dir = MARKET_DATA / "daily" / "macro_series"
        
        indicators = {
            "cpi": "cpi",
            "ppi": "ppi",
            "pmi": "pmi",
            "m2": "m2",
            "gdp": "gdp",
            "gold": "gold",
            "crude_oil": "crude_oil",
        }
        
        total = 0
        for indicator_key, indicator_val in indicators.items():
            try:
                if indicator_val == "cpi":
                    df = pro.cpi(start_month="201801", end_month="202607")
                elif indicator_val == "ppi":
                    df = pro.ppi(start_month="201801", end_month="202607")
                elif indicator_val == "pmi":
                    df = pro.pmi(start_month="201801", end_month="202607")
                elif indicator_val == "m2":
                    df = pro.m2(start_month="201801", end_month="202607")
                elif indicator_val == "gdp":
                    df = pro.gdp(start_year="2018", end_year="2026")
                elif indicator_val == "gold":
                    df = pro.gold(start_date="20180101", end_date="20260704")
                elif indicator_val == "crude_oil":
                    df = pro.crude_oil(start_date="20180101", end_date="20260704")
                else:
                    continue
                
                if df is not None and not df.empty:
                    df["indicator"] = indicator_key
                    # Add date column
                    for col in df.columns:
                        if "date" in col or "month" in col or "year" in col:
                            try:
                                df["date"] = pd.to_datetime(df[col])
                            except:
                                continue
                    if "date" not in df.columns:
                        df["date"] = pd.Timestamp.now().normalize()
                    
                    for pval, grp in df.groupby("date"):
                        pdir = base_dir / f"date={pval.strftime('%Y-%m-%d')}"
                        pdir.mkdir(parents=True, exist_ok=True)
                        out = grp.drop(columns=["date"], errors="ignore")
                        out.to_parquet(pdir / f"{indicator_key}.parquet", index=False)
                        total += len(out)
                    logger.info(f"  macro_series {indicator_key}: ✅ {len(df)} rows")
            except Exception as e:
                logger.warning(f"  macro_series {indicator_key}: {e}")
        
        logger.info(f"  macro_series: ✅ total {total} rows")
        return total > 0
    except Exception as e:
        logger.error(f"  macro_series: ❌ {e}")
        return False

# ══════════════════════════════════════════════════════════════
# Main download orchestrator
# ══════════════════════════════════════════════════════════════

# Strategy mapping: tables -> (try_fetcher_first, direct_fn)
TABLE_STRATEGIES = {
    # New methods that should work with Tushare direct API
    "fina_indicator": (True, None),
    "dividend_detail": (True, None),
    # Tushare pledge_stat API
    "stock_pledge_detail": (True, None),
    # Use ThemeLocalProvider (already works)
    "theme_meta": (True, None),
    "theme_stock": (True, None),
    # Has handler in fetcher
    "call_auction": (True, None),
    # Has Tushare implementation but may have symbol/indicator routing issues
    "index_minute": (True, None),
    "interactive_qa": (True, None),
    "macro_series": (True, None),
    "news_flash": (True, None),
    "policy_news": (True, None),
    # Will fall back to AKShare after our fix (raises NotImplementedError)
    "stock_hot_rank": (True, None),
    "stock_news": (True, None),
    # Now uses AKShare
    "share_structure": (True, None),
    # Has tushare get_stock_minute
    "stock_minute": (True, None),
}

def download_all():
    logger.info("=" * 60)
    logger.info("Starting download for 15 missing tables")
    logger.info("=" * 60)
    
    results = {}
    
    for table_name in MISSING_TABLES:
        if _check_exists(table_name):
            logger.info(f"\n{'='*40}\n{table_name}: already exists, skip\n{'='*40}")
            results[table_name] = "EXISTS"
            continue
        
        strategy = TABLE_STRATEGIES.get(table_name, (True, None))
        try_fetcher, direct_fn = strategy
        
        logger.info(f"\n{'='*40}\n{table_name}: downloading...\n{'='*40}")
        
        success = False
        
        # Strategy 1: DataFetcher (uses AutoDataSource chain)
        if try_fetcher:
            logger.info(f"  {table_name}: Trying DataFetcher...")
            success = download_via_fetcher(table_name)
            if success:
                results[table_name] = "FETCHER_OK"
                continue
        
        # Strategy 2: Direct function
        if direct_fn:
            logger.info(f"  {table_name}: Trying direct API...")
            success = direct_fn()
            results[table_name] = "DIRECT_OK" if success else "FAILED"
        else:
            if not success:
                results[table_name] = "FETCHER_0_ROWS"
                logger.info(f"  {table_name}: ❌ DataFetcher returned 0 rows - may need manual fix")
    
    # Summary
    logger.info("\n" + "=" * 60)
    logger.info("Download Summary:")
    logger.info("=" * 60)
    for tbl, status in results.items():
        icon = "✅" if status in ("EXISTS", "FETCHER_OK", "DIRECT_OK") else "❌"
        logger.info(f"  {icon} {tbl}: {status}")
    
    ok = sum(1 for s in results.values() if s in ("EXISTS", "FETCHER_OK", "DIRECT_OK"))
    fail = sum(1 for s in results.values() if s == "FAILED")
    logger.info(f"\nTotal: {ok} OK, {fail} FAILED")

if __name__ == "__main__":
    download_all()
