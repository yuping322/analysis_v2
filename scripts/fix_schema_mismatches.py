#!/usr/bin/env python3
"""
Phase 1: Fix schema mismatches in existing data.

Tables with column mismatches:
1. industry       - has industry_code/industry_name instead of industry_l1/l2/l3
2. stock_info     - missing fetch_date
3. finance_indicators - missing 12 columns (old schema)
4. financial_balance  - missing 24 columns (old schema)
5. financial_cashflow - missing 12 columns (old schema)
6. top10_float_shareholders - completely different column names
7. lof_list       - extra columns fund_type, management

Strategy: Re-download via DataSourceContext, re-normalize, re-write.
"""

import sys, logging, shutil, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from analysis_v2.core.config import MARKET_DATA_DIR
from analysis_v2.schemas import TABLES, get_table_schema
from analysis_v2.core.data_context import DataSourceContext
from analysis_v2.data_download.normalizers import DataNormalizer, _to_storage_symbol
from analysis_v2.core.store import StoreManager

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

ds = DataSourceContext.get_data_source()
normalizer = DataNormalizer()
manager = StoreManager(str(MARKET_DATA_DIR), table_registry=TABLES)


def renormalize_table(table_name: str, df: pd.DataFrame) -> pd.DataFrame:
    """Re-run the normalizer on existing data."""
    return normalizer.normalize(table_name, df)


def fix_industry():
    """industry: re-download and re-normalize with proper schema."""
    logger.info("=" * 60)
    logger.info("FIX: industry")
    schema = get_table_schema("industry")
    
    try:
        raw = ds.get_industry_classification()
        if raw is None or raw.empty:
            logger.warning("  Empty response from industry_classification")
            return False
        
        norm = normalizer.normalize("industry", raw)
        if norm.empty:
            logger.warning("  Normalized industry is empty")
            return False
        
        # Write via store manager (meta table, no date partition)
        logger.info(f"  Got {len(norm)} rows, cols={list(norm.columns)}")
        manager.upsert_write_meta("industry", norm)
        logger.info("  ✅ industry fixed: %d rows", len(norm))
        return True
    except Exception as e:
        logger.error("  ❌ industry fix failed: %s", e)
        return False


def fix_stock_info():
    """stock_info: re-download to get fetch_date."""
    logger.info("=" * 60)
    logger.info("FIX: stock_info")
    
    try:
        raw = ds.get_stock_info()
        if raw is None or raw.empty:
            logger.warning("  Empty response")
            return False
        
        norm = normalizer.normalize("stock_info", raw)
        if norm.empty:
            logger.warning("  Normalized is empty")
            return False
        
        logger.info(f"  Got {len(norm)} rows, cols={list(norm.columns)}")
        manager.upsert_write_meta("stock_info", norm)
        logger.info("  ✅ stock_info fixed: %d rows", len(norm))
        return True
    except Exception as e:
        logger.error("  ❌ stock_info fix failed: %s", e)
        return False


def fix_finance_table(table_name: str):
    """Re-download financial data for a sample of stocks."""
    logger.info("=" * 60)
    logger.info(f"FIX: {table_name}")
    
    # Get a list of stocks to re-download
    symbol_file = Path(__file__).parent.parent / "analysis_v2" / "core" / "all_symbols.txt"
    if symbol_file.exists():
        symbols = [s.strip() for s in symbol_file.read_text().splitlines() if s.strip() and not s.startswith("#")]
    else:
        symbols = ["000001.SZ", "000002.SZ", "600000.SH", "600519.SH", "002415.SZ"]
    
    # Use first 300 stocks as a sample to fix the schema
    test_symbols = symbols[:300]
    
    total_rows = 0
    try:
        for i in range(0, len(test_symbols), 50):
            batch = test_symbols[i:i+50]
            raw = ds.get_financial(batch, table_name.replace("financial_", ""))
            
            if raw is None or raw.empty:
                continue
            
            # If raw is a dict (symbol->df), flatten it
            if isinstance(raw, dict):
                frames = []
                for sym, df in raw.items():
                    if df is not None and not df.empty:
                        df = df.copy()
                        df["symbol"] = _to_storage_symbol(sym)
                        frames.append(df)
                if frames:
                    raw = pd.concat(frames, ignore_index=True)
                else:
                    continue
            
            norm = normalizer.normalize(table_name, raw)
            if norm.empty:
                continue
            
            # Write partitioned by report_date
            for rpt_date, group in norm.groupby("report_date"):
                pv = str(pd.Timestamp(rpt_date).date())
                manager.upsert_write(table_name, group, partition_value=pv)
            
            total_rows += len(norm)
            logger.info(f"  Batch {i//50 + 1}: {len(norm)} rows")
            time.sleep(0.5)  # rate limit
        
        logger.info(f"  ✅ {table_name} fixed: {total_rows} total rows")
        return total_rows > 0
    except Exception as e:
        logger.error(f"  ❌ {table_name} fix failed: %s", e)
        return False


def fix_top10_float_shareholders():
    """top10_float_shareholders: re-download."""
    logger.info("=" * 60)
    logger.info("FIX: top10_float_shareholders")
    
    symbol_file = Path(__file__).parent.parent / "analysis_v2" / "core" / "all_symbols.txt"
    if symbol_file.exists():
        symbols = [s.strip() for s in symbol_file.read_text().splitlines() if s.strip() and not s.startswith("#")]
    else:
        symbols = ["000001.SZ", "000002.SZ", "600000.SH"]
    
    test_symbols = symbols[:200]
    total_rows = 0
    
    try:
        for i in range(0, len(test_symbols), 50):
            batch = test_symbols[i:i+50]
            raw = ds.get_top10_float_shareholders(batch)
            
            if raw is None or raw.empty:
                continue
            
            if isinstance(raw, dict):
                frames = []
                for sym, df in raw.items():
                    if df is not None and not df.empty:
                        df = df.copy()
                        df["symbol"] = _to_storage_symbol(sym)
                        frames.append(df)
                if frames:
                    raw = pd.concat(frames, ignore_index=True)
                else:
                    continue
            
            norm = normalizer.normalize("top10_float_shareholders", raw)
            if norm.empty:
                continue
            
            for rpt_date, group in norm.groupby("report_date"):
                pv = str(pd.Timestamp(rpt_date).date())
                manager.upsert_write("top10_float_shareholders", group, partition_value=pv)
            
            total_rows += len(norm)
            logger.info(f"  Batch {i//50 + 1}: {len(norm)} rows")
            time.sleep(0.3)
        
        logger.info(f"  ✅ top10_float_shareholders fixed: {total_rows} total rows")
        return total_rows > 0
    except Exception as e:
        logger.error(f"  ❌ top10_float_shareholders fix failed: %s", e)
        return False


def fix_lof_list():
    """lof_list: re-download to get correct schema."""
    logger.info("=" * 60)
    logger.info("FIX: lof_list")
    
    try:
        raw = ds.get_lof_list()
        if raw is None or raw.empty:
            logger.warning("  Empty response")
            return False
        
        norm = normalizer.normalize("lof_list", raw)
        if norm.empty:
            logger.warning("  Normalized is empty")
            return False
        
        logger.info(f"  Got {len(norm)} rows, cols={list(norm.columns)}")
        manager.upsert_write_meta("lof_list", norm)
        logger.info("  ✅ lof_list fixed: %d rows", len(norm))
        return True
    except Exception as e:
        logger.error(f"  ❌ lof_list fix failed: %s", e)
        return False


def fix_index_components():
    """index_components: has extra 'weight' column that should be removed."""
    logger.info("=" * 60)
    logger.info("FIX: index_components (remove extra 'weight' column)")
    
    schema = get_table_schema("index_components")
    data_dir = MARKET_DATA_DIR / schema.storage_layer / "index_components"
    
    if not data_dir.exists():
        logger.warning("  directory not found")
        return False
    
    total_fixed = 0
    for parq in sorted(data_dir.rglob("*.parquet")):
        try:
            df = pd.read_parquet(parq)
            if "weight" in df.columns:
                df = df.drop(columns=["weight"])
                # Keep only schema columns
                valid_cols = [c for c in schema.schema if c in df.columns]
                df = df[valid_cols]
                # Re-write
                pv = parq.parent.name.replace("date=", "")
                manager.upsert_write("index_components", df, partition_value=pv)
                total_fixed += len(df)
        except Exception as e:
            logger.warning(f"  Error fixing {parq}: {e}")
    
    logger.info(f"  ✅ index_components fixed: {total_fixed} rows cleaned")
    return total_fixed > 0


if __name__ == "__main__":
    results = {}
    
    # Fix industry
    results["industry"] = fix_industry()
    
    # Fix stock_info
    results["stock_info"] = fix_stock_info()
    
    # Fix lof_list
    results["lof_list"] = fix_lof_list()
    
    # Fix index_components
    results["index_components"] = fix_index_components()
    
    # Fix financial tables
    for tbl in ["finance_indicators", "financial_balance", "financial_cashflow"]:
        results[tbl] = fix_finance_table(tbl)
    
    # Fix top10_float_shareholders
    results["top10_float_shareholders"] = fix_top10_float_shareholders()
    
    print("\n" + "=" * 60)
    print("SCHEMA FIX RESULTS")
    print("=" * 60)
    for tbl, ok in results.items():
        status = "✅" if ok else "❌"
        print(f"  {status} {tbl}")
