#!/usr/bin/env python3
"""Save AKShare data to replace stale datasets with proper column mappings

Targets:
1. bond_yield: map bond_china_yield columns (1年→yield_1y, etc.)
2. currency_exchange_rate: map currency_boc_safe (美元→usd_cny, etc.)
3. foreign_trade: map macro_china_trade_balance 
4. macro_indicator: check if any fill needed
"""

from __future__ import annotations

import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
dotenv.load_dotenv(PROJECT_ROOT / ".env", override=True)
sys.path.insert(0, str(PROJECT_ROOT))

LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

log_handler = logging.FileHandler(
    LOG_DIR / f"save_akshare_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
    encoding="utf-8",
)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(), log_handler],
)
logger = logging.getLogger("save_akshare")

DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"


def save_dataframe(table: str, df: pd.DataFrame, date_col: str) -> int:
    """Generic save: write df to parquet partitions, merging with existing."""
    if df is None or df.empty:
        return 0
    df = df.copy()

    # Ensure date column exists and is datetime
    if date_col in df.columns and date_col != "date":
        df = df.rename(columns={date_col: "date"})
    if "date" not in df.columns:
        logger.warning("  [%s] no date column found", table)
        return 0

    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        df["date"] = pd.to_datetime(df["date"], errors="coerce")

    df = df.dropna(subset=["date"])
    df["date"] = df["date"].astype("datetime64[us]")

    if "_source" not in df.columns:
        df["_source"] = "akshare"

    # Normalize symbol columns
    for src_col in ["ts_code", "index_code", "fund_code", "etf_code", "symbol"]:
        if src_col in df.columns:
            df = df.rename(columns={src_col: "symbol"})
            break

    if "symbol" in df.columns:
        df["symbol"] = df["symbol"].astype(str).str.strip()
        for c in ["ts_code", "index_code", "fund_code", "etf_code", "name"]:
            if c in df.columns:
                df = df.drop(columns=[c])

    total = 0
    for ds, grp in df.groupby(df["date"].dt.strftime("%Y-%m-%d")):
        if "symbol" in grp.columns:
            grp = grp.drop_duplicates(subset=["symbol"], keep="last")
        od = DATA_DIR / table / f"date={ds}"
        od.mkdir(parents=True, exist_ok=True)
        fp = od / "data.parquet"
        if fp.exists():
            try:
                old = pd.read_parquet(fp)
                merged = pd.concat([old, grp], ignore_index=True)
                if "symbol" in merged.columns:
                    merged = merged.drop_duplicates(subset=["symbol"], keep="last")
                else:
                    merged = merged.drop_duplicates(keep="last")
                merged.to_parquet(fp, index=False, compression="zstd")
            except Exception as e:
                logger.warning("  Merge error %s: %s - overwriting", ds, e)
                grp.to_parquet(fp, index=False, compression="zstd")
        else:
            grp.to_parquet(fp, index=False, compression="zstd")
        total += len(grp)
    return total


def save_bond_yield():
    """Fetch bond_china_yield and save with proper column names"""
    logger.info("\n" + "=" * 60)
    logger.info("AKShare: bond_yield")
    logger.info("=" * 60)
    
    import akshare as ak
    
    try:
        df = ak.bond_china_yield()
        if df is None or df.empty:
            logger.warning("  Empty result")
            return
        logger.info("  Raw: %d rows, cols: %s", len(df), list(df.columns))
        logger.info("  Curves: %s", df['曲线名称'].unique().tolist())
        
        # Filter for treasury yield curve (国债到期收益率)
        # Common values: "中债国债收益率曲线", "国债到期收益率", etc.
        curve_col = '曲线名称'
        target_curves = [c for c in df[curve_col].unique() if '国债' in c and '收益率' in c]
        if not target_curves:
            # Try alternative name
            target_curves = [c for c in df[curve_col].unique() if '国债' in c]
        
        if target_curves:
            curve_name = target_curves[0]
            logger.info("  Using curve: %s", curve_name)
            bond_df = df[df[curve_col] == curve_name].copy()
        else:
            # Use first curve
            bond_df = df.copy()
            logger.info("  Using all curves (couldn't find treasury-specific)")
        
        # Map columns: 日期→date, 1年→yield_1y, etc.
        col_map = {
            '日期': 'date',
            '1年': 'yield_1y',
            '5年': 'yield_5y', 
            '10年': 'yield_10y',
            '30年': 'yield_30y',
        }
        
        # Filter to columns we can map
        usable_cols = {k: v for k, v in col_map.items() if k in bond_df.columns}
        if not usable_cols:
            logger.warning("  No mappable columns found!")
            logger.info("  Available: %s", list(bond_df.columns))
            return
        
        out = bond_df[list(usable_cols.keys())].rename(columns=usable_cols).copy()
        
        # Drop rows where all yield values are NaN
        yield_cols = [c for c in ['yield_1y', 'yield_5y', 'yield_10y', 'yield_30y'] if c in out.columns]
        out = out.dropna(subset=yield_cols, how='all')
        
        logger.info("  Mapped: %d rows, columns: %s", len(out), list(out.columns))
        logger.info("  Date range: %s ~ %s", out['date'].min(), out['date'].max())
        
        if not out.empty:
            n = save_dataframe("bond_yield", out, "date")
            logger.info("  Saved %d rows to bond_yield", n)
        else:
            logger.warning("  No usable rows after mapping")
            
    except Exception as e:
        logger.error("  bond_yield error: %s", e)
        import traceback
        traceback.print_exc()


def save_currency_rates():
    """Fetch currency_boc_safe and save with proper column names"""
    logger.info("\n" + "=" * 60)
    logger.info("AKShare: currency_exchange_rate")
    logger.info("=" * 60)
    
    import akshare as ak
    
    try:
        # The result from currency_boc_safe is BOE exchange rates
        # It has daily quotes for major currencies
        df = ak.currency_boc_safe()
        if df is None or df.empty:
            logger.warning("  Empty result")
            return
        
        logger.info("  Raw: %d rows, cols: %s", len(df), list(df.columns))
        
        # Map Chinese currency names to our column names
        # Our schema: date, usd_cny, eur_cny, gbp_cny, jpy_cny, hkd_cny
        col_map = {
            '日期': 'date',
            '美元': 'usd_cny',
            '欧元': 'eur_cny',
            '英镑': 'gbp_cny',
            '日元': 'jpy_cny',
            '港元': 'hkd_cny',
        }
        
        usable_cols = {k: v for k, v in col_map.items() if k in df.columns}
        if not usable_cols:
            logger.warning("  No mappable columns found!")
            return
        
        out = df[list(usable_cols.keys())].rename(columns=usable_cols).copy()
        
        # Note: currency_boc_safe returns exchange rate values x100 for some currencies
        # BOC rates are in: 100 units of foreign currency = X yuan
        # USD rate example: 646.12 means 100 USD = 646.12 CNY, so 1 USD = 6.4612 CNY
        # Our existing usd_cny format: 6.4612
        # So we need to divide by 100 for most currencies... but let's check the actual values
        
        # Print sample to verify
        if not out.empty:
            logger.info("  Sample USD rate: %s (value=%s)", out.iloc[0].to_dict(), 
                       out['usd_cny'].iloc[0] if 'usd_cny' in out.columns else 'N/A')
        
        logger.info("  Mapped: %d rows, columns: %s", len(out), list(out.columns))
        logger.info("  Date range: %s ~ %s", out['date'].min(), out['date'].max())
        
        # The BOC rate format is typically 100 foreign currency = X yuan
        # Our existing data uses direct rate (1 USD = 6.4612 CNY)
        # Let's divide by 100 for all exchange rate columns
        for col in out.columns:
            if col != 'date' and col != '_source':
                # If values are > 100, they're likely rates per 100 units
                if out[col].dtype in ['float64', 'int64'] and out[col].max() > 100:
                    out[col] = out[col] / 100.0
                    logger.info("  Divided %s by 100 (BOC rate format)", col)
        
        if not out.empty:
            n = save_dataframe("currency_exchange_rate", out, "date")
            logger.info("  Saved %d rows to currency_exchange_rate", n)
        else:
            logger.warning("  No usable rows")
            
    except Exception as e:
        logger.error("  currency_exchange_rate error: %s", e)


def save_foreign_trade():
    """Fetch macro_china_trade_balance and save"""
    logger.info("\n" + "=" * 60)
    logger.info("AKShare: foreign_trade")
    logger.info("=" * 60)
    
    import akshare as ak
    
    try:
        df = ak.macro_china_trade_balance()
        if df is None or df.empty:
            logger.warning("  Empty result")
            return
        
        logger.info("  Raw: %d rows, cols: %s", len(df), list(df.columns))
        logger.info("  Unique 商品: %s", df['商品'].unique().tolist())
        
        # This has columns: 商品 (item), 日期 (date), 今值 (current), 预测值 (forecast), 前值 (previous)
        # Our schema: date, export_amount, export_yoy, import_amount, import_yoy, trade_balance
        
        # The '商品' column values are like "中国出口金额", "中国进口金额", "中国贸易余额"
        # Each row in the original has a single indicator value
        # We need to pivot: each date → one row with export, import, balance
        
        if '日期' not in df.columns:
            logger.warning("  No date column found")
            return
        
        df['date'] = pd.to_datetime(df['日期'], errors='coerce')
        df = df.dropna(subset=['date'])
        
        # Build pivoted table per date
        result = []
        for dt, grp in df.groupby(df['date'].dt.strftime('%Y-%m-%d')):
            row = {'date': pd.Timestamp(dt)}
            for _, item_row in grp.iterrows():
                item_name = str(item_row.get('商品', ''))
                value = item_row.get('今值', None)
                if pd.notna(value):
                    try:
                        if '出口' in item_name:
                            row['export_amount'] = float(value)
                        elif '进口' in item_name:
                            row['import_amount'] = float(value)
                        elif '余额' in item_name:
                            row['trade_balance'] = float(value)
                    except (ValueError, TypeError):
                        pass
            if any(k in row for k in ['export_amount', 'import_amount', 'trade_balance']):
                result.append(row)
        
        if not result:
            logger.warning("  No pivoted rows created")
            return
        
        out = pd.DataFrame(result)
        out['date'] = pd.to_datetime(out['date'])
        
        logger.info("  Pivoted: %d rows, columns: %s", len(out), list(out.columns))
        logger.info("  Date range: %s ~ %s", out['date'].min(), out['date'].max())
        
        # Check if we have data beyond 2025-09-08
        if out['date'].max() > pd.Timestamp('2025-09-08'):
            logger.info("  New data available past 2025-09-08!")
        
        if not out.empty:
            n = save_dataframe("foreign_trade", out, "date")
            logger.info("  Saved %d rows to foreign_trade", n)
        else:
            logger.warning("  No usable rows")
            
    except Exception as e:
        logger.error("  foreign_trade error: %s", e)


def main():
    logger.info("=== Save AKShare Data started at %s ===", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    
    save_bond_yield()
    save_currency_rates()
    save_foreign_trade()
    
    logger.info("\n=== All AKShare save tasks completed ===")


if __name__ == "__main__":
    main()
