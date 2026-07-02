#!/usr/bin/env python3
"""
Fix date column type inconsistency across all parquet tables.

After normalize_data_fields.py, some tables have mixed date types:
  - timestamp[us/ms/ns] - original data from various sources
  - null - files where date was all-NaN (newly created by normalize)

This script unifies all date columns to date32 (date[day]) which matches
the schema definitions in core/schemas/, and fills null dates from the
partition directory name.
"""

from __future__ import annotations

import glob
import os
import shutil
import sys
import time
import traceback
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

CACHE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "data_cache",
)
MARKET_DATA_DIR = os.path.join(CACHE_DIR, "market_data")
BACKUP_DIR = os.path.join(CACHE_DIR, "_backups")


def log(msg: str) -> None:
    print(msg)


def parse_date_from_partition(filepath: str) -> str | None:
    """Extract date string from partition folder like date=20260701."""
    for seg in filepath.split("/"):
        if seg.startswith(("date=", "report_date=", "fetch_date=")):
            raw = seg.split("=", 1)[1]
            # Normalize: 20260702 -> 2026-07-02, 2026-07-02 -> stays
            raw = raw.replace("-", "")
            if len(raw) == 8 and raw.isdigit():
                return f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}"
            return raw  # already formatted
    return None


def normalize_date_col(df: pd.DataFrame, date_str: str | None) -> pd.DataFrame:
    """Normalize the date column to datetime64, filling NaN from partition date."""
    if "date" not in df.columns:
        return df
    
    # If all-NaN, fill from partition date
    if df["date"].isna().all() and date_str:
        try:
            df["date"] = pd.Timestamp(date_str)
        except Exception:
            pass
    
    # If int/float type (e.g., 20260701), convert to datetime
    if pd.api.types.is_integer_dtype(df["date"]) or pd.api.types.is_float_dtype(df["date"]):
        try:
            # Handle both int64 YYYYMMDD and float NaN
            mask = df["date"].notna()
            if mask.any():
                int_vals = df.loc[mask, "date"].astype(int).astype(str)
                int_vals = int_vals.str.zfill(8)
                df.loc[mask, "date"] = pd.to_datetime(int_vals, format="%Y%m%d", errors="coerce")
            df.loc[~mask, "date"] = pd.NaT
        except Exception:
            pass
    
    # Convert to datetime if not already
    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        try:
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
        except Exception:
            pass
    
    return df


def fix_table_dates(table: str, layer: str, dry: bool = False) -> dict:
    """Fix date types for all files in a table. Returns stats."""
    base = os.path.join(MARKET_DATA_DIR, layer, table)
    if not os.path.isdir(base):
        return {"table": table, "layer": layer, "files": 0, "fixed": 0, "error": "not found"}

    files = sorted(glob.glob(os.path.join(base, "**/*.parquet"), recursive=True))
    if not files:
        return {"table": table, "layer": layer, "files": 0, "fixed": 0, "error": "empty"}

    # Backup only if we're actually fixing
    needs_backup = False
    stats = {"table": table, "layer": layer, "files": len(files), "fixed": 0, "issues": []}

    for pf in files:
        try:
            schema = pq.read_schema(pf)
            if "date" not in schema.names:
                continue
            
            dtype = str(schema.field("date").type)
            if dtype != "date32[day]":
                needs_backup = True
        except Exception as e:
            stats["issues"].append(f"read_schema error: {pf}: {e}")
            continue

    if not needs_backup:
        return stats

    # Backup
    if not dry:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dst = os.path.join(BACKUP_DIR, f"{table}_datefix_{ts}")
        try:
            os.makedirs(BACKUP_DIR, exist_ok=True)
            if os.path.exists(backup_dst):
                shutil.rmtree(backup_dst)
            shutil.copytree(base, backup_dst, symlinks=True)
            log(f"  [备份] {table} -> {backup_dst}")
        except Exception as e:
            log(f"  [警告] 备份失败: {e}")

    fixed = 0
    for pf in files:
        try:
            # Quick check: skip if already date32
            schema = pq.read_schema(pf)
            if "date" not in schema.names:
                continue
            if str(schema.field("date").type) == "date32[day]":
                continue

            date_str = parse_date_from_partition(pf)
            fixed += 1

            if dry:
                log(f"  v {os.path.relpath(pf, base)}: {schema.field('date').type} → date32[day]")
                continue

            # Read with pandas (handles mixed types gracefully)
            df = pd.read_parquet(pf)
            if df.empty:
                continue

            df = normalize_date_col(df, date_str)

            # If date is still non-datetime, skip
            if not pd.api.types.is_datetime64_any_dtype(df["date"]):
                log(f"  warn {os.path.relpath(pf, base)}: date is {df['date'].dtype}, cannot convert")
                continue

            # Write back with pyarrow specifying date32 for date column
            table_arrow = pa.Table.from_pandas(df, preserve_index=False)
            
            # Cast date column to date32[day]
            date_idx = table_arrow.schema.get_field_index("date")
            if date_idx >= 0:
                date_field = table_arrow.schema.field(date_idx)
                if str(date_field.type) != "date32[day]":
                    table_arrow = table_arrow.set_column(
                        date_idx,
                        pa.field("date", pa.date32()),
                        table_arrow.column("date").cast(pa.date32()),
                    )

            tmp = pf + ".tmp"
            pq.write_table(table_arrow, tmp)
            os.replace(tmp, pf)

        except Exception as e:
            stats["issues"].append(f"error: {pf}: {e}")
            log(f"  x {os.path.relpath(pf, base)}: {e}")

    stats["fixed"] = fixed
    return stats


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Fix date column type inconsistency")
    ap.add_argument("--dry-run", action="store_true", help="Preview only")
    ap.add_argument("--table", type=str, default=None, help="Specific table to fix")
    ap.add_argument("--layer", type=str, default=None, help="Specific layer (daily/quarterly/meta/event/snapshot)")
    args = ap.parse_args()

    t0 = time.time()
    if args.dry_run:
        log("DRY RUN - 不会修改任何文件\n")

    # Tables that have a date column
    HAS_DATE = {
        "daily": [
            "stock_daily", "block_trade", "north_money", "bond_yield",
            "adj_factor", "dragon_tiger", "dragon_tiger_detail",
            "limit_data", "limit_up_pool", "limit_down_pool",
            "market_spot", "index_daily", "industry_daily",
            "shibor_rate", "stock_valuation", "etf_hist",
            "top_shareholders", "margin_trading", "money_flow",
            "north_holdings", "stock_minute", "stock_weekly",
            "stock_monthly", "index_weekly", "index_monthly",
            "index_valuation", "index_weight",
            "pmi_index", "cpi_data", "ppi_data", "m2_supply",
            "social_financing", "gdp_data", "macro_indicator",
            "foreign_trade", "crude_oil", "gold_price",
            "currency_exchange_rate", "ah_premium",
            "fund_nav", "fund_portfolio",
            "premium", "daily",
            "concept_sentiment", "news_sentiment_daily",
            "industry_news_sentiment", "limit_list",
            "limit_up_pool_enriched", "block_deal_summary",
            "limit_stats",
        ],
        "quarterly": [
            "financial_balance", "financial_cashflow", "financial_income",
            "finance_indicators", "shareholder",
            "top_shareholders", "top10_float_shareholders",
            "institution_holdings", "analyst_forecast",
            "goodwill",
        ],
        "event": [
            "analyst_report", "audit_opinion", "dividend_plan",
            "equity_pledge", "insider_trade", "institutional_research",
            "major_contract", "management_holdings",
            "performance_express", "performance_forecast",
            "repurchase", "restricted_release", "revenue_composition",
            "share_structure", "shareholder_changes",
            "stock_announcement",
        ],
        "meta": [
            "achievement_xq", "etf_spot", "fund_rank",
            "stock_info",
        ],
        "snapshot": [
            "index_components", "index_components_backup",
        ],
    }

    layers_to_check = [args.layer] if args.layer else list(HAS_DATE.keys())
    results = []

    for layer in layers_to_check:
        tables = [args.table] if args.table else HAS_DATE.get(layer, [])
        for table in tables:
            log(f"\n{table} ({layer}):")
            r = fix_table_dates(table, layer, dry=args.dry_run)
            results.append(r)
            if r["fixed"] > 0 or r.get("issues"):
                log(f"  -> {r['fixed']} files fixed")
                for issue in r.get("issues", []):
                    log(f"  ! {issue}")
            else:
                log(f"  -> OK")

    elapsed = time.time() - t0
    total_fixed = sum(r["fixed"] for r in results)
    log(f"\n{'='*60}")
    log(f"完成! 耗时: {elapsed:.1f}s, 处理 {sum(r['files'] for r in results)} files, 修复 {total_fixed} files")
    log(f"{'='*60}")


if __name__ == "__main__":
    main()
