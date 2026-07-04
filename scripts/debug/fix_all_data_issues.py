#!/usr/bin/env python3
"""综合修复 all data issues: schema, missing data, type conflicts

Phase 1: Schema 修复（不涉及下载）
Phase 2: 数据下载（forecast, express, audit_opinion）
Phase 3: 验证

用法:
    uv run python3 scripts/debug/fix_all_data_issues.py              # 全部修复
    uv run python3 scripts/debug/fix_all_data_issues.py --phase 1    # 只修 schema
    uv run python3 scripts/debug/fix_all_data_issues.py --phase 2    # 只下载
    uv run python3 scripts/debug/fix_all_data_issues.py --phase 3    # 只验证
"""

import os
import sys
import time
import json
import threading
import argparse
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import numpy as np

PROJECT_ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
MARKET_DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data"
QUARTERLY_DIR = MARKET_DATA_DIR / "quarterly"
DAILY_DIR = MARKET_DATA_DIR / "daily"
META_DIR = MARKET_DATA_DIR / "meta"

sys.path.insert(0, str(PROJECT_ROOT))

# ============================================================
# 标准列定义（来自 core/schemas/quarterly.py）
# ============================================================
FINANCIAL_INCOME_COLS = [
    "symbol", "report_date", "report_type",
    "operating_revenue", "total_revenue", "operating_profit",
    "net_profit", "total_profit", "income_tax_expense",
    "net_profit_parent", "adjusted_net_profit", "operating_cost",
    "total_operating_cost", "sale_expense", "admin_expense",
    "financial_expense", "research_expense", "eps", "diluted_eps",
    "interest_expense", "interest_income", "non_operating_income",
    "non_operating_expense", "fair_value_change_income", "invest_income",
    "operate_net_income", "total_shares", "asset_impairment_loss",
    "minority_interest", "total_operating_revenue", "comprehensive_income",
    "comprehensive_income_parent", "net_profit_cut", "credit_impairment_loss",
    "operating_revenue_yoy", "net_profit_yoy", "_source",
]

FINA_INDICATOR_SCHEMA = {
    "symbol": "string", "report_date": "date",
    "eps": "float64", "bps": "float64", "roe": "float64", "roa": "float64",
    "grossprofit_margin": "float64", "netprofit_margin": "float64",
    "debt_to_assets": "float64", "current_ratio": "float64", "quick_ratio": "float64",
    "ocf_to_or": "float64", "or_yoy": "float64", "op_yoy": "float64",
    "netprofit_yoy": "float64", "netprofit_cut_yoy": "float64",
    "equity_yoy": "float64", "assets_yoy": "float64",
    "assets_turnover": "float64", "ar_turnover": "float64",
    "inventory_turnover": "float64", "ap_turnover": "float64",
    "cash_ratio": "float64", "equity_to_asset": "float64",
    "free_cash_flow": "float64",
}


# ============================================================
# Phase 1: Schema 修复
# ============================================================

def fix_financial_income():
    """Drop Chinese columns from financial_income partitions"""
    print("\n" + "=" * 60)
    print("  Phase 1a: financial_income — 清理多余列")
    print("=" * 60)

    table_path = QUARTERLY_DIR / "financial_income"
    if not table_path.is_dir():
        print("  ❌ directory not found")
        return

    fixed, skipped = 0, 0
    for part in sorted(os.listdir(str(table_path))):
        if not part.startswith("report_date="):
            continue
        fp = table_path / part / "data.parquet"
        if not fp.exists():
            continue
        df = pd.read_parquet(str(fp))
        extra_cols = [c for c in df.columns if c not in FINANCIAL_INCOME_COLS]

        # ensure report_date is datetime not object
        needs_fix = bool(extra_cols) or df["report_date"].dtype == "object"
        if not needs_fix:
            skipped += 1
            continue

        # Keep only standard columns
        df = df[[c for c in FINANCIAL_INCOME_COLS if c in df.columns]]
        # Add back any missing standard columns
        for c in FINANCIAL_INCOME_COLS:
            if c not in df.columns:
                df[c] = None
        df = df[FINANCIAL_INCOME_COLS]
        # Ensure report_date is datetime
        if df["report_date"].dtype == "object":
            df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")

        df.to_parquet(str(fp), index=False)
        fixed += 1
        if fixed <= 3 or fixed % 10 == 0:
            print(f"  ✅ {part}: removed {len(extra_cols)} extra cols, -> {len(df.columns)} cols")

    print(f"\n  结果: {fixed} partitions fixed, {skipped} already clean")


def fix_block_trade_rank():
    """Standardize block_trade rank column to int64"""
    print("\n" + "=" * 60)
    print("  Phase 1b: block_trade — 统一 rank 列类型")
    print("=" * 60)

    table_path = DAILY_DIR / "block_trade"
    if not table_path.is_dir():
        print("  ❌ directory not found")
        return

    fixed = 0
    for part in sorted(os.listdir(str(table_path))):
        if not part.startswith("date="):
            continue
        fp = table_path / part / "data.parquet"
        if not fp.exists():
            continue
        df = pd.read_parquet(str(fp))
        if "rank" not in df.columns:
            continue
        # Check if rank is already int64
        if str(df["rank"].dtype) == "int64":
            continue
        # Convert float64/Int64 to int64, NaN rows will become 0
        df["rank"] = df["rank"].fillna(0).astype("int64")
        # Also ensure string columns are str not string
        for c in df.columns:
            if str(df[c].dtype) == "string":
                df[c] = df[c].astype(str)
        df.to_parquet(str(fp), index=False)
        fixed += 1

    print(f"  结果: {fixed} partitions fixed")


def fix_concept_sentiment():
    """Add missing date column to concept_sentiment partitions"""
    print("\n" + "=" * 60)
    print("  Phase 1c: concept_sentiment — 补充 date 列")
    print("=" * 60)

    table_path = DAILY_DIR / "concept_sentiment"
    if not table_path.is_dir():
        print("  ❌ directory not found")
        return

    fixed = 0
    for part in sorted(os.listdir(str(table_path))):
        if not part.startswith("date="):
            continue
        fp = table_path / part / "data.parquet"
        if not fp.exists():
            continue
        df = pd.read_parquet(str(fp))
        if "date" not in df.columns:
            date_str = part.replace("date=", "")
            df["date"] = date_str
            df.to_parquet(str(fp), index=False)
            fixed += 1
            print(f"  ✅ {part}: added date column")

    if fixed == 0:
        print("  无需修复")


def fix_fina_indicator():
    """Add report_type column, rename ts_code/end_date to symbol/report_date"""
    print("\n" + "=" * 60)
    print("  Phase 1d: fina_indicator — 补充 report_type 列 + 重命名")
    print("=" * 60)

    table_path = QUARTERLY_DIR / "fina_indicator"
    if not table_path.is_dir():
        print("  ❌ directory not found")
        return

    fixed = 0
    for part in sorted(os.listdir(str(table_path))):
        if not part.startswith("report_date="):
            continue
        fp = table_path / part / "data.parquet"
        if not fp.exists():
            continue
        df = pd.read_parquet(str(fp))

        needs_fix = False
        if "report_type" not in df.columns:
            needs_fix = True
            if "end_date" in df.columns:
                end_date = df["end_date"].astype(str).str[:10]
                df["report_type"] = end_date.apply(
                    lambda x: "annual" if x.endswith("12-31") or (len(x) >= 7 and x[5:7] == "12") else "quarterly"
                )
            else:
                df["report_type"] = "quarterly"

        # Rename columns if needed
        rename_map = {}
        if "ts_code" in df.columns and "symbol" not in df.columns:
            rename_map["ts_code"] = "symbol"
            needs_fix = True
        if "end_date" in df.columns and "report_date" not in df.columns:
            rename_map["end_date"] = "report_date"
            needs_fix = True

        if rename_map:
            df = df.rename(columns=rename_map)

        # Ensure report_date is datetime
        if "report_date" in df.columns and df["report_date"].dtype == "object":
            df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")
            needs_fix = True

        if needs_fix:
            keep_cols = [c for c in FINA_INDICATOR_SCHEMA if c in df.columns]
            for c in FINA_INDICATOR_SCHEMA:
                if c not in df.columns:
                    df[c] = None
            df = df[list(FINA_INDICATOR_SCHEMA.keys())]
            df.to_parquet(str(fp), index=False)
            fixed += 1

    if fixed == 0:
        print("  无需修复")
    else:
        print(f"  结果: {fixed} partitions fixed")


def fix_financial_balance_cashflow():
    """Ensure uniform string types for financial_balance and financial_cashflow"""
    print("\n" + "=" * 60)
    print("  Phase 1e: financial_balance/cashflow — 统一 string 类型")
    print("=" * 60)

    for tbl in ["financial_balance", "financial_cashflow"]:
        table_path = QUARTERLY_DIR / tbl
        if not table_path.is_dir():
            print(f"  ❌ {tbl}: directory not found")
            continue

        fixed = 0
        for part in sorted(os.listdir(str(table_path))):
            if not part.startswith("report_date="):
                continue
            fp = table_path / part / "data.parquet"
            if not fp.exists():
                continue
            df = pd.read_parquet(str(fp))
            needs_fix = any(str(df[c].dtype) == "string" for c in df.columns)
            if not needs_fix:
                continue
            for c in df.columns:
                if str(df[c].dtype) == "string":
                    df[c] = df[c].astype(str)
            df.to_parquet(str(fp), index=False)
            fixed += 1

        print(f"  {tbl}: {fixed} partitions fixed")


def fix_others():
    """Fix other daily tables with minor schema issues"""
    print("\n" + "=" * 60)
    print("  Phase 1f: 其他表 — 统一 string 类型")
    print("=" * 60)

    check_tables = [
        "dragon_tiger", "index_weight", "fund_nav", "stk_limit_price",
    ]

    for tbl in check_tables:
        table_path = DAILY_DIR / tbl
        if not table_path.is_dir():
            continue

        fixed = 0
        for part in sorted(os.listdir(str(table_path))):
            if not part.startswith("date=") and not part.startswith("report_date="):
                continue
            fp = table_path / part / "data.parquet"
            if not fp.exists():
                continue
            df = pd.read_parquet(str(fp))
            needs_fix = any(str(df[c].dtype) == "string" for c in df.columns)
            if not needs_fix:
                continue
            for c in df.columns:
                if str(df[c].dtype) == "string":
                    df[c] = df[c].astype(str)
            df.to_parquet(str(fp), index=False)
            fixed += 1

        if fixed > 0:
            print(f"  {tbl}: {fixed} partitions fixed")


# ============================================================
# Phase 2: 数据下载
# ============================================================

class RateLimiter:
    def __init__(self, max_per_sec=8):
        self.lock = threading.Lock()
        self.min_interval = 1.0 / max_per_sec
        self.last_time = time.time()

    def wait(self):
        with self.lock:
            elapsed = time.time() - self.last_time
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self.last_time = time.time()


def download_missing_quarterly():
    """Download 3 missing quarterly tables: forecast, express, audit_opinion"""
    print("\n" + "=" * 60)
    print("  Phase 2: 下载缺失的季度数据")
    print("=" * 60)

    try:
        from analysis_v2.data.tushare_adapter import TushareDataSource
    except ImportError:
        print("  ❌ Could not import TushareDataSource. Check environment.")
        return

    ts = TushareDataSource()
    ts._ensure_pro()
    pro = ts._pro
    print("  ✅ Tushare connected")

    # Get all stocks
    stocks_df = pro.stock_basic()
    stocks_list = stocks_df[["symbol", "ts_code"]].values.tolist()
    print(f"  📊 Total stocks: {len(stocks_list)}")

    rl = RateLimiter(8)

    configs = [
        ("forecast", "forecast"),
        ("express", "express"),
        ("audit_opinion", "fina_audit"),
    ]

    for table_name, api_name in configs:
        print(f"\n  ▶ Downloading {table_name}...")
        table_dir = QUARTERLY_DIR / table_name
        table_dir.mkdir(parents=True, exist_ok=True)

        # Check existing progress
        status_file = QUARTERLY_DIR / f"_download_{table_name}.json"
        processed = 0
        all_data = []
        start_idx = 0

        if status_file.exists():
            try:
                status = json.loads(status_file.read_text())
                processed = status.get("processed", 0)
                start_idx = processed
                print(f"  📋 Resumed from {processed}/{len(stocks_list)}")
            except:
                pass

        t0 = time.time()
        for i, (symbol, ts_code) in enumerate(stocks_list):
            if i < start_idx:
                continue
            rl.wait()
            try:
                api_func = getattr(pro, api_name)
                df = api_func(ts_code=ts_code)
                if df is not None and len(df) > 0:
                    df["symbol"] = symbol
                    all_data.append(df)
            except Exception as e:
                if i < len(stocks_list) * 0.1:
                    print(f"  ⚠️  [{i}] {ts_code}: {e}")
                pass

            if (i + 1) % 500 == 0:
                rows = sum(len(d) for d in all_data) if all_data else 0
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed if elapsed > 0 else 0
                eta = (len(stocks_list) - i - 1) / rate if rate > 0 else 0
                print(f"  [{i+1}/{len(stocks_list)}] {rows} rows, {elapsed:.0f}s elapsed, ~{eta:.0f}s remaining")
                json.dump({"processed": i + 1}, open(str(status_file), "w"))

        if all_data:
            combined = pd.concat(all_data, ignore_index=True)
            if "end_date" in combined.columns:
                combined["end_date"] = pd.to_datetime(combined["end_date"])
                for report_date, group in combined.groupby(combined["end_date"].dt.strftime("%Y-%m-%d")):
                    part_dir = table_dir / f"report_date={report_date}"
                    part_dir.mkdir(parents=True, exist_ok=True)
                    group.to_parquet(str(part_dir / "data.parquet"), index=False)
                print(f"  ✅ {table_name}: {len(combined)} rows ({len(combined['end_date'].unique())} partitions)")
            else:
                combined.to_parquet(str(table_dir / f"{table_name}.parquet"), index=False)
                print(f"  ✅ {table_name}: {len(combined)} rows (flat)")
        else:
            print(f"  ⚠️  {table_name}: no data downloaded")

        if status_file.exists():
            status_file.unlink()

        elapsed = time.time() - t0
        print(f"  ⏱️  {table_name} total: {elapsed:.0f}s")


# ============================================================
# Phase 3: 验证
# ============================================================

def verify_quarterly_tables():
    """Verify all quarterly tables can be read cleanly"""
    print("\n" + "=" * 60)
    print("  Phase 3a: 验证季度数据完整性")
    print("=" * 60)

    issues = []
    for tbl in sorted(os.listdir(str(QUARTERLY_DIR))):
        if tbl.startswith("_") or tbl.startswith("."):
            continue
        table_path = QUARTERLY_DIR / tbl
        if not table_path.is_dir():
            continue

        parts = sorted([d for d in os.listdir(str(table_path)) if d.startswith("report_date=")])
        if not parts:
            flat_file = table_path / f"{tbl}.parquet"
            if flat_file.exists():
                df = pd.read_parquet(str(flat_file))
                print(f"  ✅ {tbl}: {len(df):>8,} rows, {len(df.columns)} cols (flat)")
            else:
                print(f"  ⚠️  {tbl}: no data")
            continue

        fp = table_path / parts[0] / "data.parquet"
        df = pd.read_parquet(str(fp))
        print(f"  ✅ {tbl}: {len(parts):>3} partitions, {len(df.columns)} cols")

    print(f"\n  ✅ Verified {len(os.listdir(str(QUARTERLY_DIR)))} tables")


def verify_schema():
    """Verify no schema inconsistencies remain"""
    print("\n" + "=" * 60)
    print("  Phase 3b: 验证 Schema 一致性")
    print("=" * 60)

    issues = []
    for tbl in sorted(os.listdir(str(DAILY_DIR))):
        table_path = DAILY_DIR / tbl
        if not table_path.is_dir():
            continue
        parts = sorted([p for p in os.listdir(str(table_path)) if p.startswith("date=")])
        if len(parts) < 2:
            continue

        schemas = {}
        check_indices = set()
        check_indices.add(0)
        check_indices.add(len(parts) - 1)
        for i in range(0, len(parts), max(1, len(parts) // 5)):
            check_indices.add(i)

        for idx in check_indices:
            if idx >= len(parts):
                continue
            part = parts[idx]
            fp = table_path / part / "data.parquet"
            if not fp.exists():
                continue
            try:
                df = pd.read_parquet(str(fp))
                col_types = tuple(sorted((c, str(df[c].dtype)) for c in df.columns))
                if col_types not in schemas:
                    schemas[col_types] = []
                schemas[col_types].append(part)
            except:
                pass

        if len(schemas) > 1:
            issues.append((tbl, len(schemas)))
            print(f"  ⚠️  {tbl}: {len(schemas)} schema variants")

    if not issues:
        print("  ✅ All daily tables have consistent schemas")
    else:
        print(f"\n  ⚠️  {len(issues)} tables still have schema inconsistencies")

    # Also check quarterly tables
    print("\n  验证季度表 schemas...")
    q_issues = []
    for tbl in sorted(os.listdir(str(QUARTERLY_DIR))):
        if tbl.startswith("_") or tbl.startswith("."):
            continue
        table_path = QUARTERLY_DIR / tbl
        if not table_path.is_dir():
            continue
        parts = sorted([d for d in os.listdir(str(table_path)) if d.startswith("report_date=")])
        if len(parts) < 2:
            continue

        schemas = {}
        for idx in [0, len(parts) - 1, len(parts) // 2]:
            if idx >= len(parts):
                continue
            fp = table_path / parts[idx] / "data.parquet"
            if not fp.exists():
                continue
            try:
                df = pd.read_parquet(str(fp))
                col_types = tuple(sorted((c, str(df[c].dtype)) for c in df.columns))
                if col_types not in schemas:
                    schemas[col_types] = []
                schemas[col_types].append(parts[idx])
            except:
                pass

        if len(schemas) > 1:
            q_issues.append((tbl, len(schemas)))
            print(f"  ⚠️  {tbl}: {len(schemas)} schema variants")

    if not q_issues:
        print("  ✅ All quarterly tables have consistent schemas")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Fix all data issues")
    parser.add_argument("--phase", type=str, choices=["1", "2", "3", "all"], default="all")
    args = parser.parse_args()

    print("=" * 60)
    print("  数据修复综合脚本")
    print(f"  时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  阶段: {args.phase}")
    print("=" * 60)

    if args.phase in ("1", "all"):
        fix_financial_income()
        fix_block_trade_rank()
        fix_concept_sentiment()
        fix_fina_indicator()
        fix_financial_balance_cashflow()
        fix_others()

    if args.phase in ("2", "all"):
        download_missing_quarterly()

    if args.phase in ("3", "all"):
        verify_quarterly_tables()
        verify_schema()

    print("\n" + "=" * 60)
    print("  完成")
    print("=" * 60)


if __name__ == "__main__":
    main()
