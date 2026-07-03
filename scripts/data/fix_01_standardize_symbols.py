"""Fix: 标准化所有表的 symbol 格式为统一大写格式

规范: 000001.SZ / 600000.SH / 600000.BJ

处理:
- *.sz/*.sh → *.SZ/*.SH (大写化)
- sz000001/SH000001 → 000001.SZ/600000.SH (前缀格式)
- 000001 (纯数字) → 按首数字推断交易所
- '' (空字符串) → 跳过
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"
BACKUP_DIR = PROJECT_ROOT / "data_cache" / "data_fix_backup" / "symbol_fix"

# Tables that need symbol normalization
TABLES_TO_FIX = [
    "stock_daily",      # lowercase .sz .sh
    "stock_valuation",  # lowercase .sz .sh
    "adj_factor",       # lowercase .sz .sh
    "money_flow",       # lowercase .sz .sh
    "index_daily",      # lowercase .SH .SZ (already uppercase, check _source)
    "index_valuation",  # mixed
    "index_weight",     # symbols lowercase .sh
    "margin_trading",   # mixed formats
    "limit_data",       # no suffix
    "north_holdings",   # mixed
    "block_trade",      # empty symbols + no suffix
    "dragon_tiger",     # prefixed sz
    "dragon_tiger_detail", # no suffix
    "fund_portfolio",   # lowercase .sz
    "etf_hist",         # lowercase .sh/.sz
    "fund_nav",         # lowercase .sh/.sz
    "limit_up_pool",    # has symbols with lowercase
    "limit_down_pool",  # has symbols with lowercase
    "stock_monthly",    # uppercase already
    "stock_weekly",     # uppercase already
    "stock_minute",     # uppercase already
]


def normalize_symbol(s: str) -> str:
    """标准化 symbol 格式：统一为 000001.SZ / 600000.SH / 600000.BJ"""
    s = s.upper().strip()
    if not s or s == "<NA>" or s == "NAN":
        return ""

    # 前缀格式: sz000001 -> 000001.SZ
    for prefix, exchange in [("SZ", ".SZ"), ("SH", ".SH"), ("BJ", ".BJ")]:
        if s.startswith(prefix) and len(s) > 2 and s[2:].isdigit():
            return s[2:] + exchange

    # 标准格式已带 .SH/.SZ/.BJ：归一化大小写
    if re.match(r"^\d{6}\.(SH|SZ|BJ)$", s):
        return s

    # 纯数字格式: 首位推断交易所
    if s.isdigit() and len(s) >= 6:
        code = s[:6]
        if code.startswith(("6", "5")):
            return code + ".SH"
        if code.startswith(("0", "3", "2")):
            return code + ".SZ"
        if code.startswith(("8", "4")):
            return code + ".BJ"

    # 后缀格式: 000001.XSHE -> 000001.SZ
    for suffix, exchange in [(".XSHE", ".SZ"), (".XSHG", ".SH")]:
        if s.endswith(suffix):
            code = s[:-5]
            if code.isdigit():
                return code + exchange

    print(f"  ⚠ Cannot normalize: {s!r}, keeping as-is")
    return s


def fix_table(table: str, symbol_col: str = "symbol", dry_run: bool = False):
    """Fix symbol format in a parquet-partitioned table"""
    dpath = os.path.join(DATA_DIR, table)
    if not os.path.isdir(dpath):
        print(f"  SKIP: {table} - directory not found")
        return

    partitions = sorted([p for p in os.listdir(dpath) if not p.startswith(".") and os.path.isdir(os.path.join(dpath, p))])
    if not partitions:
        print(f"  SKIP: {table} - no partitions")
        return

    total_fixed = 0
    total_rows = 0

    for p in partitions:
        ppath = os.path.join(dpath, p)
        parquet_files = sorted([f for f in os.listdir(ppath) if f.endswith(".parquet")])
        if not parquet_files:
            continue

        fpath = os.path.join(ppath, parquet_files[0])
        df = pd.read_parquet(fpath)

        if symbol_col not in df.columns:
            continue

        before = df[symbol_col].iloc[:3].tolist() if len(df) > 0 else []
        original = df[symbol_col].astype(str)
        normalized = original.map(normalize_symbol)

        changed = (original != normalized).sum()
        if changed == 0:
            continue

        total_fixed += changed
        total_rows += len(df)

        if not dry_run:
            df[symbol_col] = normalized
            # Write back
            df.to_parquet(fpath, index=False)
            after = df[symbol_col].iloc[:3].tolist() if len(df) > 0 else []
            if changed > 0 and len(partitions) <= 5 or (changed > 0 and p in (partitions[0], partitions[-1])):
                pass  # print details only for limited scope below

    if total_fixed > 0:
        print(f"  {table}: fixed {total_fixed}/{total_rows} rows across {len(partitions)} partitions")
    else:
        print(f"  {table}: OK - no changes needed")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="标准化所有数据表 symbol 格式")
    parser.add_argument("--dry-run", action="store_true", help="仅预览，不写入")
    parser.add_argument("--table", type=str, help="仅处理指定表")
    args = parser.parse_args()

    print("=" * 60)
    print("  🔤 数据表 Symbol 格式标准化")
    print(f"  {'DRY RUN' if args.dry_run else '实际写入'}")
    print("=" * 60)

    tables = [args.table] if args.table else TABLES_TO_FIX

    for table in tables:
        # Determine symbol column
        if table in ("index_daily", "index_valuation", "index_weight"):
            cols_to_check = ["symbol", "index_code"]
        elif table in ("etf_hist",):
            cols_to_check = ["etf_code", "symbol"]
        elif table in ("fund_nav", "fund_portfolio"):
            cols_to_check = ["fund_code", "symbol"]
        else:
            cols_to_check = ["symbol"]

        for col in cols_to_check:
            fix_table(table, symbol_col=col, dry_run=args.dry_run)

    print("\n✅ Done")


if __name__ == "__main__":
    main()
