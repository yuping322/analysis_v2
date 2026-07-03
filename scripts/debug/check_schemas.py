#!/usr/bin/env python3
"""Check schemas of tables we want to update via AKShare"""
import pandas as pd
from pathlib import Path
DATA_DIR = Path("/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/daily")

for table in ["bond_yield", "currency_exchange_rate", "macro_indicator", "social_financing", "foreign_trade", "crude_oil"]:
    table_dir = DATA_DIR / table
    if not table_dir.exists():
        print(f"\n=== {table}: NOT FOUND ===")
        continue
    partitions = sorted([d.name for d in table_dir.iterdir() if d.is_dir() and d.name.startswith("date=")])
    if not partitions:
        print(f"\n=== {table}: EMPTY ===")
        continue
    fp = table_dir / partitions[-1] / "data.parquet"
    if not fp.exists():
        print(f"\n=== {table}: NO DATA FILE ===")
        continue
    df = pd.read_parquet(fp)
    print(f"\n=== {table} ({partitions[-1]}) ===")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Rows: {len(df)}")
    print(f"  Dtypes: {dict(df.dtypes)}")
    if len(df) > 0:
        print(f"  Sample row: {dict(df.iloc[0])}")
