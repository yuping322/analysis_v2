"""Fix stock_valuation dv_ratio/dv_ttm by downloading daily_basic from tushare.
Focuses on 2018-2026 where 100% of rows have null dv_ratio."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import dotenv
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

dotenv.load_dotenv(Path(os.getcwd()) / ".env")

PROJECT_ROOT = Path(os.getcwd())
SV_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_valuation"

# Get partition dates
parts = sorted(p for p in SV_DIR.iterdir() if p.is_dir())
dates_by_year: dict[str, list[str]] = {}
for p in parts:
    date_str = p.name.replace("date=", "")
    year = date_str[:4]
    dates_by_year.setdefault(year, []).append(date_str)

years_needed = sorted(y for y in dates_by_year if y >= "2018")
print(f"Years with dv_ratio null: {years_needed}")
print(f"Total dates: {sum(len(v) for v in dates_by_year.values())}")

import tushare as ts
ts.set_token(os.environ["ANALYSIS_TUSHARE_TOKEN"])
pro = ts.pro_api(timeout=30)

sym_file = PROJECT_ROOT / "analysis_v2" / "core" / "all_symbols.txt"
all_sym = [s.strip() for s in sym_file.read_text().splitlines() if s.strip() and not s.startswith("#")]
a_share = [s for s in all_sym if s.split(".")[0].startswith(("6", "0", "3")) and s.split(".")[-1] in ("SZ", "SH")]
print(f"Symbols: {len(a_share)}")

total_fixed = 0
total_downloaded = 0

for year in years_needed:
    year_dates = set(dates_by_year[year])
    year_fixed = 0

    for batch_i in range(0, len(a_share), 500):
        batch = a_share[batch_i:batch_i + 500]
        ts_codes = ",".join(s for s in batch)

        try:
            df = pro.daily_basic(ts_code=ts_codes,
                                 start_date=f"{year}0101",
                                 end_date=f"{year}1231")
            time.sleep(0.3)
        except Exception as e:
            print(f"  {year} batch {batch_i//500} failed: {e}")
            time.sleep(1)
            continue

        if df.empty:
            continue

        df = df.rename(columns={"ts_code": "symbol", "trade_date": "date"})
        df["date"] = pd.to_datetime(df["date"])

        # Keep only dv_ratio and dv_ttm columns
        df_keep = df[["symbol", "date", "dv_ratio", "dv_ttm"]].copy()

        def norm_sym(s):
            s = str(s).strip()
            if "." in s:
                code, suffix = s.split(".", 1)
                code = code.zfill(6)
                suffix = suffix.upper()
                if suffix == "SZ": return f"sz{code}"
                elif suffix == "SH": return f"sh{code}"
                elif suffix == "BJ": return f"bj{code}"
            return s

        df_keep["symbol"] = df_keep["symbol"].apply(norm_sym)

        for date_val, group in df_keep.groupby(df_keep["date"].dt.date):
            date_str = date_val.strftime("%Y-%m-%d")
            if date_str not in year_dates:
                continue

            f = SV_DIR / f"date={date_str}" / "data.parquet"
            if not f.exists():
                continue

            existing = pq.ParquetFile(f).read().to_pandas()
            existing_fixed = 0

            for _, row in group.iterrows():
                mask = existing["symbol"] == row["symbol"]
                if not mask.any():
                    continue
                if pd.isna(row["dv_ratio"]):
                    continue
                if existing.loc[mask, "dv_ratio"].isna().any():
                    existing.loc[mask, "dv_ratio"] = float(row["dv_ratio"])
                    if pd.notna(row.get("dv_ttm")):
                        existing.loc[mask, "dv_ttm"] = float(row["dv_ttm"])
                    existing_fixed += 1

            if existing_fixed > 0:
                pq.write_table(pa.Table.from_pandas(existing, preserve_index=False), f)
                year_fixed += existing_fixed

        total_downloaded += len(df)

    print(f"  {year}: fixed {year_fixed} dv_ratio across {len(year_dates)} dates (downloaded {total_downloaded} rows)")
    total_fixed += year_fixed

print(f"\nTotal: fixed {total_fixed} dv_ratio values")
RESULTS = {"total_fixed": total_fixed, "total_downloaded": total_downloaded}
out = PROJECT_ROOT / "data_cache" / "temp" / "fix_stock_valuation_results.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(RESULTS, ensure_ascii=False, indent=2))
print(json.dumps(RESULTS, indent=2))
