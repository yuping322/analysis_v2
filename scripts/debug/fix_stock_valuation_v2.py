"""修复 stock_valuation dv_ratio/dv_ttm：使用 daily_basic(trade_date=) 方式逐日期下载。

问题：7.3M 行在 2018-2025 年 dv_ratio/dv_ttm 为 100% null。
原修复脚本错误地使用了 ts_code 参数（返回 0 行），应该使用 trade_date 参数。
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import dotenv

dotenv.load_dotenv(Path(os.getcwd()) / ".env")

PROJECT_ROOT = Path(os.getcwd())
SV_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily" / "stock_valuation"

import tushare as ts

ts.set_token(os.environ["ANALYSIS_TUSHARE_TOKEN"])
pro = ts.pro_api(timeout=30)

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def norm_sym(s: str) -> str:
    """标准化工号: 000001.SZ -> sz000001"""
    s = str(s).strip()
    if "." in s:
        code, suffix = s.split(".", 1)
        code = code.zfill(6)
        suffix = suffix.upper()
        if suffix == "SZ":
            return f"sz{code}"
        elif suffix == "SH":
            return f"sh{code}"
        elif suffix == "BJ":
            return f"bj{code}"
    return s


def main():
    # 1. Get all partition dates
    parts = sorted(p for p in SV_DIR.iterdir() if p.is_dir())
    all_dates = [p.name.replace("date=", "") for p in parts]

    # Filter to dates that need fixing (2018+, where dv_ratio is mostly null)
    fix_dates = [d for d in all_dates if d >= "2018-01-01"]
    print(f"Stock_valuation partitions: {len(all_dates)}")
    print(f"Dates to fix (2018+): {len(fix_dates)}")

    total_fixed = 0
    total_downloaded = 0
    total_skipped = 0
    total_failed = 0
    total_api_calls = 0

    batch_report_interval = 50

    for i, date_str in enumerate(fix_dates):
        # Read existing partition first to check if dv_ratio needs filling
        part_dir = SV_DIR / f"date={date_str}"
        parquet_file = part_dir / "data.parquet"
        if not parquet_file.exists():
            continue

        try:
            existing = pq.ParquetFile(parquet_file).read().to_pandas()
        except Exception as e:
            print(f"  [{i}/{len(fix_dates)}] {date_str}: read error - {e}")
            total_failed += 1
            continue

        if existing.empty:
            continue

        # Skip if dv_ratio is already fully populated
        existing_dv_null = existing["dv_ratio"].isna().sum()
        if existing_dv_null == 0:
            continue

        # Download daily_basic for this trade date
        try:
            df = pro.daily_basic(trade_date=date_str.replace("-", ""))
            total_api_calls += 1
            time.sleep(0.35)  # Rate limit: ~3 calls/sec for paid users
        except Exception as e:
            print(f"  [{i}/{len(fix_dates)}] {date_str}: API error - {e}")
            time.sleep(2)
            total_failed += 1
            continue

        if df.empty:
            total_skipped += 1
            continue

        total_downloaded += len(df)

        # Map columns and symbols
        df = df.rename(columns={"ts_code": "symbol", "trade_date": "date"})
        df["symbol"] = df["symbol"].apply(norm_sym)

        # Build merge index: daily_basic symbol -> row
        db_index = {}
        for _, row in df.iterrows():
            sym = row["symbol"]
            if pd.notna(row["dv_ratio"]) or pd.notna(row["dv_ttm"]):
                db_index[sym] = row

        if not db_index:
            continue

        # Merge dv_ratio/dv_ttm into existing partition
        fixed_count = 0
        modified_rows = 0
        for idx in existing.index:
            sym = existing.at[idx, "symbol"]
            if sym not in db_index:
                continue
            db_row = db_index[sym]
            changed = False
            if pd.notna(db_row["dv_ratio"]) and pd.isna(existing.at[idx, "dv_ratio"]):
                existing.at[idx, "dv_ratio"] = float(db_row["dv_ratio"])
                changed = True
            if pd.notna(db_row["dv_ttm"]) and pd.isna(existing.at[idx, "dv_ttm"]):
                existing.at[idx, "dv_ttm"] = float(db_row["dv_ttm"])
                changed = True
            if changed:
                fixed_count += 1

        if fixed_count > 0:
            # Write back (only if actually changed)
            for idx in existing.index:
                if pd.notna(existing.at[idx, "dv_ratio"]) or pd.notna(existing.at[idx, "dv_ttm"]):
                    pass
            pq.write_table(
                pa.Table.from_pandas(existing, preserve_index=False),
                str(parquet_file),
            )
            total_fixed += fixed_count

        # Progress report
        if (i + 1) % batch_report_interval == 0 or i == len(fix_dates) - 1:
            elapsed = (i + 1) * 0.35  # rough estimate
            pct_done = (i + 1) / len(fix_dates) * 100
            eta = (len(fix_dates) - i - 1) * 0.35
            print(
                f"  [{i+1}/{len(fix_dates)}] {pct_done:.0f}% | fixed={total_fixed} | "
                f"API={total_api_calls} | skipped={total_skipped} | failed={total_failed} | "
                f"ETA={eta:.0f}s"
            )

    print(f"\n=== Stock Valuation Fix Complete ===")
    print(f"Dates processed: {len(fix_dates)}")
    print(f"Rows fixed: {total_fixed}")
    print(f"API calls: {total_api_calls}")
    print(f"Dates skipped (no API data): {total_skipped}")
    print(f"API failures: {total_failed}")

    results = {
        "dates_total": len(fix_dates),
        "rows_fixed": total_fixed,
        "rows_downloaded": total_downloaded,
        "api_calls": total_api_calls,
        "dates_skipped": total_skipped,
        "api_failures": total_failed,
    }
    return results


if __name__ == "__main__":
    print("=" * 60)
    print("Stock Valuation dv_ratio/dv_ttm Fix")
    print("=" * 60)
    results = main()
    out_path = PROJECT_ROOT / "data_cache" / "temp" / "fix_stock_valuation_v2_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print(f"\nResults saved to {out_path}")
    print(json.dumps(results, indent=2))
