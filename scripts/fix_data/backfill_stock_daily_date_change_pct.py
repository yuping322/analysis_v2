"""Backfill stock_daily date / change / change_pct columns for all partitions.

PR #20's analysis-v2 data fix --table stock_daily added the three derived
columns to every partition that was missing them, but left their contents as NA.
This script computes:
- date       : from partition key (date=YYYY-MM-DD)
- change     : close - pre_close
- change_pct : (close - pre_close) / pre_close * 100

Atomically rewrites each partition via tmpfile + rename.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

BASE = Path(
    "/Users/fengzhi/Downloads/git2/analysis_v2/data_cache/market_data/daily/stock_daily"
)


def _all_null(series):
    return not bool(series.notna().any())


def _backfill(df, dt):
    df["date"] = dt
    if {"pre_close", "close"}.issubset(df.columns):
        pc = pd.to_numeric(df["pre_close"], errors="coerce")
        c = pd.to_numeric(df["close"], errors="coerce")
        delta = c - pc
        df["change"] = delta
        pct = (delta / pc.replace({0: pd.NA})).replace(
            [float("inf"), float("-inf")], pd.NA
        ) * 100.0
        df["change_pct"] = pct
    return df


def main():
    fixed = 0
    skipped = 0
    errors = 0
    total = 0

    for d in sorted(BASE.glob("date=*")):
        total += 1
        pv = d.name.split("=", 1)[1]
        try:
            dt = pd.Timestamp(datetime.strptime(pv, "%Y-%m-%d"))
        except ValueError:
            continue

        parquet_path = d / "data.parquet"
        if not parquet_path.exists():
            continue

        try:
            df = pd.read_parquet(parquet_path)
        except Exception as e:
            print(f"  ERR read {pv}: {e}")
            errors += 1
            continue

        if not {"date", "change", "change_pct"}.issubset(df.columns):
            skipped += 1
            continue
        if not (
            _all_null(df["date"])
            and _all_null(df["change"])
            and _all_null(df["change_pct"])
        ):
            skipped += 1
            continue

        df = _backfill(df, dt)
        tmp = parquet_path.with_suffix(".tmp.parquet")
        try:
            df.to_parquet(tmp)
            tmp.replace(parquet_path)
            fixed += 1
            if fixed % 200 == 0:
                print(f"  fixed {fixed}/{total}", flush=True)
        except Exception as e:
            print(f"  ERR write {pv}: {e}")
            errors += 1
            if tmp.exists():
                tmp.unlink()

    print(f"Done. total={total} fixed={fixed} skipped={skipped} errors={errors}")
    return 0 if errors == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
