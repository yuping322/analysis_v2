"""Backfill stock_valuation table for a single date using tushare daily_basic.

Usage:
    python3 scripts/diag/sync_stock_valuation.py --date 2026-07-20
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(ROOT))

from analysis_v2.data.tushare_adapter import TushareDataSource
from analysis_v2.core.store.parquet import write_atomic_parquet

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("sync_val")

VAL_DIR = ROOT / "data_cache" / "market_data" / "daily" / "stock_valuation"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    args = ap.parse_args()

    tushare = TushareDataSource()
    tushare._ensure_pro()
    ts_date = tushare._normalize_date(args.date)
    log.info("fetching tushare daily_basic for %s", ts_date)

    df = tushare._pro.daily_basic(trade_date=ts_date)
    if df is None or df.empty:
        log.error("tushare daily_basic empty for %s", ts_date)
        return
    log.info("fetched %d rows", len(df))

    # rename to standard schema
    df = df.rename(columns={
        "trade_date": "date",
        "turnover_rate": "turnover_ratio",
        "pe": "pe_ratio_static",
        "pe_ttm": "pe_ratio",
        "pb": "pb_ratio",
        "ps": "ps_ratio_static",
        "ps_ttm": "ps_ratio",
        "total_mv": "market_cap",
        "circ_mv": "circulating_market_cap",
        "total_share": "total_shares",
        "float_share": "circulating_shares",
    })
    # 市场市值是万元，转为元
    for col in ("market_cap", "circulating_market_cap"):
        if col in df.columns:
            df[col] = df[col] * 10000
    df["symbol"] = df["ts_code"]
    df["date"] = pd.to_datetime(df["date"])
    df["_source"] = "tushare"
    df = df.drop(columns=["ts_code"])

    # write
    date_dir = VAL_DIR / f"date={args.date}"
    date_dir.mkdir(parents=True, exist_ok=True)
    out_path = date_dir / "data_0.parquet"
    write_atomic_parquet(df, out_path)
    log.info("wrote %d rows to %s", len(df), out_path)


if __name__ == "__main__":
    main()
