"""Backfill daily_basic, index_daily, index_valuation for missing recent dates.

Usage:
    uv run python3 scripts/diag/fix_missing_basic_index.py --dates 2026-07-20 2026-07-21
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from analysis_v2.data.tushare_adapter import TushareDataSource
from analysis_v2.core.store.parquet import write_atomic_parquet

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("fix_basic_index")

CACHE = ROOT / "data_cache" / "market_data" / "daily"


def _get_ts() -> TushareDataSource:
    t = TushareDataSource()
    t._ensure_pro()
    return t


def daily_basic(date: str) -> pd.DataFrame | None:
    ts_date = date.replace("-", "")
    df = _get_ts()._pro.daily_basic(trade_date=ts_date)
    if df is None or df.empty:
        log.error("daily_basic empty for %s", ts_date)
        return None
    log.info("daily_basic: %d rows", len(df))
    df["symbol"] = df["ts_code"].astype(str).str.upper()
    df["date"] = date
    df["_source"] = "tushare"
    df["circulating_shares"] = df["float_share"].astype(float)
    for c in ["trade_date", "ts_code", "name", "area", "industry"]:
        df.drop(columns=[c], inplace=True, errors="ignore")
    return df


def index_daily(date: str) -> pd.DataFrame | None:
    ts_date = date.replace("-", "")
    df = _get_ts()._pro.index_daily(trade_date=ts_date)
    if df is None or df.empty:
        log.error("index_daily empty for %s", ts_date)
        return None
    log.info("index_daily: %d rows", len(df))
    df["index_code"] = df["ts_code"].astype(str).str.upper()
    df["date"] = date
    df["volume"] = df["vol"].astype(float)
    df["_source"] = "tushare"
    cols = ["index_code", "date", "open", "high", "low", "close", "volume", "amount", "_source"]
    return df[cols]


def index_valuation(date: str) -> pd.DataFrame | None:
    ts_date = date.replace("-", "")
    df = _get_ts()._pro.index_dailybasic(trade_date=ts_date)
    if df is None or df.empty:
        log.error("index_valuation empty for %s", ts_date)
        return None
    log.info("index_valuation: %d rows", len(df))
    df["index_code"] = df["ts_code"].astype(str).str.upper()
    df["date"] = date
    df["dividend_yield"] = np.nan
    df["_source"] = "tushare"
    cols = ["index_code", "date", "pe", "pb", "dividend_yield", "_source"]
    return df[cols]


def write(table: str, df: pd.DataFrame, date: str):
    p = CACHE / table / f"date={date}" / "data.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    write_atomic_parquet(df, p)
    log.info("wrote %d rows to %s", len(df), p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", nargs="+", required=True)
    args = ap.parse_args()
    for d in args.dates:
        log.info("=== %s ===", d)
        for name, fn in [("daily_basic", daily_basic), ("index_daily", index_daily), ("index_valuation", index_valuation)]:
            df = fn(d)
            if df is not None:
                write(name, df, d)
    log.info("=== All done ===")


if __name__ == "__main__":
    main()
