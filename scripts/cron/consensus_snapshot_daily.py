#!/usr/bin/env python3
"""
consensus_snapshot_daily.py — 分析师一致预期快照每日积累

每天 18:30 运行, 下载分析师预测数据,
存为 data_cache/consensus_snapshots/date=YYYY-MM-DD/analyst_forecast.parquet。

数据来源: akshare stock_analyst_detail 或 stock_analyst_rank
列: symbol, eps_mean, eps_min, eps_max, num_analysts, target_price_mean, ...

用法:
    python scripts/cron/consensus_snapshot_daily.py
    python scripts/cron/consensus_snapshot_daily.py --start 2026-01-01 --end 2026-06-30
    python scripts/cron/consensus_snapshot_daily.py --date 2026-07-19
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

CONSENSUS_DIR = _PROJECT_ROOT / "data_cache" / "consensus_snapshots"

def fetch_analyst_forecast(date: str) -> pd.DataFrame | None:
    """下载单日分析师预测数据。

    Returns:
        DataFrame: symbol, eps_mean, eps_min, eps_max, num_analysts, ...
        None if no data
    """
    try:
        import akshare as ak
        df = ak.stock_analyst_detail_em(date=date.replace("-", ""))
        if df is not None and not df.empty:
            # Rename columns to standard format
            col_map = {
                "股票代码": "symbol", "代码": "symbol", "code": "symbol",
                "最新价": "latest_price",
                "目标价": "target_price_mean", "目标价-平均": "target_price_mean",
                "EPS": "eps_mean", "每股收益": "eps_mean",
                "评级": "rating",
                "研报数": "num_analysts", "报告数": "num_analysts",
            }
            df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
            if df.empty:
                return None
            return df
    except Exception as e:
        logger.debug("akshare stock_analyst_detail_em: %s", e)

    # Fallback: try analyst rank
    try:
        import akshare as ak
        df = ak.stock_analyst_rank_em(date=date.replace("-", ""))
        if df is not None and not df.empty:
            return df
    except Exception:
        pass

    return None

def fetch_batch(start: str, end: str) -> dict[str, pd.DataFrame]:
    """批量下载分析师预测数据."""
    results = {}
    current = datetime.strptime(start, "%Y-%m-%d")
    end_dt = datetime.strptime(end, "%Y-%m-%d")

    while current <= end_dt:
        date_str = current.strftime("%Y-%m-%d")
        snap_dir = CONSENSUS_DIR / f"date={date_str}"
        snap_file = snap_dir / "analyst_forecast.parquet"

        if snap_file.exists():
            logger.info("Skipping %s (exists)", date_str)
            current += timedelta(days=1)
            continue

        df = fetch_analyst_forecast(date_str)
        if df is not None:
            snap_dir.mkdir(parents=True, exist_ok=True)
            df.to_parquet(snap_file, index=False)
            results[date_str] = df
            logger.info("Saved %s: %d rows", date_str, len(df))
        else:
            logger.warning("No data for %s", date_str)

        current += timedelta(days=1)

    return results

def check_coverage():
    """Check how many dates have snapshots."""
    if not CONSENSUS_DIR.exists():
        print("No consensus_snapshots directory found.")
        return

    dates = sorted(
        d.name[len("date="):]
        for d in CONSENSUS_DIR.iterdir()
        if d.is_dir() and d.name.startswith("date=")
    )
    print(f"Total snapshot dates: {len(dates)}")
    if dates:
        print(f"Range: {dates[0]} to {dates[-1]}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyst consensus snapshot downloader")
    parser.add_argument("--date", type=str, help="Single date YYYY-MM-DD")
    parser.add_argument("--start", type=str, help="Start date YYYY-MM-DD")
    parser.add_argument("--end", type=str, help="End date YYYY-MM-DD")
    parser.add_argument("--check", action="store_true", help="Check coverage")
    args = parser.parse_args()

    if args.check:
        check_coverage()
    elif args.date:
        fetch_batch(args.date, args.date)
    elif args.start and args.end:
        fetch_batch(args.start, args.end)
    else:
        # Default: today
        today = datetime.now().strftime("%Y-%m-%d")
        fetch_batch(today, today)
