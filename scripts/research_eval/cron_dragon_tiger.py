#!/usr/bin/env python3
"""Daily dragon tiger (龙虎榜) data download script for AV2.

Usage:
    python scripts/research_eval/cron_dragon_tiger.py                     # today
    python scripts/research_eval/cron_dragon_tiger.py 20260720            # specific date
    python scripts/research_eval/cron_dragon_tiger.py --backfill 2026-07-03 2026-07-20

Designed to run as a daily cron job. Idempotent — skips existing dates.
"""

from __future__ import annotations

import argparse
import logging
from datetime import date, datetime, timedelta
from pathlib import Path

import akshare as ak
import pandas as pd

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("cron_dragon_tiger")

_AV2 = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
DT_DIR = _AV2 / "data_cache" / "market_data" / "daily" / "dragon_tiger_detail"
DT_DIR.mkdir(parents=True, exist_ok=True)


def _fetch_date(d: date) -> pd.DataFrame:
    date_str = d.strftime("%Y%m%d")
    try:
        df = ak.stock_lhb_detail_daily_sina(date=date_str)
    except Exception as e:
        logger.warning("sina API failed for %s: %s", date_str, e)
        try:
            df = ak.stock_lhb_detail_em(date=date_str)
        except Exception as e2:
            logger.error("Both APIs failed for %s: %s", date_str, e2)
            return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    df["date"] = pd.to_datetime(d)
    df["_source"] = "akshare"
    return df


def download_date(d: date, force: bool = False) -> bool:
    out_dir = DT_DIR / f"date={d.isoformat()}"
    out_file = out_dir / "data.parquet"
    if out_file.exists() and not force:
        return False
    df = _fetch_date(d)
    if df.empty:
        return False
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_file, index=False)
    logger.info("saved %d rows -> %s", len(df), out_file)
    return True


def backfill(start: date, end: date) -> tuple[int, int]:
    downloaded = skipped = 0
    d = start
    while d <= end:
        if d.weekday() >= 5:
            skipped += 1
            d += timedelta(days=1)
            continue
        logger.info("Fetching %s...", d)
        if download_date(d):
            downloaded += 1
        else:
            skipped += 1
        d += timedelta(days=1)
    return downloaded, skipped


def main():
    ap = argparse.ArgumentParser(description="Daily dragon tiger download")
    ap.add_argument(
        "date", nargs="?", default=None, help="Date YYYYMMDD (default: today)"
    )
    ap.add_argument(
        "--backfill", nargs=2, metavar=("START", "END"), help="Backfill range"
    )
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.backfill:
        start = date.fromisoformat(args.backfill[0])
        end = date.fromisoformat(args.backfill[1])
        logger.info("Backfill: %s -> %s", start, end)
        d, s = backfill(start, end)
        logger.info("Done. Downloaded: %d, Skipped: %d", d, s)
    else:
        d = datetime.strptime(args.date, "%Y%m%d").date() if args.date else date.today()
        logger.info("Downloading %s...", d)
        ok = download_date(d, force=args.force)
        logger.info("Done." if ok else "No new data.")


if __name__ == "__main__":
    main()
