#!/usr/bin/env python3
"""Daily consensus/analyst snapshots data download for AV2.

Downloads stock_analyst_detail_em for latest analyst rating data,
saves to: data_cache/market_data/daily/consensus_snapshots/date=YYYY-MM-DD/data.parquet

Usage:
    python scripts/research_eval/cron_consensus_snapshots.py                          # today
    python scripts/research_eval/cron_consensus_snapshots.py --backfill 2024-01-01 2026-07-20
"""
from __future__ import annotations
import argparse, logging
from datetime import date, datetime, timedelta
from pathlib import Path
import akshare as ak
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("cron_consensus")

_AV2 = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
CS_DIR = _AV2 / "data_cache" / "market_data" / "daily" / "consensus_snapshots"
CS_DIR.mkdir(parents=True, exist_ok=True)


def _fetch_analyst() -> pd.DataFrame:
    """Download latest analyst rating data."""
    try:
        df = ak.stock_analyst_detail_em()
    except Exception as e:
        logger.error("stock_analyst_detail_em failed: %s", e)
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    df["date"] = pd.Timestamp.now().strftime("%Y-%m-%d")
    df["_source"] = "akshare"
    return df


def download_date(d: date, force: bool = False) -> bool:
    out_dir = CS_DIR / f"date={d.isoformat()}"
    out_file = out_dir / "data.parquet"
    if out_file.exists() and not force:
        return False
    df = _fetch_analyst()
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
            skipped += 1; d += timedelta(days=1); continue
        logger.info("Fetching %s...", d)
        if download_date(d):
            downloaded += 1
        else:
            skipped += 1
        d += timedelta(days=1)
    return downloaded, skipped


def main():
    ap = argparse.ArgumentParser(description="Daily consensus snapshots download")
    ap.add_argument("date", nargs="?", default=None, help="Date YYYYMMDD (default: today)")
    ap.add_argument("--backfill", nargs=2, metavar=("START", "END"))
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
