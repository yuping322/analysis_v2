#!/usr/bin/env python3
"""Daily news sentiment data download for AV2.

Downloads stock_news_em sentiment data, saves to:
    data_cache/market_data/daily/news_sentiment/date=YYYY-MM-DD/data.parquet

Usage:
    python scripts/research_eval/cron_news_sentiment.py                       # today
    python scripts/research_eval/cron_news_sentiment.py --backfill 2026-06-01 2026-07-20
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
logger = logging.getLogger("cron_news_sentiment")

_AV2 = Path("/Users/fengzhi/Downloads/git2/analysis_v2")
NS_DIR = _AV2 / "data_cache" / "market_data" / "daily" / "news_sentiment"
NS_DIR.mkdir(parents=True, exist_ok=True)

COL_MAP = {
    "代码": "symbol",
    "名称": "name",
    "新闻标题": "title",
    "新闻内容": "content",
    "发布时间": "pub_time",
    "新闻来源": "source",
    "新闻链接": "url",
    "情感": "sentiment",
}


def _fetch_news(date_obj: date = None) -> pd.DataFrame:
    """Download latest stock news. date_obj is informational for logging."""
    try:
        df = ak.stock_news_em()
    except Exception as e:
        logger.error("stock_news_em failed: %s", e)
        return pd.DataFrame()
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.rename(columns={k: v for k, v in COL_MAP.items() if k in df.columns})
    # Extract symbol code if in "name(code)" format
    if "symbol" in df.columns:
        df["symbol"] = df["symbol"].astype(str).str.extract(r"(\d{6})").fillna("")
    df["date"] = pd.Timestamp.now().strftime("%Y-%m-%d")
    df["_source"] = "akshare"
    return df


def download_date(d: date, force: bool = False) -> bool:
    out_dir = NS_DIR / f"date={d.isoformat()}"
    out_file = out_dir / "data.parquet"
    if out_file.exists() and not force:
        return False
    df = _fetch_news(d)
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
    ap = argparse.ArgumentParser(description="Daily news sentiment download")
    ap.add_argument(
        "date", nargs="?", default=None, help="Date YYYYMMDD (default: today)"
    )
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
