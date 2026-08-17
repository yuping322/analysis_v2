#!/usr/bin/env python3
"""Fast vectorized resample of daily data to weekly/monthly.

Uses groupby + resample which is much faster than per-symbol loops.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

import dotenv
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
dotenv.load_dotenv(PROJECT_ROOT / ".env", override=True)
sys.path.insert(0, str(PROJECT_ROOT))

LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(
            LOG_DIR / f"resample_fast_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
            encoding="utf-8",
        ),
    ],
)
logger = logging.getLogger("resample_fast")

DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"


def resample_vectorized(source: str, target: str, freq: str):
    """Vectorized resample using groupby + resample."""
    logger.info("\n=== %s → %s (freq=%s) ===", source, target, freq)

    src_dir = DATA_DIR / source
    if not src_dir.exists():
        logger.warning("  %s not found", source)
        return

    # Read all recent partitions (last 2 years for speed)
    parts = sorted(
        [d for d in src_dir.iterdir() if d.is_dir() and d.name.startswith("date=")]
    )
    cutoff_date = datetime.now() - timedelta(days=730)
    recent_parts = [
        p
        for p in parts
        if p.name.replace("date=", "") >= cutoff_date.strftime("%Y-%m-%d")
    ]

    if not recent_parts:
        recent_parts = parts[-200:]  # last 200 partitions

    chunks = []
    for p in recent_parts:
        fp = p / "data.parquet"
        if fp.exists():
            try:
                df = pd.read_parquet(
                    fp,
                    columns=[
                        "date",
                        "symbol",
                        "open",
                        "high",
                        "low",
                        "close",
                        "volume",
                        "amount",
                    ],
                )
                if not df.empty:
                    chunks.append(df)
            except:
                pass

    if not chunks:
        logger.warning("  No data read!")
        return

    daily = pd.concat(chunks, ignore_index=True)
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.set_index("date").sort_index()

    logger.info(
        "  Read %d rows, symbols=%d, date=%s to %s",
        len(daily),
        daily["symbol"].nunique(),
        daily.index.min().date(),
        daily.index.max().date(),
    )

    # Get existing target dates
    tgt_dir = DATA_DIR / target
    existing_dates = set()
    if tgt_dir.exists():
        existing_dates = {
            d.name.replace("date=", "")
            for d in tgt_dir.iterdir()
            if d.is_dir() and d.name.startswith("date=")
        }

    logger.info("  Existing %s dates: %d", target, len(existing_dates))

    # Vectorized resample: groupby symbol then resample
    resampled = (
        daily.groupby("symbol")
        .resample(freq)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            amount=("amount", "sum"),
        )
        .dropna(subset=["close"])
        .reset_index()
    )

    logger.info("  Resampled to %d rows", len(resampled))

    # Filter to new dates only
    resampled["date_str"] = resampled["date"].dt.strftime("%Y-%m-%d")
    resampled = resampled[~resampled["date_str"].isin(existing_dates)].copy()
    logger.info("  After removing existing dates: %d rows", len(resampled))

    if resampled.empty:
        logger.info("  Nothing new to save!")
        return

    # Add _source
    resampled["_source"] = "resampled"

    # Save partition by partition
    total = 0
    for ds, grp in resampled.groupby("date_str"):
        od = DATA_DIR / target / f"date={ds}"
        od.mkdir(parents=True, exist_ok=True)
        fp = od / "data.parquet"

        save_df = grp[
            ["symbol", "open", "high", "low", "close", "volume", "amount", "_source"]
        ].copy()
        save_df["date"] = pd.Timestamp(ds).asm8.astype("datetime64[us]")

        if fp.exists():
            old = pd.read_parquet(fp)
            merged = pd.concat([old, save_df], ignore_index=True)
            merged = merged.drop_duplicates(subset=["symbol"], keep="last")
            merged.to_parquet(fp, index=False, compression="zstd")
        else:
            save_df.to_parquet(fp, index=False, compression="zstd")
        total += len(save_df)

    logger.info("  Saved %d rows to %s", total, target)


def main():
    logger.info("=== Fast Resample started ===")

    # Only do weekly (monthly from daily is also fast with vectorized approach)
    resample_vectorized("stock_daily", "stock_weekly", "W-FRI")
    resample_vectorized("stock_daily", "stock_monthly", "M")
    resample_vectorized("index_daily", "index_weekly", "W-FRI")
    resample_vectorized("index_daily", "index_monthly", "M")

    logger.info("\n=== Done ===")


if __name__ == "__main__":
    main()
