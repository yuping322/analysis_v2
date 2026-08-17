#!/usr/bin/env python3
"""Resample daily data to weekly/monthly to update summary tables"""

from __future__ import annotations

import logging
import sys
from datetime import datetime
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
            LOG_DIR / f"weekly_monthly_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log",
            encoding="utf-8",
        ),
    ],
)
logger = logging.getLogger("weekly_monthly")

DATA_DIR = PROJECT_ROOT / "data_cache" / "market_data" / "daily"


def read_all_sorted(table: str, cols: list[str] | None = None) -> pd.DataFrame:
    """Read all partitions of a table, sorted by date and symbol."""
    table_dir = DATA_DIR / table
    if not table_dir.exists():
        return pd.DataFrame()
    parts = sorted(
        [d for d in table_dir.iterdir() if d.is_dir() and d.name.startswith("date=")]
    )
    if not parts:
        return pd.DataFrame()

    chunks = []
    for p in parts:
        fp = p / "data.parquet"
        if fp.exists():
            try:
                df = pd.read_parquet(fp, columns=cols)
                if not df.empty:
                    chunks.append(df)
            except Exception as e:
                logger.debug("  read %s: %s", p.name, e)

    if not chunks:
        return pd.DataFrame()
    result = pd.concat(chunks, ignore_index=True)
    if "date" in result.columns and "symbol" in result.columns:
        result = result.sort_values(["date", "symbol"]).reset_index(drop=True)
    return result


def resample_and_save(source_table: str, target_table: str, freq: str, freq_label: str):
    """Resample daily data to weekly/monthly and save."""
    logger.info("\n=== %s → %s (freq=%s) ===", source_table, target_table, freq)

    # Read daily data
    cols_needed = ["date", "symbol", "open", "high", "low", "close", "volume", "amount"]
    df = read_all_sorted(source_table, cols=cols_needed)
    if df.empty:
        logger.warning("  No source data!")
        return

    logger.info("  Read %d rows from %s", len(df), source_table)

    # Filter to recent data (only last 2 years for speed)
    df["date"] = pd.to_datetime(df["date"])
    cutoff = df["date"].max() - pd.Timedelta(days=730)
    df = df[df["date"] >= cutoff].copy()
    logger.info("  After date filter (2yr): %d rows", len(df))

    # Get existing target dates to avoid redundant work
    target_dir = DATA_DIR / target_table
    existing_dates = set()
    if target_dir.exists():
        existing_dates = {
            d.name.replace("date=", "")
            for d in target_dir.iterdir()
            if d.is_dir() and d.name.startswith("date=")
        }
    logger.info("  Existing target dates: %d", len(existing_dates))

    # For weekly: find the last Friday that we already have data for
    # For monthly: find the last month end
    if freq == "W":
        # Find the last week end in existing data
        last_existing = None
        for d in sorted(existing_dates):
            if d >= "2026-05-08":  # current last date
                last_existing = d
        if last_existing:
            start_date = pd.Timestamp(last_existing) - pd.Timedelta(days=7)
            df = df[df["date"] > start_date].copy()
            logger.info("  Filtered to after %s: %d rows", start_date, len(df))

    if df.empty:
        logger.warning("  No data to resample!")
        return

    # Resample per symbol
    df = df.set_index("date")
    total_saved = 0

    for sym, grp in df.groupby("symbol"):
        try:
            resampled = (
                grp.resample(freq)
                .agg(
                    {
                        "open": "first",
                        "high": "max",
                        "low": "min",
                        "close": "last",
                        "volume": "sum",
                        "amount": "sum",
                    }
                )
                .dropna(subset=["close"])
                .reset_index()
            )

            resampled["symbol"] = sym

            # Remove existing dates
            existing_this = set(resampled["date"].dt.strftime("%Y-%m-%d"))
            new_dates = existing_this - existing_dates
            if not new_dates:
                continue

            new_df = resampled[
                resampled["date"].dt.strftime("%Y-%m-%d").isin(new_dates)
            ]

            # Save
            for ds, row_grp in new_df.groupby(new_df["date"].dt.strftime("%Y-%m-%d")):
                od = DATA_DIR / target_table / f"date={ds}"
                od.mkdir(parents=True, exist_ok=True)
                fp = od / "data.parquet"

                save_df = row_grp.drop(columns=["date"])
                save_df["date"] = pd.Timestamp(ds).asm8.astype("datetime64[us]")
                save_df["_source"] = "resampled"

                if fp.exists():
                    old = pd.read_parquet(fp)
                    merged = pd.concat([old, save_df], ignore_index=True)
                    merged = merged.drop_duplicates(subset=["symbol"], keep="last")
                    merged.to_parquet(fp, index=False, compression="zstd")
                else:
                    save_df.to_parquet(fp, index=False, compression="zstd")
                total_saved += len(save_df)

        except Exception as e:
            logger.debug("  Error for %s: %s", sym, e)
            continue

    logger.info("  Saved %d total rows to %s", total_saved, target_table)


def main():
    logger.info("=== Weekly/Monthly Update started ===")

    # Update stock_weekly from stock_daily
    resample_and_save("stock_daily", "stock_weekly", "W-FRI", "weekly")

    # Update stock_monthly from stock_daily
    resample_and_save("stock_daily", "stock_monthly", "M", "monthly")

    # Update index_weekly from index_daily
    resample_and_save("index_daily", "index_weekly", "W-FRI", "weekly")

    # Update index_monthly from index_daily
    resample_and_save("index_daily", "index_monthly", "M", "monthly")

    logger.info("\n=== Done ===")


if __name__ == "__main__":
    main()
