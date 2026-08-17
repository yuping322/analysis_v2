"""Compute industry dummy factors from SW industry classification.

Reads meta/industry/ data, one-hot encodes industry_l1 into binary columns,
and writes factors_sector.parquet to each daily factor directory.

Usage:
    uv run python scripts/data/compute_industry_dummies.py
    uv run python scripts/data/compute_industry_dummies.py --start 2026-06-01 --end 2026-07-03
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("compute_industry_dummies")


CACHE_DIR = Path("data_cache")
INDUSTRY_DIR = CACHE_DIR / "market_data" / "meta" / "industry"
FACTOR_DIR = CACHE_DIR / "factors"


def find_latest_industry_folder() -> Path | None:
    """Find the latest fetch_date= directory in the industry meta dir."""
    matches = sorted(INDUSTRY_DIR.glob("fetch_date=*"))
    return matches[-1] if matches else None


def load_industry_data() -> pd.DataFrame:
    """Load industry data and create one-hot encoded dummies."""
    folder = find_latest_industry_folder()
    if folder is None:
        logger.error("No industry data found in %s", INDUSTRY_DIR)
        sys.exit(1)

    fp = folder / "data.parquet"
    df = pd.read_parquet(fp)
    df["symbol"] = df["symbol"].str.lower().str.strip()

    logger.info("Loaded industry data: %d symbols from %s", len(df), fp)

    # One-hot encode industry_l1
    dummies = pd.get_dummies(df["industry_l1"], prefix="", prefix_sep="")
    # Sanitize column names: replace spaces/special chars with _
    dummies.columns = [
        c.replace(" ", "_").replace("(", "").replace(")", "") for c in dummies.columns
    ]
    dummies = dummies.astype(np.int8)

    result = pd.concat([df[["symbol"]], dummies], axis=1)

    # Drop the original industry columns (keep only dummies)
    logger.info("Created %d industry dummy columns", len(dummies.columns))
    logger.info("Sample columns: %s", list(dummies.columns[:5]))

    # Verify all dummy columns sum to at least some value (not all zeros)
    col_sums = dummies.sum()
    zero_cols = list(col_sums[col_sums == 0].index)
    if zero_cols:
        logger.warning("Zerofill columns (no stocks): %s", zero_cols[:10])

    return result


def write_sector_factors(
    ind_df: pd.DataFrame,
    start_date: str | None = None,
    end_date: str | None = None,
    dry_run: bool = False,
) -> int:
    """Write factors_sector.parquet to each daily factor directory."""
    s_dt = pd.to_datetime(start_date) if start_date else pd.Timestamp("2000-01-01")
    e_dt = pd.to_datetime(end_date) if end_date else pd.Timestamp("2030-12-31")

    target_dirs = []
    for year_dir in sorted(FACTOR_DIR.iterdir()):
        if not year_dir.is_dir() or not year_dir.name.isdigit():
            continue
        for subdir in sorted(year_dir.iterdir()):
            if not subdir.is_dir():
                continue
            try:
                dt = pd.to_datetime(subdir.name)
                if s_dt <= dt <= e_dt:
                    target_dirs.append(subdir)
            except Exception:
                pass

    target_dirs.sort()
    logger.info("Found %d daily factor directories in date range", len(target_dirs))

    written = 0
    for d in target_dirs:
        # Check if any factor files already exist in this directory
        existing = list(d.glob("factors_*.parquet"))
        if not existing:
            logger.debug("Skipping %s: no factor files", d)
            continue

        # Load one existing file to get the symbol list for this date
        ref = pd.read_parquet(existing[0], columns=["symbol"])
        ref["symbol"] = ref["symbol"].str.lower().str.strip()
        date_symbols = ref["symbol"].unique()

        # Merge industry data: only keep symbols present in this date's factors
        merged = ind_df[ind_df["symbol"].isin(date_symbols)].copy()
        if merged.empty:
            logger.debug("Skipping %s: no industry overlap", d)
            continue

        # Add date column
        merged.insert(0, "date", d.name)

        # Also add missing symbols as rows with NA dummies
        missing_syms = set(date_symbols) - set(merged["symbol"])
        if missing_syms:
            missing_rows = []
            for sym in missing_syms:
                row = {"date": d.name, "symbol": sym}
                for col in ind_df.columns:
                    if col != "symbol":
                        row[col] = np.int8(0)
                missing_rows.append(row)
            if missing_rows:
                missing_df = pd.DataFrame(missing_rows)
                merged = pd.concat([merged, missing_df], ignore_index=True)

        # Sort
        merged = merged.sort_values("symbol").reset_index(drop=True)

        if dry_run:
            logger.info(
                "  [DRY RUN] Would write: %s/factors_sector.parquet (%d rows, %d cols)",
                d,
                len(merged),
                len(merged.columns),
            )
            written += 1
            continue

        out_path = d / "factors_sector.parquet"
        merged.to_parquet(out_path, index=False)
        written += 1

        if written % 10 == 0:
            logger.info(
                "  Wrote %s/factors_sector.parquet (%d/%d)",
                d,
                written,
                len(target_dirs),
            )

    logger.info(
        "Written %d sector factor files%s", written, " (dry-run)" if dry_run else ""
    )
    return written


def main():
    parser = argparse.ArgumentParser(description="Compute industry dummy factors")
    parser.add_argument(
        "--start", default="2026-06-01", help="Start date (default: 2026-06-01)"
    )
    parser.add_argument(
        "--end", default="2026-07-03", help="End date (default: 2026-07-03)"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Preview without writing"
    )
    args = parser.parse_args()

    ind_df = load_industry_data()
    write_sector_factors(
        ind_df, start_date=args.start, end_date=args.end, dry_run=args.dry_run
    )

    logger.info("Done.")


if __name__ == "__main__":
    main()
