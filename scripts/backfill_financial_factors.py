"""
Backfill financial fundamental factors from fina_indicator quarterly data
into the daily factor cache Parquet files.

The fina_indicator dataset (stored in market_data/quarterly/fina_indicator/)
has quarterly financial indicators for ~744 stocks with 100% coverage of
debt ratios, turnover ratios, etc.

This script:
1. Reads the latest fina_indicator quarterly snapshot
2. Maps column names to factor cache names
3. Backfills into ALL dates that have factors_financial.parquet
4. Adds missing columns to dates that lack them
5. Creates factors_financial.parquet for dates that lack it entirely

Usage: uv run python3 scripts/backfill_financial_factors.py
"""

import time
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("backfill_financial")

CACHE_ROOT = Path("data_cache")
FACTOR_DIR = CACHE_ROOT / "factors"
FIN_INDICATOR_DIR = CACHE_ROOT / "market_data" / "quarterly" / "fina_indicator"

# Column name mapping: fina_indicator → factor_cache
# Each entry maps ONE fina_indicator column to ONE OR MORE factor cache columns
COLUMN_MAP = {
    "debt_to_assets": ["debt_asset_ratio", "leverage"],
    "current_ratio": ["current_ratio"],
    "quick_ratio": ["quick_ratio"],
    "assets_turn": ["turnover_ratio"],
    "assets_to_eqt": ["market_leverage"],
    "debt_to_eqt": ["debt_to_equity_ratio"],
    "eqt_to_debt": None,  # inverse of leverage, saved for reference
    "longdeb_to_debt": ["long_term_debt_ratio"],
}

# Also need "long_term_debt_ratio" → maps from longdeb_to_debt in fina_indicator
# And more efficiency factors for the Efficiency dimension


def load_quarterly_indicators() -> pd.DataFrame:
    """Load fina_indicator quarterly data (last 10 quarters)."""
    if not FIN_INDICATOR_DIR.exists():
        logger.error("fina_indicator directory not found: %s", FIN_INDICATOR_DIR)
        return pd.DataFrame()

    qdirs = sorted(FIN_INDICATOR_DIR.glob("report_date=*"))
    qdirs = qdirs[-10:]  # keep last 10 quarters
    if not qdirs:
        return pd.DataFrame()

    chunks = []
    for qd in qdirs:
        report_date = qd.name.split("=")[1]
        try:
            df = pd.read_parquet(qd)
            df["report_date"] = pd.to_datetime(report_date)
            chunks.append(df)
        except Exception as e:
            logger.warning("  Skipping %s: %s", report_date, e)

    if not chunks:
        return pd.DataFrame()
    return pd.concat(chunks, ignore_index=True)


def get_all_factor_dirs() -> list[Path]:
    """Get ALL date directories in the factor cache (all years)."""
    dirs = []
    for year_dir in sorted(FACTOR_DIR.iterdir()):
        if not year_dir.is_dir():
            continue
        for day_dir in sorted(year_dir.iterdir()):
            if day_dir.is_dir():
                try:
                    pd.to_datetime(day_dir.name)
                    dirs.append(day_dir)
                except Exception:
                    pass
    return dirs


def build_latest_lookup(
    fin_df: pd.DataFrame,
    report_date: str | None = None,
) -> dict[str, dict[str, float]]:
    """Build a lookup: symbol → {fin_col: value} for the latest (or specified) quarter."""
    if report_date:
        qdata = fin_df[fin_df["report_date"] == pd.to_datetime(report_date)]
    else:
        latest = fin_df["report_date"].max()
        qdata = fin_df[fin_df["report_date"] == latest]

    if qdata.empty:
        logger.error("No data for quarter %s", report_date or "latest")
        return {}

    if "ts_code" not in qdata.columns:
        logger.error("fina_indicator missing ts_code column")
        return {}

    qdata = qdata.copy()
    qdata["ts_code"] = qdata["ts_code"].str.lower()

    all_fin_cols = set()
    for targets in COLUMN_MAP.values():
        if targets:
            all_fin_cols.update(targets)

    lookup: dict[str, dict[str, float]] = {}
    for _, row in qdata.iterrows():
        symbol = row["ts_code"]
        d = {}
        for fin_col, factor_targets in COLUMN_MAP.items():
            if factor_targets is None:
                continue
            if fin_col in row.index:
                val = row[fin_col]
                if pd.notna(val):
                    d[fin_col] = float(val)
        if d:
            lookup[symbol] = d

    logger.info("Built lookup for %d symbols", len(lookup))
    return lookup


def backfill_date_dir(
    day_dir: Path,
    lookup: dict[str, dict[str, float]],
    created_or_updated: list[str],
) -> int:
    """Backfill a single date's factors_financial.parquet.

    Returns number of columns updated (or created).
    """
    financial_files = sorted(day_dir.glob("factors_financial.parquet"))

    if financial_files:
        # File exists — read it and backfill
        fp = financial_files[0]
        df = pd.read_parquet(fp)
    else:
        # No file exists — create one from scratch with date + symbol
        # Find any other factors_*.parquet to get symbols
        other_parquets = sorted(day_dir.glob("factors_*.parquet"))
        if not other_parquets:
            return 0
        df_source = pd.read_parquet(other_parquets[0])
        if "symbol" not in df_source.columns or "date" not in df_source.columns:
            return 0
        df = df_source[["date", "symbol"]].copy()
        fp = day_dir / "factors_financial.parquet"
        logger.info("  Creating %s with %d rows", day_dir.name, len(df))
        created_or_updated.append(f"{day_dir.name} (created)")

    df["symbol"] = df["symbol"].str.lower()
    updated = False

    for fin_col, factor_targets in COLUMN_MAP.items():
        if factor_targets is None:
            continue
        for factor_col in factor_targets:
            if factor_col not in df.columns:
                df[factor_col] = np.nan
                updated = True

    # Backfill values from lookup
    for fin_col, factor_targets in COLUMN_MAP.items():
        if factor_targets is None:
            continue
        for factor_col in factor_targets:
            mask = df[factor_col].isna() if factor_col in df.columns else df.index.isna()
            to_fill = mask.sum()
            if to_fill == 0:
                continue

            filled = 0
            for idx in df.index[mask]:
                symbol = df.loc[idx, "symbol"]
                if symbol in lookup and fin_col in lookup[symbol]:
                    val = lookup[symbol][fin_col]
                    if val is not None and not (isinstance(val, float) and np.isnan(val)):
                        df.loc[idx, factor_col] = float(val)
                        filled += 1

            if filled > 0:
                updated = True
                logger.info(
                    "  %s → %s: filled %d/%d NaN values",
                    fin_col, factor_col, filled, to_fill,
                )

    if updated:
        df.to_parquet(fp, index=False)
        return 1
    return 0


def main():
    t0 = time.time()
    logger.info("=" * 60)
    logger.info("Loading fina_indicator quarterly data...")

    fin = load_quarterly_indicators()
    if fin.empty:
        logger.error("No fina_indicator data loaded. Aborting.")
        return

    # Show available columns
    avail = [c for c in COLUMN_MAP if c in fin.columns]
    missing = [c for c in COLUMN_MAP if c not in fin.columns]
    logger.info("Available fina_indicator columns: %s", avail)
    if missing:
        logger.info("Missing fina_indicator columns: %s", missing)

    # Build lookup from latest quarter (2026-03-31)
    lookup = build_latest_lookup(fin, "2026-03-31")
    if not lookup:
        logger.error("Lookup empty. Aborting.")
        return

    # Get all date directories in factor cache
    date_dirs = get_all_factor_dirs()
    logger.info("Found %d total date directories in factor cache", len(date_dirs))

    # Backfill
    created_or_updated: list[str] = []
    n_updated = 0
    for ddir in date_dirs:
        n = backfill_date_dir(ddir, lookup, created_or_updated)
        n_updated += n

    logger.info("\nUpdated %d/%d date files (%.1fs)", n_updated, len(date_dirs), time.time() - t0)
    if created_or_updated:
        logger.info("Created/updated: %s", created_or_updated[:10])
        if len(created_or_updated) > 10:
            logger.info("  ... and %d more", len(created_or_updated) - 10)

    # Verification
    logger.info("\nVerification:")
    for date_str in ["2026-06-29", "2026-06-30", "2026-07-01", "2026-07-02", "2026-07-03"]:
        fp = FACTOR_DIR / "2026" / date_str / "factors_financial.parquet"
        if fp.exists():
            df = pd.read_parquet(fp)
            report = []
            for col in ["debt_asset_ratio", "current_ratio", "turnover_ratio", "leverage"]:
                if col in df.columns:
                    nona = df[col].notna().sum()
                    report.append(f"{col}={nona}")
            logger.info("  %s: %s", date_str, ", ".join(report))
        else:
            logger.info("  %s: No factors_financial.parquet", date_str)

    logger.info("Done.")


if __name__ == "__main__":
    main()
