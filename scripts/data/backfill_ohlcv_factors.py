"""
backfill_ohlcv_factors.py — Compute OHLCV-derived factors for dates with incomplete factor cache.

Usage:
    uv run python3 scripts/data/backfill_ohlcv_factors.py

Effect:
    Scans factor cache date dirs (2026-04-01 to 2026-07-15), finds trading days missing
    OHLCV-derivable factors, computes them, and saves as factors_ohlcv_backfill.parquet
    in each date directory. The market assessment pipeline automatically picks up these files.
"""

from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("backfill_ohlcv")

# Import the factor computation function from factor_loader
from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
    DIMENSION_FACTOR_MAP,
    _compute_factors_from_ohlcv,
    _build_factor_panels,
)

# OHLCV-derivable factors (subset of DIMENSION_FACTOR_MAP factors that can be computed from OHLCV)
OHLCV_DERIVABLE = {
    "volatility_20", "volatility_60", "downside_risk", "var_95_20", "max_drawdown_20",
    "price_1m", "price_3m", "plrc_6", "plrc_12", "plrc_24", "bull_power",
    "body_ratio", "upper_shadow_ratio", "lower_shadow_ratio",
    "close_open_ratio", "high_low_ratio", "close_location_value",
    "cmf_20", "money_flow_20", "force_index", "volume_ratio_20",
    "ar", "br", "psy",
}


def find_incomplete_dates(
    start_date: str = "2026-04-01",
    end_date: str = "2026-07-15",
    factor_cache: str = "data_cache/factors",
) -> list[tuple[str, list[str]]]:
    """Find trading days where OHLCV-derivable factors are missing from the cache.

    Returns:
        List of (date_str, missing_factor_list)
    """
    import pyarrow.parquet as pq
    from datetime import date, timedelta

    s = date.fromisoformat(start_date)
    e = date.fromisoformat(end_date)

    # Build set of ALL DIMENSION_FACTOR_MAP factors
    all_dim_factors = set()
    for cfg in DIMENSION_FACTOR_MAP.values():
        all_dim_factors.update(cfg.get("factors", []))

    # Only the subset we can compute from OHLCV
    computable = all_dim_factors & OHLCV_DERIVABLE

    incomplete: list[tuple[str, list[str]]] = []
    d = s
    while d <= e:
        ds = d.strftime("%Y-%m-%d")
        if d.weekday() >= 5:  # Skip weekends
            d += timedelta(days=1)
            continue

        dir_path = Path(factor_cache) / str(d.year) / ds
        if not dir_path.is_dir():
            d += timedelta(days=1)
            continue

        # Scan all parquet files for available columns
        all_cols = set()
        files = sorted(dir_path.glob("factors_*.parquet"))
        for f in files:
            try:
                pf = pq.ParquetFile(f)
                all_cols.update(set(pf.schema.names) - {"date", "symbol"})
            except Exception:
                pass

        missing = sorted(computable - all_cols)
        if missing:
            incomplete.append((ds, missing))

        d += timedelta(days=1)

    return incomplete


def load_ohlcv_history(
    earliest_lookback: str,
    latest_date: str,
    cache_dir: str = "data_cache",
) -> pd.DataFrame:
    """Load OHLCV panel data for the full range with lookback."""
    from analysis_v2.core import FactorCache

    cache = FactorCache()
    logger.info("Loading market panel %s → %s ...", earliest_lookback, latest_date)
    t0 = time.time()
    ohlcv = cache.load_market_panel(
        earliest_lookback, latest_date,
        columns=["open", "high", "low", "close", "volume", "amount", "change_pct"],
    )
    elapsed = time.time() - t0
    logger.info("Market panel loaded in %.1fs", elapsed)
    if not ohlcv or "close" not in ohlcv:
        logger.error("No OHLCV data available!")
        return pd.DataFrame()

    # Convert to (date, symbol) MultiIndex DataFrame for per-symbol lookups
    records = []
    ohlcv_cols = list(ohlcv.keys())
    for ds in ohlcv["close"].index:
        try:
            row = pd.DataFrame({col: ohlcv[col].loc[ds] for col in ohlcv_cols})
            row.index.name = "symbol"
            row = row.reset_index()
            row["date"] = ds
            row["symbol"] = row["symbol"].astype(str).str.lower()
            records.append(row)
        except Exception:
            continue

    if not records:
        return pd.DataFrame()

    raw = pd.concat(records, ignore_index=True)
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw.set_index(["date", "symbol"])
    logger.info("OHLCV data: %d rows, %d symbols, %d dates",
                len(raw), raw.index.get_level_values("symbol").nunique(),
                raw.index.get_level_values("date").nunique())
    return raw


def backfill_date(
    date_str: str,
    ohlcv: pd.DataFrame,
) -> pd.DataFrame | None:
    """Compute missing OHLCV-derivable factors for a single date.

    Returns:
        DataFrame with date, symbol columns + computed factors, or None if no data.
    """
    dt = pd.to_datetime(date_str)
    hist = ohlcv[ohlcv.index.get_level_values("date") <= dt].copy()
    if hist.empty:
        logger.warning("  No OHLCV history for %s", date_str)
        return None

    factor_df = _compute_factors_from_ohlcv(hist)
    if factor_df.empty:
        return None

    # Add date and symbol columns
    factor_df = factor_df.reset_index()
    factor_df["date"] = date_str
    factor_df["symbol"] = factor_df["symbol"].astype(str).str.lower()
    # Reorder to put date, symbol first
    cols = ["date", "symbol"] + [c for c in factor_df.columns if c not in ("date", "symbol")]
    factor_df = factor_df[cols]

    logger.info("  Computed %d factors for %s (%d symbols)",
                len(factor_df.columns) - 2, date_str, len(factor_df))
    return factor_df


def save_backfill(
    date_str: str,
    df: pd.DataFrame,
    factor_cache: str = "data_cache/factors",
) -> Path:
    """Save computed factors as factors_ohlcv_backfill.parquet in the date directory."""
    year = pd.to_datetime(date_str).year
    out_dir = Path(factor_cache) / str(year) / date_str
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "factors_ohlcv_backfill.parquet"
    df.to_parquet(out_path, index=False)
    return out_path


def main():
    import json

    logger.info("=" * 60)
    logger.info("OHLCV Factor Backfill — scan incomplete dates & compute")
    logger.info("=" * 60)

    # Step 1: Find all incomplete trading days
    t0 = time.time()
    incomplete = find_incomplete_dates()
    if not incomplete:
        logger.info("No incomplete dates found! Factor cache is already complete.")
        return

    logger.info("Found %d incomplete dates in %.1fs", len(incomplete), time.time() - t0)

    # Print summary
    total_ohlcv = sum(
        1 for _, missing in incomplete
        for f in missing if f in OHLCV_DERIVABLE
    )
    logger.info("Total missing OHLCV-derivable factor slots: %d", total_ohlcv)

    # Step 2: Load OHLCV with sufficient lookback
    # For plrc_24, need ~500 days. Use 2025-01-01 as earliest.
    earliest = "2025-01-01"
    latest = max(ds for ds, _ in incomplete)
    ohlcv = load_ohlcv_history(earliest, latest)
    if ohlcv.empty:
        logger.error("Cannot backfill: no OHLCV data")
        sys.exit(1)

    # Step 3: Backfill each incomplete date
    backfill_count = 0
    total_saved = 0
    for date_str, missing in incomplete:
        df = backfill_date(date_str, ohlcv)
        if df is not None:
            # Keep only columns that were actually missing
            keep_cols = {"date", "symbol"} | (set(missing) & set(df.columns))
            df = df[[c for c in df.columns if c in keep_cols]]
            path = save_backfill(date_str, df)
            total_saved += 1
            backfill_count += df.shape[0]  # rows × columns
        else:
            logger.warning("  No data computed for %s", date_str)

    logger.info("=" * 60)
    logger.info("Backfill complete!")
    logger.info("  Dates saved: %d/%d", total_saved, len(incomplete))
    logger.info("  Total cells computed: %d", backfill_count)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
