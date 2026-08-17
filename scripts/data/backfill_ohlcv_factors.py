"""
Backfill OHLCV-derivable factors (momentum/volatility/sentiment/technical)
from market_data stock_daily parquet into factor cache.

Usage: uv run python3 scripts/data/backfill_ohlcv_factors.py
"""

import logging
import os
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.chdir(str(Path(__file__).resolve().parents[2]))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("ohlcv_backfill")

from analysis_v2.core import FactorCache
from analysis_v2.evaluation.reporting.market_assessment.factor_loader import (
    _compute_factors_from_ohlcv,
)


def _load_ohlcv_all(start: str, end: str) -> pd.DataFrame:
    """Load OHLCV for full period as a flat DataFrame."""
    cache = FactorCache()
    ohlcv = cache.load_market_panel(
        start,
        end,
        columns=["open", "high", "low", "close", "pre_close", "volume", "amount"],
    )
    if not ohlcv or "close" not in ohlcv:
        logger.error("No OHLCV data found!")
        return pd.DataFrame()

    records = []
    # Compute change_pct from close and pre_close
    if "close" in ohlcv and "pre_close" in ohlcv:
        change_pct = (ohlcv["close"] - ohlcv["pre_close"]) / ohlcv["pre_close"] * 100
        ohlcv["change_pct"] = change_pct
        logger.info(
            "Computed change_pct from pre_close: %d x %d", *ohlcv["change_pct"].shape
        )
    else:
        logger.warning("Cannot compute change_pct: missing close or pre_close")

    ohlcv_cols = list(ohlcv.keys())
    for dt in ohlcv["close"].index:
        ds = dt.strftime("%Y-%m-%d")
        row = pd.DataFrame({col: ohlcv[col].loc[dt] for col in ohlcv_cols})
        row.index.name = "symbol"
        row = row.reset_index()
        row["date"] = ds
        row["symbol"] = row["symbol"].astype(str).str.lower()
        records.append(row)

    result = pd.concat(records, ignore_index=True)
    result["date"] = pd.to_datetime(result["date"])
    logger.info(
        "Loaded OHLCV: %d records, %d dates, %d symbols",
        len(result),
        result["date"].nunique(),
        result["symbol"].nunique(),
    )
    return result


def main():
    t0 = time.time()

    logger.info("Loading OHLCV data (2025-11-01 → 2026-07-23)...")
    ohlcv_raw = _load_ohlcv_all("2025-11-01", "2026-07-23")
    if ohlcv_raw.empty:
        logger.error("No OHLCV data loaded, aborting")
        return

    ohlcv_dates = set(ohlcv_raw["date"].dt.strftime("%Y-%m-%d").unique())

    # Find dates with factor cache dir + market data that need backfill
    factor_base = Path("data_cache") / "factors"
    target_dates = []
    for yr_dir in sorted(factor_base.iterdir()):
        if not yr_dir.is_dir() or not yr_dir.name.isdigit():
            continue
        for ddir in sorted(yr_dir.iterdir()):
            ds = ddir.name
            if ds not in ohlcv_dates:
                continue
            if ds < "2026-04-01" or ds > "2026-07-23":
                continue
            if (ddir / "_ohlcv_backfill.parquet").exists():
                continue
            target_dates.append((ds, ddir))

    logger.info(
        "Dates to backfill: %d (out of %d OHLCV dates in range)",
        len(target_dates),
        len(ohlcv_dates),
    )

    if not target_dates:
        logger.info("No dates need backfill — all already have _ohlcv_backfill.parquet")
        return

    # Pre-compute: group all OHLCV by symbol for fast lookup
    # We need per-date slicing: for each target date, get all OHLCV <= that date
    # Then _compute_factors_from_ohlcv iterates per symbol

    n_processed = 0
    for i, (ds, ddir) in enumerate(target_dates):
        dt = pd.to_datetime(ds)
        hist = ohlcv_raw[ohlcv_raw["date"] <= dt].copy()
        if hist.empty:
            continue

        hist = hist.set_index(["date", "symbol"])
        factor_df = _compute_factors_from_ohlcv(hist)
        if factor_df.empty:
            logger.debug("  No factors for %s", ds)
            continue

        factor_df.index.name = "symbol"
        factor_df = factor_df.reset_index()
        factor_df.columns.name = None
        factor_df["date"] = pd.to_datetime(ds)
        factor_df["symbol"] = factor_df["symbol"].astype(str).str.lower()

        out_path = ddir / "_ohlcv_backfill.parquet"
        # Write only the columns that exist in the target dimension factors
        FILL_COLS = [
            "volatility_20",
            "volatility_60",
            "downside_risk",
            "var_95_20",
            "max_drawdown_20",
            "price_1m",
            "price_3m",
            "plrc_6",
            "plrc_12",
            "plrc_24",
            "bull_power",
            "body_ratio",
            "upper_shadow_ratio",
            "lower_shadow_ratio",
            "close_open_ratio",
            "high_low_ratio",
            "close_location_value",
            "cmf_20",
            "money_flow_20",
            "force_index",
            "volume_ratio_20",
            "ar",
            "br",
            "psy",
        ]
        available = [c for c in FILL_COLS if c in factor_df.columns]
        cols_to_save = ["date", "symbol", *available]
        factor_df[cols_to_save].to_parquet(out_path, index=False)
        n_processed += 1

        if (i + 1) % 10 == 0 or i < 5:
            logger.info(
                "  [%d/%d] %s: saved %d factors (%d symbols)",
                i + 1,
                len(target_dates),
                ds,
                len(available),
                len(factor_df),
            )

    elapsed = time.time() - t0
    logger.info(
        "Done: backfilled %d/%d dates in %.1fs", n_processed, len(target_dates), elapsed
    )


if __name__ == "__main__":
    main()
