"""
Reproducible industry dispersion pipeline — Phase 1, variable #1.

Constructs:
  industry_dispersion_z = zscore(mean(top3_industry_20d_ret) - mean(bot3_industry_20d_ret))
  with 252-trading-day rolling z-score window.

Output:
  data_cache/temp/research/market_state/industry_dispersion.parquet
    columns: date, industry_dispersion_z, industry_topbot_bp, industry_n_available

References:
  - validate_blind_spots.py:compute_industry_momentum (original prototype)
  - docs/market_dimension_analysis.md §Dim14 (final rule definitions)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger("industry_dispersion")

ROOT = Path(__file__).resolve().parent.parent
INDUSTRY_DIR = ROOT / "data_cache" / "market_data" / "daily" / "industry_daily"
OUT_DIR = ROOT / "data_cache" / "temp" / "research" / "market_state"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_industry_prices() -> pd.DataFrame:
    rows = []
    for f in sorted(INDUSTRY_DIR.glob("date=*/data.parquet")):
        try:
            df = pd.read_parquet(f)
            if "industry_name" in df.columns and "close" in df.columns:
                df["date"] = f.parent.name.replace("date=", "")
                rows.append(df[["date", "industry_name", "close"]])
        except Exception:
            continue
    if not rows:
        raise FileNotFoundError(f"No industry data found under {INDUSTRY_DIR}")
    data = pd.concat(rows, ignore_index=True)
    data["date"] = pd.to_datetime(data["date"])
    return data


def compute_dispersion_z(
    prices: pd.DataFrame, lookback: int = 20, z_window: int = 252
) -> pd.DataFrame:
    pivot = prices.pivot_table(
        index="date", columns="industry_name", values="close", aggfunc="first"
    ).sort_index()
    rets = pivot.pct_change(lookback)
    spread = rets.apply(
        lambda r: (
            (r.nlargest(3).mean() - r.nsmallest(3).mean())
            if r.notna().sum() >= 6
            else np.nan
        ),
        axis=1,
    )
    spread.name = "industry_topbot_bp"
    z = spread.sub(spread.rolling(z_window).mean()).div(spread.rolling(z_window).std())
    z.name = "industry_dispersion_z"
    n = pivot.notna().sum(axis=1)
    n.name = "industry_n_available"
    result = pd.concat([z, spread * 10000, n], axis=1).dropna(
        subset=["industry_dispersion_z"]
    )
    return result.reset_index()


def main():
    log.info("Loading industry daily prices ...")
    prices = load_industry_prices()
    log.info(
        f"  loaded {len(prices)} rows, {prices['date'].nunique()} days, "
        f"{prices['industry_name'].nunique()} industries"
    )

    result = compute_dispersion_z(prices)
    log.info(
        f"  output: {len(result)} days, "
        f"range {result['date'].min().date()} → {result['date'].max().date()}"
    )

    out_path = OUT_DIR / "industry_dispersion.parquet"
    result.to_parquet(out_path, index=False)
    log.info(f"  written to {out_path}")

    # Quick stats summary
    z = result["industry_dispersion_z"]
    log.info(
        f"  z-score: min={z.min():.2f}, max={z.max():.2f}, "
        f"mean={z.mean():.2f}, std={z.std():.2f}"
    )
    for threshold in [1.0, 1.5]:
        pct_above = (z > threshold).mean() * 100
        log.info(f"  z > {threshold}: {pct_above:.1f}% of days")
    for threshold in [-1.0, -1.5]:
        pct_below = (z < threshold).mean() * 100
        log.info(f"  z < {threshold}: {pct_below:.1f}% of days")


if __name__ == "__main__":
    main()
