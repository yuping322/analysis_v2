"""
Rolling dimension alpha — Phase 1, variable #2.

Computes rolling 20/60 trading-day mean alpha for each of the 13 dimensions
from merged_daily_alpha.csv.

Output:
  data_cache/temp/research/market_state/rolling_dim_alpha.parquet
    columns: date, {dim}_20d, {dim}_60d  (bp)
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger("rolling_dim_alpha")

ROOT = Path(__file__).resolve().parent.parent
ALPHA_FILE = (
    ROOT
    / "data_cache"
    / "temp"
    / "evaluation"
    / "market_analysis"
    / "merged_daily_alpha.csv"
)
OUT_DIR = ROOT / "data_cache" / "temp" / "research" / "market_state"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DIM_NAMES = [
    "Defense",
    "Alpha",
    "SMB",
    "Theme",
    "Activity",
    "Oscillator",
    "Growth",
    "Leverage",
    "Accounting",
    "Liquidity",
    "Efficiency",
    "CashFlow",
    "Analyst",
]
KEY_DIMS = ["SMB", "Theme", "Defense", "Activity", "Alpha"]


def main():
    log.info(f"Loading {ALPHA_FILE} ...")
    df = pd.read_csv(ALPHA_FILE, parse_dates=["date"])
    df = df.sort_values("date").set_index("date")
    log.info(
        f"  shape: {df.shape}, range: {df.index.min().date()} → {df.index.max().date()}"
    )

    windows = [20, 60]
    panels = []
    for w in windows:
        # Compute rolling mean column-by-column so NaN in one dim doesn't cascade
        roll = pd.DataFrame(index=df.index)
        for col in DIM_NAMES:
            if col in df.columns:
                rolled = df[col].rolling(w, min_periods=w // 2).mean()
                roll[f"{col}_{w}d"] = rolled
        panels.append(roll)

    combined = pd.concat(panels, axis=1).reset_index().dropna(how="all")
    out_path = OUT_DIR / "rolling_dim_alpha.parquet"
    combined.to_parquet(out_path, index=False)
    log.info(f"  written {len(combined)} rows to {out_path}")

    relevant = [c for c in combined.columns if any(d in c for d in KEY_DIMS)]
    for c in relevant:
        series = combined[c].dropna() * 10000
        period = c.split("_")[-1]
        log.info(
            f"  {c}: mean={series.mean():+.2f} bp, std={series.std():.2f}, "
            f"min={series.min():+.2f}, max={series.max():+.2f}"
        )


if __name__ == "__main__":
    main()
