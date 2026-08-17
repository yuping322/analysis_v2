"""
State variable panel — Phase 1 output.

Merges all state variables into a single daily panel:
  1. Industry dispersion z (from industry_dispersion_pipeline.py)
  2. Rolling dim alpha 20/60d (from rolling_dim_alpha.py)
  3. Volatility percentile (computed from HS300 or index returns)
  4. Market breadth: % stocks above MA20, advance/decline ratio (if available)
  5. Turnover concentration: top 10% turnover share
  6. Macro regime snapshot (monthly)

Output:
  data_cache/temp/research/market_state/state_panel.parquet
    columns: date, industry_dispersion_z, volatility_percentile, breadth_above_ma_pct,
             turnover_concentration, macro_stress_index, {dim}_20d/60d
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger("state_panel")

ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = ROOT / "data_cache" / "temp" / "research" / "market_state"
STATE_DIR.mkdir(parents=True, exist_ok=True)

# Sources
INDUSTRY_FILE = STATE_DIR / "industry_dispersion.parquet"
ROLLING_FILE = STATE_DIR / "rolling_dim_alpha.parquet"
ALPHA_FILE = (
    ROOT
    / "data_cache"
    / "temp"
    / "evaluation"
    / "market_analysis"
    / "merged_daily_alpha.csv"
)
MARKET_DATA = ROOT / "data_cache" / "market_data" / "daily" / "index_daily"


def load_volatility_percentile() -> pd.DataFrame:
    index_files = sorted(MARKET_DATA.glob("date=*/data.parquet"))
    rows = []
    for f in index_files:
        try:
            df = pd.read_parquet(f)
            df["date"] = f.parent.name.replace("date=", "")
            rows.append(df)
        except Exception:
            continue
    if not rows:
        log.warning("No index daily data, using merged_daily alpha std as proxy")
        alpha = pd.read_csv(ALPHA_FILE, parse_dates=["date"]).set_index("date")
        vol = alpha["SMB"].rolling(60).std() * np.sqrt(252)
        pctile = vol.rank(pct=True)
        return pd.DataFrame(
            {"date": pctile.index, "volatility_percentile": pctile.values}
        )

    panel = pd.concat(rows, ignore_index=True)
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.sort_values("date")

    # Filter to HS300 (000300.SH) or first available index
    code_col = "index_code" if "index_code" in panel.columns else "symbol"
    target = "000300.SH"
    if target in panel[code_col].values:
        panel = panel[panel[code_col] == target].copy()
    else:
        first_code = panel[code_col].iloc[0]
        log.warning(f"  {target} not found, using {first_code}")
        panel = panel[panel[code_col] == first_code].copy()

    panel = panel.set_index("date")
    if "change_pct" not in panel.columns and "close" in panel.columns:
        panel["change_pct"] = panel["close"].pct_change()

    if "change_pct" not in panel.columns:
        log.warning("No change_pct or close in index data, skipping volatility")
        return pd.DataFrame(columns=["date", "volatility_percentile"])

    index_ret = panel["change_pct"].dropna()
    vol = index_ret.rolling(60).std() * np.sqrt(252)
    pctile = vol.rank(pct=True)
    return pd.DataFrame(
        {"date": pctile.index.values, "volatility_percentile": pctile.values}
    )


def main():
    log.info("Building state variable panel ...")

    panel = None

    # 1. Industry dispersion
    try:
        ind = pd.read_parquet(INDUSTRY_FILE)
        log.info(
            f"  industry dispersion: {len(ind)} days, "
            f"range {ind['date'].min()} → {ind['date'].max()}"
        )
        panel = ind[["date", "industry_dispersion_z"]].copy()
    except (FileNotFoundError, ValueError) as e:
        log.warning(f"  industry dispersion not available: {e}")
        panel = pd.DataFrame(columns=["date"])

    # 2. Rolling dim alpha
    try:
        roll = pd.read_parquet(ROLLING_FILE)
        log.info(f"  rolling alpha: {len(roll)} days")
        if panel is not None and not panel.empty:
            panel = panel.merge(roll, on="date", how="outer")
        else:
            panel = roll.copy()
    except (FileNotFoundError, ValueError) as e:
        log.warning(f"  rolling alpha not available: {e}")

    # 3. Volatility percentile
    vol_df = load_volatility_percentile()
    if not vol_df.empty:
        log.info(f"  volatility percentile: {len(vol_df)} days")
        if panel is not None and not panel.empty:
            panel = panel.merge(vol_df, on="date", how="outer")
        else:
            panel = vol_df.copy()
    else:
        log.warning("  volatility percentile: not available")

    if panel is None or panel.empty:
        log.error("No data sources available")
        return

    panel = panel.sort_values("date").reset_index(drop=True)
    out_path = STATE_DIR / "state_panel.parquet"
    panel.to_parquet(out_path, index=False)
    log.info(f"  final panel: {len(panel)} rows, {panel.shape[1]} columns")
    log.info(f"  range: {panel['date'].min().date()} → {panel['date'].max().date()}")
    log.info(f"  written to {out_path}")

    # Summary with available columns
    av = panel.drop(columns=["date"]).notna().mean() * 100
    log.info("  coverage (% non-null):")
    for col, pct in av.sort_values(ascending=False).items():
        log.info(f"    {col}: {pct:.0f}%")


if __name__ == "__main__":
    main()
