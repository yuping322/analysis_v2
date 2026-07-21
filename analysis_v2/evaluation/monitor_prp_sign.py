#!/usr/bin/env python3
"""PRP sign-flip monitor: compute rolling 2-month OOS IC and auto-zero weight.

Triggered when PRP's OOS IC direction flips again after the initial IS→OOS flip
(IS IC = -0.079 → OOS IC = +0.031).  If the rolling 2-month mean IC sign matches
the IS sign (negative), weight is set to 0.

Usage:
    python -m analysis_v2.evaluation.monitor_prp_sign [--days 40]
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

_ANALYSIS_V2 = Path(__file__).resolve().parents[2]  # repo root (analysis_v2/)
_PROJECT = _ANALYSIS_V2  # production repo root (analysis_v2/)

sys.path.insert(0, str(_ANALYSIS_V2))
sys.path.insert(0, str(_PROJECT))

from analysis_v2.factors import FactorRegistry

# ---- Local helpers ----
def _load_stock_wide(start: str | None = None, end: str | None = None):
    """Load stock daily close as wide panel (date x symbol) from data/stocks/."""
    stocks_dir = Path(__file__).resolve().parents[2] / "data" / "stocks"
    if not stocks_dir.exists():
        logger.warning("Stock data dir not found: %s", stocks_dir)
        return None
    paths = sorted(stocks_dir.glob("sh_*.parquet")) + sorted(stocks_dir.glob("sz_*.parquet"))
    close_dict = {}
    for p in paths:
        try:
            df = pd.read_parquet(p, columns=["trade_date", "stock_code", "close"])
        except Exception:
            continue
        if df.empty:
            continue
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        if start:
            df = df[df["trade_date"] >= pd.Timestamp(start)]
        if end:
            df = df[df["trade_date"] <= pd.Timestamp(end)]
        for _, row in df.iterrows():
            close_dict.setdefault(row["trade_date"], {})[row["stock_code"]] = row["close"]
    if not close_dict:
        return None
    return pd.DataFrame(close_dict).T.sort_index()


logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("prp_monitor")

# Default config
DEFAULT_ROLLING_DAYS = 40   # ~2 months of trading days
FORWARD_H = 5               # 5-day forward return
OOS_START = "2026-01-01"
OOS_END = "2026-06-30"
IS_IC_H5 = -0.079            # known IS IC direction (negative)
CLEAN_CFG_PATH = _PROJECT / "production" / "portfolio_config_clean.json"


def compute_rolling_ic(
    factor_df: pd.DataFrame,
    close_w: pd.DataFrame,
    window: int = 40,
    horizon: int = 5,
) -> pd.Series:
    """Compute rolling cross-sectional Spearman IC for each date.

    For each date with >= window prior dates, compute mean IC over the window.
    """
    log_ret = np.log(close_w / close_w.shift(1))
    fwd_ret = log_ret.rolling(horizon).sum().shift(-horizon)

    factor_stack = factor_df.stack().reset_index()
    factor_stack.columns = ["date", "symbol", "fv"]
    factor_stack["date"] = pd.to_datetime(factor_stack["date"])

    fwd_stack = fwd_ret.stack().reset_index()
    fwd_stack.columns = ["date", "symbol", "forward_return"]
    fwd_stack["date"] = pd.to_datetime(fwd_stack["date"])

    merged = factor_stack.merge(fwd_stack, on=["date", "symbol"], how="inner")
    if merged.empty:
        return pd.Series(dtype=float)

    daily_ic = []
    for date, grp in merged.groupby("date"):
        if len(grp) < 10:
            continue
        ic = grp["fv"].corr(grp["forward_return"], method="spearman")
        daily_ic.append({"date": date, "ic": ic if not np.isnan(ic) else 0.0})

    if not daily_ic:
        return pd.Series(dtype=float)

    ic_df = pd.DataFrame(daily_ic).set_index("date")["ic"].sort_index()
    roll_mean = ic_df.rolling(window, min_periods=min(window // 2, 10)).mean()
    return roll_mean


def check_sign_flip(roll_mean_ic: pd.Series, is_direction: float) -> dict:
    """Check if rolling mean IC has flipped back to the IS sign direction.

    Returns dict with latest status and recommendation.
    """
    if roll_mean_ic.empty or roll_mean_ic.dropna().empty:
        return {"status": "no_data", "flipped_back": False, "action": "insufficient data"}

    latest = roll_mean_ic.dropna().iloc[-1]
    is_negative = is_direction < 0
    flipped_back = (latest < 0) if is_negative else (latest > 0)

    result = {
        "status": "OK" if not flipped_back else "WARNING",
        "flipped_back": flipped_back,
        "latest_rolling_ic": round(float(latest), 6),
        "is_direction": "negative" if is_negative else "positive",
        "action": (
            "KEEP: OOS direction maintained"
            if not flipped_back
            else "ZERO_WEIGHT: OOS IC sign flipped back to IS direction"
        ),
    }
    return result


def update_config_weight(weight: float) -> None:
    """Update PRP weight in CLEAN_V1 config."""
    if not CLEAN_CFG_PATH.exists():
        logger.warning("CLEAN config not found at %s", CLEAN_CFG_PATH)
        return

    with open(CLEAN_CFG_PATH) as f:
        cfg = json.load(f)

    for item in cfg.get("portfolio", []):
        if item.get("name") == "PRP":
            old_w = item["weight"]
            item["weight"] = weight
            logger.info("PRP weight: %.2f → %.2f", old_w, weight)
            break

    with open(CLEAN_CFG_PATH, "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


def run(days: int = DEFAULT_ROLLING_DAYS, dry_run: bool = False) -> None:
    """Run PRP OOS IC monitoring.

    Args:
        days: rolling window in calendar days (converted to trading days)
        dry_run: if True, print result but do not modify config
    """
    print("=" * 70)
    print(f"  PRP Sign-Flip Monitor")
    print(f"  Rolling window: {days} trading days")
    print(f"  IS IC(h=5) = {IS_IC_H5:+.4f}")
    print("=" * 70)

    # Load PRP factor
    registry = FactorRegistry.instance()
    registry.ensure_loaded("chip_distribution")

    fn = registry.get("PRP")
    if fn is None:
        logger.error("PRP factor not registered")
        return

    raw = fn(start_date=OOS_START, end_date=OOS_END)
    if raw is None or raw.empty:
        logger.error("No PRP data for OOS period")
        return
    raw.index = pd.to_datetime(raw.index)
    prp = raw.loc[OOS_START:OOS_END].sort_index()

    # Load close for forward returns
    df = _load_stock_daily(start_date=OOS_START, end_date=OOS_END)
    if df is None or df.empty:
        logger.error("Failed to load stock data")
        return

    close_w = _to_wide(df, "close")
    close_w.index = pd.to_datetime(close_w.index)
    close_w = close_w.sort_index()

    # Compute rolling IC
    roll_ic = compute_rolling_ic(prp, close_w, window=days, horizon=FORWARD_H)

    if roll_ic.empty:
        print("  No rolling IC data available")
        return

    # Print recent values
    recent = roll_ic.dropna().tail(10)
    print(f"\n  Recent rolling {days}-day IC (h={FORWARD_H}):")
    for dt, val in recent.items():
        marker = " <-- NEGATIVE (same as IS)" if val < 0 else ""
        print(f"    {dt.strftime('%Y-%m-%d')}: {val:+.4f}{marker}")

    # Check flip
    result = check_sign_flip(roll_ic, IS_IC_H5)
    print(f"\n  Status: {result['status']}")
    print(f"  Latest rolling IC: {result['latest_rolling_ic']:+.4f}")
    print(f"  IS direction: {result['is_direction']}")
    print(f"  Action: {result['action']}")

    if result["flipped_back"] and not dry_run:
        print("\n  → Setting PRP weight to 0 in CLEAN_V1 config")
        update_config_weight(0.0)
    elif not result["flipped_back"]:
        print("\n  → PRP direction stable, keeping weight at 10%")
    else:
        print("\n  [dry_run] Would set PRP weight to 0")

    # Save monitoring log
    log_path = _ANALYSIS_V2 / "evaluation" / "reports" / "prp_monitor_log.csv"
    log_df = roll_ic.dropna().reset_index()
    log_df.columns = ["date", "rolling_ic"]
    log_df.to_csv(log_path, index=False, float_format="%.6f")
    print(f"\n  Monitoring log saved to {log_path}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="PRP sign-flip OOS IC monitor")
    ap.add_argument("--days", type=int, default=DEFAULT_ROLLING_DAYS,
                    help="Rolling window in trading days (default: 40)")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print results but do not modify config")
    args = ap.parse_args()
    run(days=args.days, dry_run=args.dry_run)
