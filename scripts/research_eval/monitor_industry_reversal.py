#!/usr/bin/env python3
"""Industry Reversal Production Monitoring — rolling OOS IC alert system.

Monitors industry_reversal_20d and industry_reversal_60d factors continuously.
Uses a 60-day rolling window to compute cross-sectional Spearman IC.
Triggers alert when:
  - Rolling mean OOS IC < 0.01 AND win_rate < 50% for 2 consecutive weeks.
  - Rolling mean OOS IC sign flips (positive→negative or negative→positive).

Usage:
    python analysis_v2/evaluation/monitor_industry_reversal.py [--window 60] [--alert-window 10]

Output:
    logs/industry_reversal_monitor.json — alert log with timestamps
    logs/industry_reversal_daily.csv — daily monitoring snapshot
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_THIS = Path(__file__).resolve()
_ANALYSIS_V2 = _THIS.parents[1]
_PROJECT = _ANALYSIS_V2.parent

sys.path.insert(0, str(_ANALYSIS_V2))
sys.path.insert(0, str(_PROJECT))

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger("ind_rev_monitor")

# Paths
STOCKS_DIR = _PROJECT / "data" / "stocks"
INDUSTRY_MAP_PATH = _PROJECT / "data" / "industry" / "industry_sw_2026-06.parquet"
LOGS_DIR = _ANALYSIS_V2 / "evaluation" / "logs"
LOGS_DIR.mkdir(parents=True, exist_ok=True)
ALERT_LOG_PATH = LOGS_DIR / "industry_reversal_monitor.json"

# Default config
ROLLING_WINDOW = 60
ALERT_WINDOW = 10
OOS_START = "2026-01-01"
IC_THRESHOLD = 0.01
WIN_RATE_THRESHOLD = 0.50
FORWARD_HORIZONS = [5, 20]
FACTOR_WINDOWS = [20, 60]
MAX_STOCKS = 500


def _load_industry_map() -> pd.Series | None:
    if not INDUSTRY_MAP_PATH.exists():
        logger.error("Industry map not found: %s", INDUSTRY_MAP_PATH)
        return None
    df = pd.read_parquet(INDUSTRY_MAP_PATH)
    df["stock_code"] = df["stock_code"].astype(str)
    df["industry_sw_l1"] = df["industry_sw_l1"].astype(str)
    return df.set_index("stock_code")["industry_sw_l1"]


def _load_stock_close(
    start: str, end: str, max_stocks: int = MAX_STOCKS
) -> pd.DataFrame | None:
    paths = (
        sorted(STOCKS_DIR.glob("sh_*.parquet"))[: max_stocks // 2]
        + sorted(STOCKS_DIR.glob("sz_*.parquet"))[: max_stocks // 2]
    )
    close_dict: dict[str, pd.Series] = {}
    for p in paths:
        try:
            df = pd.read_parquet(p, columns=["trade_date", "stock_code", "close"])
        except Exception:
            continue
        if df.empty:
            continue
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        df = df[(df["trade_date"] >= start) & (df["trade_date"] <= end)]
        if df.empty:
            continue
        sym = str(df["stock_code"].iloc[0]).replace(".", "_")
        s = df.set_index("trade_date")["close"]
        s = s[~s.index.duplicated(keep="first")]
        if len(s) > 20:
            close_dict[sym] = s
    if not close_dict:
        return None
    result = pd.DataFrame(close_dict).sort_index()
    result.index.name = "date"
    return result


def _compute_industry_rets(
    close_wide: pd.DataFrame, ind_map: pd.Series
) -> pd.DataFrame:
    rets = close_wide.pct_change(fill_method=None)
    ind_stocks: dict[str, list[str]] = {}
    for sym in close_wide.columns:
        if sym not in ind_map.index:
            continue
        ind = ind_map.loc[sym]
        if isinstance(ind, pd.Series):
            ind = ind.iloc[0]
        ind_stocks.setdefault(str(ind), []).append(sym)
    ind_rets: dict[str, pd.Series] = {}
    for ind_name, syms in ind_stocks.items():
        available = [s for s in syms if s in rets.columns]
        if len(available) < 3:
            continue
        ind_rets[ind_name] = rets[available].mean(axis=1)
    return pd.DataFrame(ind_rets)


def _compute_industry_reversal_factor(
    close_wide: pd.DataFrame,
    ind_map: pd.Series,
    window: int,
) -> pd.DataFrame | None:
    ind_rets = _compute_industry_rets(close_wide, ind_map)
    if ind_rets.empty:
        return None
    log_rets = np.log1p(ind_rets.clip(lower=-0.99, upper=None))
    ind_cum = np.expm1(log_rets.rolling(window, min_periods=max(20, window // 3)).sum())
    stock_ind = ind_map.to_dict()
    factor_dict: dict[str, pd.Series] = {}
    for sym in close_wide.columns:
        ind = stock_ind.get(sym)
        if ind is None or ind not in ind_cum.columns:
            continue
        factor_dict[sym] = -ind_cum[ind]
    if not factor_dict:
        return None
    return pd.DataFrame(factor_dict).sort_index().dropna(how="all")


def _compute_forward_returns(
    close_wide: pd.DataFrame, horizons: list[int]
) -> dict[int, pd.DataFrame]:
    log_ret = np.log(close_wide / close_wide.shift(1))
    return {h: log_ret.rolling(h).sum().shift(-h) for h in horizons}


def _compute_daily_ic_series(
    factor_wide: pd.DataFrame,
    fwd_ret: pd.DataFrame,
    min_symbols: int = 10,
) -> pd.Series:
    factor_stack = factor_wide.stack().reset_index()
    factor_stack.columns = ["date", "symbol", "fv"]
    factor_stack["date"] = pd.to_datetime(factor_stack["date"])
    fwd_stack = fwd_ret.stack().reset_index()
    fwd_stack.columns = ["date", "symbol", "forward_return"]
    fwd_stack["date"] = pd.to_datetime(fwd_stack["date"])
    merged = factor_stack.merge(fwd_stack, on=["date", "symbol"], how="inner")
    if merged.empty:
        return pd.Series(dtype=float)
    daily_ic: list[dict] = []
    for dt, grp in merged.groupby("date"):
        valid = grp[["fv", "forward_return"]].dropna()
        if len(valid) < min_symbols:
            continue
        ic, _ = spearmanr(valid["fv"], valid["forward_return"])
        daily_ic.append({"date": dt, "ic": ic if not np.isnan(ic) else 0.0})
    if not daily_ic:
        return pd.Series(dtype=float)
    return pd.DataFrame(daily_ic).set_index("date")["ic"].sort_index()


def _rolling_stats(ic_series: pd.Series, window: int) -> pd.DataFrame:
    if len(ic_series) < window:
        return pd.DataFrame(columns=["date", "mean_ic", "win_rate"])
    roll_mean = ic_series.rolling(window, min_periods=max(10, window // 2)).mean()
    roll_win = ic_series.rolling(window, min_periods=max(10, window // 2)).apply(
        lambda x: (x > 0).mean(),
        raw=True,
    )
    result = pd.DataFrame({"mean_ic": roll_mean, "win_rate": roll_win}).dropna()
    result.index.name = "date"
    return result


def _check_alert(
    roll_df: pd.DataFrame, alert_window: int, factor_name: str, horizon: int
) -> list[dict]:
    if len(roll_df) < alert_window:
        return []
    recent = roll_df.iloc[-alert_window:]
    alerts: list[dict] = []
    weak_ic = recent["mean_ic"].abs() < IC_THRESHOLD
    low_wr = recent["win_rate"] < WIN_RATE_THRESHOLD
    if weak_ic.all() and low_wr.all():
        alerts.append(
            {
                "type": "DECAY",
                "factor": factor_name,
                "horizon": horizon,
                "severity": "WARNING",
                "message": (
                    f"Rolling {alert_window}d mean IC < {IC_THRESHOLD} and "
                    f"win_rate < {WIN_RATE_THRESHOLD:.0%} for {alert_window} consecutive days"
                ),
                "latest_mean_ic": round(float(recent["mean_ic"].iloc[-1]), 6),
                "latest_win_rate": round(float(recent["win_rate"].iloc[-1]), 4),
                "window_mean_ic": round(float(recent["mean_ic"].mean()), 6),
            }
        )
    if len(recent) >= 5:
        recent_sign = int(np.sign(recent["mean_ic"].iloc[-1]))
        mid_sign = int(np.sign(recent["mean_ic"].iloc[-alert_window // 2]))
        if recent_sign != 0 and mid_sign != 0 and recent_sign != mid_sign:
            alerts.append(
                {
                    "type": "SIGN_FLIP",
                    "factor": factor_name,
                    "horizon": horizon,
                    "severity": "INFO",
                    "message": (
                        f"Rolling IC sign flipped from {mid_sign:+d} to {recent_sign:+d} "
                        f"within {alert_window} days"
                    ),
                    "latest_mean_ic": round(float(recent["mean_ic"].iloc[-1]), 6),
                    "midpoint_mean_ic": round(
                        float(recent["mean_ic"].iloc[-alert_window // 2]), 6
                    ),
                }
            )
    return alerts


def _load_existing_alerts() -> list[dict]:
    if ALERT_LOG_PATH.exists():
        try:
            with open(ALERT_LOG_PATH) as f:
                return json.load(f)
        except Exception:
            return []
    return []


def _save_alerts(alerts: list[dict]) -> None:
    with open(ALERT_LOG_PATH, "w") as f:
        json.dump(alerts, f, indent=2, ensure_ascii=False, default=str)


def run(
    rolling_window: int = ROLLING_WINDOW,
    alert_window: int = ALERT_WINDOW,
    max_stocks: int = MAX_STOCKS,
) -> None:
    print("=" * 80)
    print("  Industry Reversal Production Monitoring")
    print(f"  Rolling window: {rolling_window}d  Alert window: {alert_window}d")
    print(
        f"  IC threshold: {IC_THRESHOLD}  Win rate threshold: {WIN_RATE_THRESHOLD:.0%}"
    )
    print("=" * 80)

    ind_map = _load_industry_map()
    if ind_map is None:
        logger.error("Cannot load industry map.")
        sys.exit(1)

    end = datetime.now().strftime("%Y-%m-%d")
    start = max("2025-01-01", OOS_START)
    close_wide = _load_stock_close(start, end, max_stocks)
    if close_wide is None or close_wide.empty:
        logger.error("No stock data loaded.")
        sys.exit(1)
    logger.info(
        "Loaded %d dates x %d stocks (%s to %s)",
        len(close_wide),
        close_wide.shape[1],
        str(close_wide.index[0])[:10],
        str(close_wide.index[-1])[:10],
    )

    fwd_dict = _compute_forward_returns(close_wide, FORWARD_HORIZONS)
    existing_alerts = _load_existing_alerts()
    all_new_alerts: list[dict] = []

    for window in FACTOR_WINDOWS:
        fname = f"ind_rev_{window}d"
        logger.info("Computing %s factor...", fname)
        factor_wide = _compute_industry_reversal_factor(close_wide, ind_map, window)
        if factor_wide is None or factor_wide.empty:
            logger.warning("  %s: empty factor", fname)
            continue
        for h in FORWARD_HORIZONS:
            ic_series = _compute_daily_ic_series(factor_wide, fwd_dict[h])
            if ic_series.empty:
                continue
            roll_df = _rolling_stats(ic_series, rolling_window)
            if roll_df.empty:
                continue
            latest = roll_df.iloc[-1]
            alert = _check_alert(roll_df, alert_window, fname, h)
            status = (
                "WARNING"
                if any(a["severity"] == "WARNING" for a in alert)
                else "INFO"
                if any(a["severity"] == "INFO" for a in alert)
                else "OK"
            )

            line = (
                f"  {fname:<16s} h={h:>2d}  mean_IC={latest['mean_ic']:+.4f}  "
                f"win_rate={latest['win_rate']:.2%}  n={len(roll_df):>4d}  [{status}]"
            )
            print(line)
            if alert:
                for a in alert:
                    a["timestamp"] = datetime.now().isoformat()
                    print(f"    ALERT [{a['type']}]: {a['message']}")
                all_new_alerts.extend(alert)

    print(f"\n{len(all_new_alerts)} alert(s) triggered.")
    if all_new_alerts:
        existing_alerts.extend(all_new_alerts)
        _save_alerts(existing_alerts)
        logger.info("Alert log: %s (%d entries)", ALERT_LOG_PATH, len(existing_alerts))

    # Daily snapshot CSV
    snap_path = LOGS_DIR / "industry_reversal_daily.csv"
    snap_data: list[dict] = []
    for window in FACTOR_WINDOWS:
        fname = f"ind_rev_{window}d"
        factor_wide = _compute_industry_reversal_factor(close_wide, ind_map, window)
        if factor_wide is None or factor_wide.empty:
            continue
        for h in FORWARD_HORIZONS:
            ic_series = _compute_daily_ic_series(factor_wide, fwd_dict[h])
            if ic_series.empty:
                continue
            roll_df = _rolling_stats(ic_series, rolling_window)
            if roll_df.empty:
                continue
            latest = roll_df.iloc[-1]
            snap_data.append(
                {
                    "factor": fname,
                    "horizon": h,
                    "date": str(roll_df.index[-1])[:10],
                    "rolling_mean_ic": round(float(latest["mean_ic"]), 6),
                    "rolling_win_rate": round(float(latest["win_rate"]), 4),
                    "n_dates": len(roll_df),
                }
            )
    if snap_data:
        pd.DataFrame(snap_data).to_csv(snap_path, index=False)
        logger.info("Daily snapshot: %s", snap_path)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Industry reversal production monitor")
    ap.add_argument("--window", type=int, default=ROLLING_WINDOW)
    ap.add_argument("--alert-window", type=int, default=ALERT_WINDOW)
    ap.add_argument("--max-stocks", type=int, default=MAX_STOCKS)
    args = ap.parse_args()
    run(
        rolling_window=args.window,
        alert_window=args.alert_window,
        max_stocks=args.max_stocks,
    )
