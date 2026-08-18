"""Verify extended C7 regime router: 4-state → 16-state.

4-state  : vol {HIGH_VOL, QUIET} × trend {UP, NORMAL, DOWN}
16-state : vol × trend × breadth {HIGH, LOW} × sentiment {HIGH, LOW}

Hypothesis: finer granularity differentiates factor IC more clearly,
reducing within-state IC variance.

Data: 2024-01-01 → 2026-06-01
"""

from __future__ import annotations

import logging
import sys
import time

import numpy as np
import pandas as pd

from analysis_v2.core.factor_cache import FactorCache
from analysis_v2.core.ic_core import cross_sectional_ic

logging.basicConfig(
    stream=sys.stderr, level=logging.WARNING, format="%(levelname)s %(message)s"
)
logger = logging.getLogger("verify_16state")

START = "2024-01-01"
END = "2026-06-01"

ALPHA_FACTORS = [
    "corr_c10_amt20",
    "dim_quality",
    "val_pb_amt_corr",
    "xa_qvix500_mom10_amt_corr",
]

INDEX_CODE = "000906.SH"


# ── C7 regime detection (inlined to avoid production-code import errors) ──


def compute_efficiency_ratio(close: pd.Series, window: int = 20) -> pd.Series:
    direction = (close - close.shift(window)).abs()
    path = close.diff().abs().rolling(window).sum()
    return direction / path.replace(0, np.nan)


def detect_regime(
    index_close: pd.Series,
    vol_lookback: int = 60,
    vol_percentile_years: int = 5,
    er_window: int = 20,
    er_threshold: float = 0.5,
    high_vol_pct: float = 80.0,
) -> tuple[str, dict]:
    if len(index_close) < max(vol_lookback, 60):
        return "QUIET_NORMAL", {"state": "QUIET_NORMAL", "reason": "insufficient_data"}

    log_ret = np.log(index_close / index_close.shift(1))
    rolling_vol = log_ret.rolling(vol_lookback).std()

    vol_ref = rolling_vol.iloc[-min(len(rolling_vol), vol_percentile_years * 252) :]
    current_vol = rolling_vol.iloc[-1]
    vol_pct = (vol_ref < current_vol).mean() * 100 if len(vol_ref) > 0 else 50.0

    is_high_vol = vol_pct > high_vol_pct

    er = compute_efficiency_ratio(index_close, er_window)
    current_er = er.iloc[-1] if not er.empty else 0.0

    if current_er > er_threshold:
        recent_ret = (
            index_close.iloc[-1] / index_close.iloc[-min(er_window, len(index_close))]
            - 1
        )
        trend_label = "UP" if recent_ret > 0 else "DOWN"
    else:
        trend_label = "NORMAL"
        recent_ret = 0.0

    if is_high_vol:
        regime = "HIGH_VOL"
    elif trend_label == "DOWN":
        regime = "BEAR"
    elif trend_label == "UP":
        regime = "QUIET_UP"
    else:
        regime = "QUIET_NORMAL"

    return regime, {
        "state": regime,
        "vol_pct": float(vol_pct),
        "current_er": float(current_er),
        "recent_ret_20d": float(recent_ret),
    }


# ── Data loading ──


def load_index_close() -> pd.Series:
    from pathlib import Path

    import pyarrow.parquet as pq

    base = Path("data_cache/market_data/daily/index_daily")
    s_dt, e_dt = pd.to_datetime(START), pd.to_datetime(END)
    lookback = pd.Timestamp("2022-06-01")
    records = []
    for pdir in sorted(base.glob("date=*")):
        try:
            dt = pd.to_datetime(pdir.name.replace("date=", ""))
        except Exception:
            continue
        if dt < lookback or dt > e_dt:
            continue
        fp = next(pdir.glob("*.parquet"), None)
        if fp is None:
            continue
        try:
            df = pq.read_table(fp, columns=["index_code", "date", "close"]).to_pandas()
        except Exception:
            df = pd.read_parquet(fp, columns=["index_code", "date", "close"])
        sub = df[df["index_code"] == INDEX_CODE]
        if not sub.empty:
            records.append(sub)
    if not records:
        raise FileNotFoundError(f"No {INDEX_CODE} data found in {base}")
    raw = pd.concat(records, ignore_index=True)
    raw["date"] = pd.to_datetime(raw["date"])
    raw = raw.sort_values("date").drop_duplicates("date").set_index("date")
    return raw["close"].sort_index()


def compute_load_market_close(cache: FactorCache) -> pd.DataFrame:
    panels = cache.load_market_panel(START, END, columns=["close"])
    return panels.get("close", pd.DataFrame())


def compute_breadth_ratio(close: pd.DataFrame, window: int = 20) -> pd.Series:
    """Ratio of stocks whose close > MA20.

    Returns Series[date] → float [0, 1].
    """
    ma = close.rolling(window, min_periods=10).mean()
    above = (close > ma).astype(float)
    ratio = above.mean(axis=1)
    return ratio.dropna()


def compute_sentiment_series() -> pd.Series:
    """Daily limit-up count as sentiment proxy.

    Returns Series[date] → int (number of limit-up stocks).
    """
    df = pd.read_parquet(
        "data_cache/market_data/limit_up_pool_tushare/limit_up_all.parquet",
        columns=["trade_date", "limit"],
    )
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    mask = df["trade_date"].between(pd.to_datetime(START), pd.to_datetime(END))
    df = df[mask]
    limit_up = df[df["limit"] == "U"].groupby("trade_date").size()
    total = df.groupby("trade_date").size()
    result = pd.DataFrame({"limit_up": limit_up, "total": total}).fillna(0).astype(int)
    return result["limit_up"].sort_index()


def detect_regime_4state(
    index_close: pd.Series,
    dates: pd.Index,
    min_history: int = 60,
) -> pd.Series:
    regimes: dict[pd.Timestamp, str] = {}
    for dt in sorted(dates):
        hist = index_close[index_close.index < dt].dropna()
        if len(hist) >= min_history:
            r, _ = detect_regime(hist)
            regimes[dt] = r
        else:
            regimes[dt] = "QUIET_NORMAL"
    return pd.Series(regimes, name="regime_4state")


def detect_regime_16state(
    index_close: pd.Series,
    breadth: pd.Series,
    sentiment: pd.Series,
    dates: pd.Index,
    min_history: int = 60,
) -> pd.Series:
    breadth_med = breadth.median()
    sent_med = sentiment.median()
    logger.info("Breadth median=%.3f, Sentiment median=%.1f", breadth_med, sent_med)

    regimes: dict[pd.Timestamp, str] = {}
    for dt in sorted(dates):
        hist = index_close[index_close.index < dt].dropna()
        if len(hist) >= min_history:
            r, _ = detect_regime(hist)
        else:
            r = "QUIET_NORMAL"

        b_label = "BHIGH" if breadth.get(dt, breadth_med) >= breadth_med else "BLOW"
        s_label = "SHIGH" if sentiment.get(dt, sent_med) >= sent_med else "SLOW"
        regimes[dt] = f"{r}_{b_label}_{s_label}"
    return pd.Series(regimes, name="regime_16state")


def compute_date_ics(
    factors: dict[str, pd.DataFrame],
    returns: pd.DataFrame,
) -> dict[str, pd.Series]:
    """Compute daily cross-sectional IC for each factor."""
    result = {}
    for name, panel in factors.items():
        ic = cross_sectional_ic(panel, returns, method="rank", min_stocks=20)
        result[name] = ic.dropna()
    return result


def group_ic_by_state(
    ic_series: pd.Series,
    regime_labels: pd.Series,
) -> pd.DataFrame:
    """Group daily IC by regime state.

    Returns DataFrame with columns: [state, count, mean_ic, std_ic, t_stat, p_value]
    """
    common = ic_series.index.intersection(regime_labels.index)
    ic_aligned = ic_series.loc[common]
    labels = regime_labels.loc[common]

    rows = []
    for state in sorted(labels.unique()):
        vals = ic_aligned[labels == state].dropna()
        if len(vals) < 3:
            rows.append(
                {
                    "state": state,
                    "count": len(vals),
                    "mean_ic": np.nan,
                    "std_ic": np.nan,
                    "t_stat": np.nan,
                    "p_value": np.nan,
                }
            )
            continue
        from scipy import stats

        t, p = stats.ttest_1samp(vals, 0)
        rows.append(
            {
                "state": state,
                "count": len(vals),
                "mean_ic": float(vals.mean()),
                "std_ic": float(vals.std()),
                "t_stat": float(t),
                "p_value": float(p),
            }
        )

    return pd.DataFrame(rows).sort_values("mean_ic", ascending=False)


def print_comparison_table(
    results_4state: dict[str, pd.DataFrame],
    results_16state: dict[str, pd.DataFrame],
):
    """Print side-by-side comparison of 4-state vs 16-state IC differentiation."""
    sep = "=" * 90
    print(f"\n{sep}")
    print("C7 REGIME ROUTER VERIFICATION: 4-state vs 16-state")
    print(f"Period: {START} → {END}")
    print(f"{sep}")

    for fname in ALPHA_FACTORS:
        print(f"\n{'─' * 90}")
        print(f"  Factor: {fname}")
        print(f"{'─' * 90}")

        df4 = results_4state.get(fname, pd.DataFrame())
        df16 = results_16state.get(fname, pd.DataFrame())

        # Compute summary metrics
        def summarize(df: pd.DataFrame, label: str):
            valid = df.dropna(subset=["mean_ic"])
            if valid.empty:
                print(f"  [{label}] No valid states")
                return {}
            n_states = len(valid)
            mean_of_means = valid["mean_ic"].mean()
            std_of_means = valid["mean_ic"].std()
            max_ic = valid["mean_ic"].max()
            min_ic = valid["mean_ic"].min()
            spread = max_ic - min_ic
            wg_variance = (valid["std_ic"] ** 2).mean()
            print(
                f"  [{label}] {n_states} states | "
                f"mean_ic={mean_of_means:.4f} | "
                f"σ(means)={std_of_means:.4f} | "
                f"spread={spread:.4f} | "
                f"within-σ²={wg_variance:.6f}"
            )
            return {
                "n_states": n_states,
                "mean_ic": mean_of_means,
                "std_of_means": std_of_means,
                "spread": spread,
                "within_variance": wg_variance,
            }

        s4 = summarize(df4, "4-state")
        s16 = summarize(df16, "16-state")

        if s4 and s16:
            # Improvement metrics
            spread_ratio = s16["spread"] / s4["spread"] if s4["spread"] != 0 else np.nan
            print(
                f"  ── Improvement: "
                f"spread ratio (16/4)={spread_ratio:.2f}× | "
                f"σ_diff={s16['std_of_means'] - s4['std_of_means']:.4f} | "
                f"↓within_var={s4['within_variance'] / s16['within_variance']:.2f}×"
                if s16["within_variance"] > 0 and s4["within_variance"] > 0
                else ""
            )

        # Per-state detail
        print("\n  ── 4-state detail ──")
        for _, row in df4.iterrows():
            sig = " **" if row["p_value"] < 0.05 else ""
            print(
                f"    {row['state']:<20s} "
                f"n={int(row['count']):>4d}  "
                f"IC={row['mean_ic']:>+.4f}  "
                f"σ={row['std_ic']:.4f}  "
                f"t={row['t_stat']:>+.2f}{sig}"
            )

        print("\n  ── 16-state detail ──")
        for _, row in df16.iterrows():
            sig = " **" if row["p_value"] < 0.05 else ""
            print(
                f"    {row['state']:<30s} "
                f"n={int(row['count']):>4d}  "
                f"IC={row['mean_ic']:>+.4f}  "
                f"σ={row['std_ic']:.4f}  "
                f"t={row['t_stat']:>+.2f}{sig}"
            )


def main():
    t0 = time.time()
    cache = FactorCache()

    # ── 1. Load data ──
    logger.info("Loading index close…")
    index_close = load_index_close()
    logger.info(
        "  CSI800: %d rows, %s → %s",
        len(index_close),
        index_close.index[0].date(),
        index_close.index[-1].date(),
    )

    logger.info("Loading market close…")
    close_panel = compute_load_market_close(cache)
    logger.info(
        "  Close panel: %d dates × %d symbols",
        len(close_panel),
        len(close_panel.columns),
    )

    logger.info("Computing breadth (MA20 ratio)…")
    breadth = compute_breadth_ratio(close_panel)
    logger.info("  Breadth: %d dates, mean=%.3f", len(breadth), breadth.mean())

    logger.info("Loading sentiment (limit-up count)…")
    sentiment = compute_sentiment_series()
    logger.info("  Sentiment: %d dates, mean=%.1f", len(sentiment), sentiment.mean())

    logger.info("Loading alpha factors and returns…")
    factors, returns = cache.with_returns(ALPHA_FACTORS, START, END, ffill_days=5)
    logger.info(
        "  Factors: %d, Returns: %d dates × %d symbols",
        len(factors),
        len(returns),
        len(returns.columns),
    )

    # ── 2. Common dates ──
    common_dates = set(breadth.index) & set(sentiment.index) & set(returns.index)
    for panel in factors.values():
        common_dates &= set(panel.index)
    common_dates = sorted(common_dates)
    logger.info("Common trading dates: %d", len(common_dates))

    # ── 3. Regime detection ──
    logger.info("Detecting 4-state regimes…")
    regime_4state = detect_regime_4state(index_close, pd.DatetimeIndex(common_dates))
    logger.info("  4-state distribution:\n%s", regime_4state.value_counts().to_string())

    logger.info("Detecting 16-state regimes…")
    regime_16state = detect_regime_16state(
        index_close,
        breadth,
        sentiment,
        pd.DatetimeIndex(common_dates),
    )
    logger.info(
        "  16-state distribution:\n%s", regime_16state.value_counts().to_string()
    )

    # ── 4. Daily IC per factor ──
    logger.info("Computing daily IC for each factor…")
    ics = compute_date_ics(factors, returns)
    for fname, ic in ics.items():
        logger.info("  %s: %d dates, mean IC=%.4f", fname, len(ic), ic.mean())

    # ── 5. Group IC by regime ──
    logger.info("Grouping IC by regime state…")
    results_4state = {}
    results_16state = {}
    for fname in ALPHA_FACTORS:
        ic = ics.get(fname)
        if ic is None or ic.empty:
            continue
        results_4state[fname] = group_ic_by_state(ic, regime_4state)
        results_16state[fname] = group_ic_by_state(ic, regime_16state)

    # ── 6. Print comparison ──
    print_comparison_table(results_4state, results_16state)

    elapsed = time.time() - t0
    print(f"\n{'=' * 90}")
    print(f"Total elapsed: {elapsed:.1f}s")
    print(f"{'=' * 90}")


if __name__ == "__main__":
    main()
