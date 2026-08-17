#!/usr/bin/env python3
"""
CPV Factor IC Evaluation on 1-min intraday data.

Workflow:
 1. Load 1-min parquet data from data_cache/cpv_minute/
 2. Compute daily intraday price-volume correlation per stock
 3. Build CPV composite factor (multi-window rolling mean)
 4. Compute forward 5d returns for CSI 500
 5. Evaluate cross-sectional Spearman IC
 6. Output report to docs/research/cpv_ic_report.md
"""

from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_CACHE = PROJECT_ROOT / "data_cache" / "cpv_minute"
REPORT_PATH = PROJECT_ROOT / "docs" / "research" / "cpv_ic_report.md"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("eval_cpv_minute")
warnings.filterwarnings("ignore")


# ============================================================================
# Step 1: Load minute data
# ============================================================================


def load_minute_data(symbols: list[str]) -> dict[str, pd.DataFrame]:
    """Load parquet files and return dict[symbol] -> DataFrame (DatetimeIndex)."""
    data = {}
    for sym in symbols:
        path = DATA_CACHE / f"{sym}.parquet"
        if not path.exists():
            continue
        try:
            df = pd.read_parquet(path)
            required = {"close", "volume"}
            if not required.issubset(df.columns):
                continue
            if len(df) < 30:
                continue
            data[sym] = df
        except Exception as e:
            logger.debug("Failed to load %s: %s", sym, e)
    return data


# ============================================================================
# Step 2: Compute daily intraday price-volume correlation
# ============================================================================


def compute_daily_pv_corr(minute_df: pd.DataFrame, min_bars: int = 30) -> pd.Series:
    """For each trading day, compute intraday close-volume Pearson correlation.

    Returns Series with daily DatetimeIndex, NaN where < min_bars.
    """
    if minute_df.empty:
        return pd.Series(dtype=float)

    df = minute_df.copy()
    df["date"] = df.index.normalize()
    groups = df.groupby("date")
    daily_corr = {}
    for d, grp in groups:
        c = grp["close"].astype(float)
        v = grp["volume"].astype(float)
        valid = c.notna() & v.notna() & (v > 0)
        c_v = c[valid]
        v_v = v[valid]
        if len(c_v) < min_bars:
            daily_corr[d] = np.nan
        else:
            # compute returns-based correlation (paper standard)
            p_ret = c_v.pct_change(fill_method=None).dropna()
            v_ret = v_v.pct_change(fill_method=None).dropna()
            common = p_ret.index.intersection(v_ret.index)
            if len(common) < min_bars:
                daily_corr[d] = np.nan
            else:
                daily_corr[d] = p_ret[common].corr(v_ret[common])

    return pd.Series(daily_corr, name="pv_corr_intraday")


# ============================================================================
# Step 3: Build CPV composite factor panel
# ============================================================================


def build_cpv_panel(
    data: dict[str, pd.DataFrame], start: str = "2024-01-01", end: str = "2025-12-31"
) -> pd.DataFrame:
    """Build daily CPV factor panel for all stocks.

    For each stock:
      intraday PV corr -> daily signal
      CPV composite = mean of 5d, 10d, 20d rolling means of the intraday corr
    Returns: date x symbol DataFrame
    """
    logger.info("Computing daily intraday PV correlation for %d stocks ...", len(data))
    daily_series = {}
    for sym, df in data.items():
        s = compute_daily_pv_corr(df)
        if not s.empty and s.notna().sum() > 30:
            daily_series[sym] = s

    if not daily_series:
        logger.error("No valid daily series computed!")
        return pd.DataFrame()

    panel_raw = pd.DataFrame(daily_series).sort_index()
    panel_raw = panel_raw.loc[start:end]

    logger.info("Raw daily PV corr panel: %s", panel_raw.shape)

    # CPV composite: rolling mean of intraday PV corr at 5/10/20d windows
    ma5 = panel_raw.rolling(5, min_periods=3).mean()
    ma10 = panel_raw.rolling(10, min_periods=5).mean()
    ma20 = panel_raw.rolling(20, min_periods=10).mean()

    cpv_composite = (ma5 + ma10 + ma20) / 3.0
    cpv_composite = cpv_composite.dropna(how="all").sort_index()

    logger.info("CPV composite panel: %s", cpv_composite.shape)
    return cpv_composite


# ============================================================================
# Step 4: Forward returns
# ============================================================================


def load_daily_returns(
    symbols: list[str], start: str = "2024-01-01", end: str = "2025-12-31"
) -> pd.DataFrame:
    """Load daily returns from the project's market data cache."""
    sys.path.insert(0, str(PROJECT_ROOT / "analysis_v2"))
    try:
        from analysis_v2.data.context import DataSourceContext

        ds = DataSourceContext.get_data_source()
        logger.info("Loading daily returns via project data source ...")

        all_rets = {}
        for sym in symbols:
            try:
                df = ds.get_stock_daily(
                    sym, start_date=start, end_date=end, adjust="qfq"
                )
                if not df.empty and "close" in df.columns:
                    close = df["close"].astype(float)
                    rets = close.pct_change(fill_method=None)
                    if rets.notna().sum() > 10:
                        all_rets[sym] = rets
            except Exception:
                pass

        if all_rets:
            panel = pd.DataFrame(all_rets).sort_index()
            logger.info("Returns panel: %s", panel.shape)
            return panel
    except Exception as e:
        logger.warning("Failed to load via project data source: %s", e)

    # Fallback: compute returns from minute data
    logger.info("Computing daily returns from minute data ...")
    all_rets = {}
    for sym in symbols:
        path = DATA_CACHE / f"{sym}.parquet"
        if not path.exists():
            continue
        try:
            df = pd.read_parquet(path)
            if "close" not in df.columns:
                continue
            daily_close = df["close"].resample("D").last().dropna()
            rets = daily_close.pct_change(fill_method=None).dropna()
            if len(rets) > 10:
                all_rets[sym] = rets
        except Exception:
            pass

    panel = pd.DataFrame(all_rets).sort_index()
    panel = panel.loc[start:end]
    logger.info("Returns panel (fallback): %s", panel.shape)
    return panel


def forward_returns(ret_panel: pd.DataFrame, horizon: int = 5) -> pd.DataFrame:
    """Compute forward N-day returns."""
    fwd = ret_panel.shift(-horizon)
    # cumulative
    for _ in range(1, horizon):
        fwd = fwd.fillna(0) + ret_panel.shift(-horizon + _).fillna(0)
    return fwd.iloc[:-(horizon)]


# ============================================================================
# Step 5: IC evaluation
# ============================================================================


def compute_spearman_ic(
    factor_panel: pd.DataFrame, fwd_ret: pd.DataFrame, min_stocks: int = 10
) -> pd.Series:
    """Cross-sectional Spearman rank IC."""
    common_dates = factor_panel.index.intersection(fwd_ret.index)
    common_syms = factor_panel.columns.intersection(fwd_ret.columns).unique()

    if len(common_dates) < 10 or len(common_syms) < min_stocks:
        logger.error(
            "Insufficient overlap: %d dates, %d symbols",
            len(common_dates),
            len(common_syms),
        )
        return pd.Series(dtype=float)

    f_aligned = factor_panel.loc[common_dates, common_syms]
    r_aligned = fwd_ret.loc[common_dates, common_syms]

    ic_vals = []
    for date in common_dates:
        fv = f_aligned.loc[date].dropna()
        rv = r_aligned.loc[date].reindex(fv.index).dropna()
        common = fv.index.intersection(rv.index)
        if len(common) < min_stocks:
            ic_vals.append(np.nan)
        else:
            ic, _ = stats.spearmanr(fv[common], rv[common])
            ic_vals.append(ic if not np.isnan(ic) else 0.0)

    return pd.Series(ic_vals, index=common_dates, name="IC")


def evaluate_ic(cpv_panel: pd.DataFrame, fwd_ret: pd.DataFrame) -> dict:
    """Compute IC stats."""
    ic_series = compute_spearman_ic(cpv_panel, fwd_ret)
    valid = ic_series.dropna()

    if len(valid) < 10:
        return {
            "mean_ic": 0,
            "ic_ir": 0,
            "n_dates": 0,
            "hit_rate": 0,
            "error": "Too few valid IC dates",
        }

    mean_ic = float(valid.mean())
    ic_std = float(valid.std())
    ic_ir = mean_ic / ic_std if ic_std > 1e-10 else 0.0
    hit_rate = float((valid > 0).mean())
    n_dates = len(valid)

    # rolling 60d IC
    roll_ic = valid.rolling(60, min_periods=20).mean()

    return {
        "mean_ic": round(mean_ic, 5),
        "ic_std": round(ic_std, 5),
        "ic_ir": round(ic_ir, 3),
        "hit_rate": round(hit_rate, 4),
        "n_dates": n_dates,
        "ic_series": valid,
        "roll_ic": roll_ic,
        "max_roll_ic": round(float(roll_ic.max()), 5),
        "min_roll_ic": round(float(roll_ic.min()), 5),
    }


# ============================================================================
# Step 6: Report
# ============================================================================


def generate_report(result: dict, cpv_panel: pd.DataFrame, n_stocks: int) -> str:
    """Generate markdown report."""
    mean_ic = result.get("mean_ic", 0)
    ic_ir = result.get("ic_ir", 0)
    ic_std = result.get("ic_std", 0)
    hit_rate = result.get("hit_rate", 0)
    n_dates = result.get("n_dates", 0)
    max_roll = result.get("max_roll_ic", 0)
    min_roll = result.get("min_roll_ic", 0)

    rec = ""
    if abs(mean_ic) > 0.03:
        rec = (
            f"**Recommendation**: |IC| = {mean_ic:.4f} > 0.03 threshold. "
            "Recommend registering minute data cache as CacheTable for persistent use.\n\n"
            "```python\n"
            "# To register:\n"
            "from analysis_v2.data.cache_table import CacheTable\n"
            "CacheTable.register(\n"
            '    name="cpv_minute_1min",\n'
            '    path="data_cache/cpv_minute/",\n'
            '    description="CSI 500 1-min bar data for CPV factor",\n'
            ")\n"
            "```"
        )
    else:
        rec = (
            f"**Recommendation**: |IC| = {mean_ic:.4f} <= 0.03 threshold. "
            "CacheTable registration not recommended at this time. "
            "Consider refining the factor or testing alternative parameterizations."
        )

    n_symbols = cpv_panel.shape[1]
    date_range = (
        f"{cpv_panel.index[0].date()} ~ {cpv_panel.index[-1].date()}"
        if not cpv_panel.empty
        else "N/A"
    )

    return f"""# CPV Factor IC Evaluation Report

**Date**: {pd.Timestamp.now().strftime("%Y-%m-%d")}
**Analyst**: Codex AI
**Factor**: CPV Composite (Huatai High-Frequency Price-Volume Correlation)

---

## 1. Summary

| Metric | Value |
|--------|-------|
| Factor | CPV Composite (intraday 1-min PV corr, 5/10/20d MA mean) |
| Data Granularity | 1-minute bars |
| Universe | CSI 500 |
| Sample Period | {date_range} |
| Rebalance | 5-day forward return |
| Symbols Evaluated | {n_symbols} of {n_stocks} total |
| IC Evaluation Dates | {n_dates} |

## 2. IC Results

| Statistic | Value |
|-----------|-------|
| **Mean Spearman IC** | {mean_ic:.4f} |
| IC Std Dev | {ic_std:.4f} |
| **IC IR** | {ic_ir:.3f} |
| Hit Rate | {hit_rate:.2%} |
| Max Rolling 60d IC | {max_roll:.4f} |
| Min Rolling 60d IC | {min_roll:.4f} |

## 3. Methodology

The CPV factor is computed as follows:

1. **Intraday PV Correlation**: For each stock, each trading day, compute the Pearson correlation
   between 1-min close returns and 1-min volume change rates within the session.
   Minimum 30 valid 1-min bars per day required.

2. **Multi-window Smoothing**: Take 5-day, 10-day, and 20-day rolling means of the
   daily intraday PV correlation series. The CPV composite equals the arithmetic
   mean of these three rolling averages.

3. **IC Evaluation**: Cross-sectional Spearman rank correlation between the CPV
   composite factor value on day T and the 5-day forward return (T+1 to T+5).

## 4. Interpretation

- **Mean IC**: {mean_ic:.4f} — {"Positive and significant" if mean_ic > 0.02 else "Weak positive" if mean_ic > 0 else "Negative"}
  ({"above 0.03 threshold" if abs(mean_ic) > 0.03 else "below 0.03 threshold"})
- **IC IR**: {ic_ir:.3f} — {"Good stability" if ic_ir > 0.3 else "Moderate stability" if ic_ir > 0.15 else "Low stability"}
- **Hit Rate**: {hit_rate:.2%} — {"> 55% (consistent)" if hit_rate > 0.55 else "Near 50% (noisy)"}

## 5. Data Access

{rec}

## 6. Notes

- This evaluation uses the genuine Huatai paper methodology: intraday 1-min PV correlation,
  aggregated via multi-window rolling mean.
- The current `analysis_v2/factors/cpv.py` implementation approximates this using daily
  OHLCV data and multi-day rolling correlations. This evaluation validates whether the
  full intraday methodology adds predictive value.
- For production use, consider expanding the symbol universe beyond CSI 500 and testing
  alternative lookback windows.
"""


# ============================================================================
# Main
# ============================================================================


def main():
    # 1. Discover available symbols
    files = sorted(DATA_CACHE.glob("*.parquet"))
    symbols = [f.stem for f in files]

    if not symbols:
        logger.error("No minute data found in %s", DATA_CACHE)
        logger.error("Run scripts/dl_cpv_minute_data.py first.")
        sys.exit(1)

    logger.info("Found %d stocks with minute data", len(symbols))

    # 2. Load minute data
    data = load_minute_data(symbols)
    logger.info("Loaded %d valid stock datasets", len(data))

    if len(data) < 10:
        logger.error("Insufficient data: %d stocks. Need >= 10 for IC.", len(data))
        sys.exit(1)

    # 3. Build CPV panel
    cpv_panel = build_cpv_panel(data)
    if cpv_panel.empty:
        logger.error("CPV panel is empty!")
        sys.exit(1)

    # 4. Load returns & compute forward
    active_symbols = list(cpv_panel.columns)
    ret_panel = load_daily_returns(active_symbols)

    if ret_panel.empty:
        logger.error("No return data available!")
        sys.exit(1)

    fwd_ret = forward_returns(ret_panel, horizon=5)

    # 5. Evaluate IC
    common_syms = cpv_panel.columns.intersection(fwd_ret.columns).unique()
    common_dates = cpv_panel.index.intersection(fwd_ret.index)

    logger.info("Common: %d dates x %d symbols", len(common_dates), len(common_syms))

    cpv_aligned = cpv_panel.loc[common_dates, common_syms]
    fwd_aligned = fwd_ret.loc[common_dates, common_syms]

    result = evaluate_ic(cpv_aligned, fwd_aligned)

    # 6. Print summary
    print("\n" + "=" * 60)
    print("  CPV Factor IC Evaluation (1-min intraday)")
    print("=" * 60)
    error = result.pop("error", None)
    ic_series = result.pop("ic_series", None)
    roll_ic = result.pop("roll_ic", None)
    for k, v in result.items():
        print(f"  {k:20s}: {v}")
    if error:
        print(f"  ERROR: {error}")
    print("=" * 60)

    # 7. Generate report
    report = generate_report(result, cpv_panel, len(symbols))
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    logger.info("Report written to %s", REPORT_PATH)

    # 8. Summary verdict
    mean_ic = result.get("mean_ic", 0)
    if abs(mean_ic) > 0.03:
        print(
            f"\n>>> |IC| = {abs(mean_ic):.4f} > 0.03: RECOMMEND CacheTable registration"
        )
    else:
        print(f"\n>>> |IC| = {abs(mean_ic):.4f} <= 0.03: CacheTable NOT recommended")
    print(f"    Report: {REPORT_PATH}")


if __name__ == "__main__":
    main()
