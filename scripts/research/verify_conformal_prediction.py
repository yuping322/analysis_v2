"""Verify conformal prediction on existing ML pipeline.

Uses XGBoost + simple split conformal prediction (no mapie dependency).
Evaluates whether conformal filtering (y_lower > 0) improves stock selection.

Usage:
    uv run python3 scripts/research/verify_conformal_prediction.py
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from analysis_v2.core import FactorCache


def main():
    START = "2024-06-01"
    END = "2025-12-31"
    FACTOR_NAMES = [
        "corr_c10_only",
        "liquidity_amihud",
        "market_leverage",
        "growth_composite_score",
        "net_asset_growth_rate",
    ]
    ALPHA = 0.10
    TRAIN_RATIO = 0.60
    CALIB_RATIO = 0.20
    MIN_STOCKS_FOR_IC = 10

    print("=" * 60)
    print("Conformal Prediction Verification")
    print("=" * 60)
    print(f"Factors: {FACTOR_NAMES}")
    print(f"Period:  {START}  ->  {END}")
    print(f"Alpha:   {ALPHA}  (=> {1 - ALPHA:.0%} PI)")
    print(
        f"Split:   train {TRAIN_RATIO:.0%} / calib {CALIB_RATIO:.0%} / test {1 - TRAIN_RATIO - CALIB_RATIO:.0%}"
    )
    print()

    # 1. Load data
    t_start = time.time()
    print("Loading data via FactorCache...")
    cache = FactorCache()
    factor_dict, returns = cache.with_returns(FACTOR_NAMES, START, END)

    # 2. Stack into flat table: one row per (date, symbol) cross-section
    print(
        f"  Stacking {len(FACTOR_NAMES)} factor panels x {len(returns):,} return entries..."
    )
    factor_flat = pd.concat(
        {name: panel.stack() for name, panel in factor_dict.items()},
        axis=1,
    )
    return_flat = returns.stack()
    return_flat.name = "return"
    data = factor_flat.join(return_flat, how="inner").dropna()
    print(f"  Total samples (date x stock): {len(data):,}")
    print(f"  Data load took {time.time() - t_start:.1f}s")
    print()

    # 3. Time-based split
    dates = sorted(data.index.get_level_values(0).unique())
    n = len(dates)
    n_train = int(n * TRAIN_RATIO)
    n_calib = int(n * CALIB_RATIO)
    train_dates = dates[:n_train]
    calib_dates = dates[n_train : n_train + n_calib]
    test_dates = dates[n_train + n_calib :]

    train = data.loc[train_dates]
    calib = data.loc[calib_dates]
    test = data.loc[test_dates]
    print(f"  Train:  {len(train):,} samples ({len(train_dates)} days)")
    print(f"  Calib:  {len(calib):,} samples ({len(calib_dates)} days)")
    print(f"  Test:   {len(test):,} samples ({len(test_dates)} days)")
    print()

    # 4. Train XGBoost
    X_train = train[FACTOR_NAMES].values
    y_train = train["return"].values
    X_calib = calib[FACTOR_NAMES].values
    y_calib = calib["return"].values

    print("Training XGBRegressor (n_estimators=200, max_depth=5)...")
    t_train = time.time()
    model = XGBRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        random_state=42,
        verbosity=0,
    )
    model.fit(X_train, y_train)
    train_r2 = model.score(X_train, y_train)
    calib_r2 = model.score(X_calib, y_calib)
    print(f"  Train R2:  {train_r2:.4f}  ({time.time() - t_train:.1f}s)")
    print(f"  Calib R2:  {calib_r2:.4f}")

    # 5. Calibrate — nonconformity scores via absolute residuals
    y_calib_pred = model.predict(X_calib)
    calib_residuals = np.abs(y_calib - y_calib_pred)
    q_alpha = np.quantile(calib_residuals, 1 - ALPHA)
    print("\nCalibration")
    print(f"  Residual mean:   {calib_residuals.mean():.6f}")
    print(f"  Residual median: {np.median(calib_residuals):.6f}")
    print(f"  Quantile ({1 - ALPHA:.0%}):        {q_alpha:.6f}")

    # 6. Predict + prediction intervals on test
    X_test = test[FACTOR_NAMES].values
    y_test = test["return"].values
    y_test_pred = model.predict(X_test)

    test_results = pd.DataFrame(
        {
            "y_true": y_test,
            "y_pred": y_test_pred,
            "y_lower": y_test_pred - q_alpha,
            "y_upper": y_test_pred + q_alpha,
        },
        index=test.index,
    )

    # Coverage
    covered = (test_results["y_true"] >= test_results["y_lower"]) & (
        test_results["y_true"] <= test_results["y_upper"]
    )
    coverage = covered.mean()
    avg_width = (test_results["y_upper"] - test_results["y_lower"]).mean()
    print("\nTest set results")
    print(f"  Coverage:           {coverage:.3f}  (target {1 - ALPHA:.3f})")
    print(f"  Avg interval width: {avg_width:.6f}")

    # 7. IC on all test predictions (per-date Spearman rank correlation)
    ic_all = compute_ic(test_results, "y_pred", "y_true", MIN_STOCKS_FOR_IC)
    print(
        f"  IC (all):           {ic_all['mean_ic']:+.4f}  "
        f"(std={ic_all['std_ic']:.4f}, n_dates={ic_all['n_dates']})"
    )

    # 8. Conformal filter: only stocks where y_lower > 0
    filtered = test_results[test_results["y_lower"] > 0]
    n_filtered = len(filtered)
    pct_filtered = n_filtered / len(test_results) * 100
    print("\nConformal filter (y_lower > 0)")
    print(
        f"  Stocks retained: {n_filtered:,} / {len(test_results):,}  ({pct_filtered:.1f}%)"
    )

    if n_filtered >= MIN_STOCKS_FOR_IC:
        ic_filt = compute_ic(filtered, "y_pred", "y_true", MIN_STOCKS_FOR_IC)
        hit_rate_filt = (filtered["y_true"] > 0).mean()
        hit_rate_all = (test_results["y_true"] > 0).mean()
        print(
            f"  IC (filtered):      {ic_filt['mean_ic']:+.4f}  "
            f"(std={ic_filt['std_ic']:.4f}, n_dates={ic_filt['n_dates']})"
        )
        print(f"  Hit rate (filtered): {hit_rate_filt:.3f}  (all: {hit_rate_all:.3f})")
        print(f"  IC delta:           {ic_filt['mean_ic'] - ic_all['mean_ic']:+.4f}")
    else:
        print("  (too few stocks for meaningful IC)")
        ic_filt = {"mean_ic": float("nan")}

    # 9. Per-date breakdown
    print(
        f"\n{'Date':<14} {'n_all':>6} {'IC_all':>8} {'n_filt':>6} {'IC_filt':>8} {'cov':>6}"
    )
    print("-" * 54)
    for date, grp in test_results.groupby(level=0):
        grp_filt = grp[grp["y_lower"] > 0]
        cov = (
            (grp["y_true"] >= grp["y_lower"]) & (grp["y_true"] <= grp["y_upper"])
        ).mean()
        ic_a = _safe_ic(grp["y_pred"], grp["y_true"])
        ic_f = (
            _safe_ic(grp_filt["y_pred"], grp_filt["y_true"])
            if len(grp_filt) >= MIN_STOCKS_FOR_IC
            else np.nan
        )
        print(
            f"{str(date)[:14]:<14} {len(grp):>6} {ic_a:>+8.4f} {len(grp_filt):>6} {ic_f:>+8.4f} {cov:>6.3f}"
        )

    print()
    print("=" * 60)
    delta_str = (
        f"IC delta: {ic_filt['mean_ic'] - ic_all['mean_ic']:+.4f}"
        if n_filtered >= MIN_STOCKS_FOR_IC
        else ""
    )
    print(
        f"Coverage: {coverage:.1%} vs target {1 - ALPHA:.0%} "
        f"{'ON TARGET' if abs(coverage - (1 - ALPHA)) < 0.03 else 'off'}"
    )
    print(delta_str)
    print("=" * 60)


def _safe_ic(pred: pd.Series, true: pd.Series) -> float:
    if len(pred) < 10:
        return np.nan
    ic, _ = spearmanr(pred, true)
    return ic if not np.isnan(ic) else np.nan


def compute_ic(
    df: pd.DataFrame, pred_col: str, true_col: str, min_stocks: int = 10
) -> dict:
    ics = []
    for _, grp in df.groupby(level=0):
        if len(grp) < min_stocks:
            continue
        ic, _ = spearmanr(grp[pred_col], grp[true_col])
        if not np.isnan(ic):
            ics.append(ic)
    return {
        "mean_ic": float(np.mean(ics)) if ics else np.nan,
        "std_ic": float(np.std(ics)) if ics else np.nan,
        "n_dates": len(ics),
    }


if __name__ == "__main__":
    main()
