"""Factor timing — dynamic factor weighting (AlphaForge B direction).

Rolling IC-weighted factor combination that adapts to recent market conditions.
Compared to static weights, dynamic weighting can nearly double IC
(2.43% → 4.40% per AlphaForge, AAAI2025).

Three methods:
1. rolling_ic: weight = recent IC (most adaptive)
2. momentum_aware: weight = rolling IC * IR (double-screened)
3. linear_fit: weight = OLS coefficient from recent window (smoother)

Usage:
    from analysis_v2.backtesting.factor_timing import combine_with_timing

    # Multiple factors as dict of panels
    factors = {"momentum": panel1, "value": panel2, "quality": panel3}
    combined = combine_with_timing(factors, returns, method="rolling_ic", window=60)
"""

from __future__ import annotations

import logging
from typing import Any, Literal

import numpy as np
import pandas as pd

from analysis_v2.core.ic_core import cross_sectional_ic

logger = logging.getLogger(__name__)


def rolling_ic_weights(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    window: int = 60,
    min_stocks: int = 30,
    min_obs: int = 20,
) -> pd.DataFrame:
    """Compute rolling IC for each column of factor_panel.

    Returns a DataFrame (dates × columns) where each entry is the
    rolling window IC of that factor column against returns_panel.

    Args:
        factor_panel: date × symbol factor values (multi-column = multi-factor)
        returns_panel: date × symbol forward returns
        window: rolling window for IC computation
        min_stocks: minimum stocks per day for IC
        min_obs: minimum non-NaN IC values

    Returns:
        DataFrame(dates × factor_cols) of rolling IC values
    """
    # Daily IC for each factor column
    daily_ics = {}
    for col in factor_panel.columns:
        ic_series = cross_sectional_ic(
            factor_panel[[col]], returns_panel, min_stocks=min_stocks
        )
        daily_ics[col] = ic_series

    ic_df = pd.DataFrame(daily_ics)
    if ic_df.empty:
        return pd.DataFrame()

    # Expand index to all dates
    all_dates = factor_panel.index.intersection(returns_panel.index)
    ic_df = ic_df.reindex(all_dates)

    # Rolling mean IC
    rolling = ic_df.rolling(window=window, min_periods=min_obs).mean()
    return rolling.dropna(how="all")


def momentum_aware_weights(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    window: int = 60,
    ir_window: int = 120,
    min_stocks: int = 30,
    min_obs: int = 20,
) -> pd.DataFrame:
    """Momentum-aware weighting: weight = rolling_IC * IR.

    Screens out factors with high recent IC but unstable history.
    IR = mean(IC) / std(IC), so unstable factors get downweighted.

    Args:
        factor_panel: date × symbol factor values (multi-column)
        returns_panel: date × symbol forward returns
        window: rolling window for IC
        ir_window: rolling window for IR (must be >= window)
        min_stocks: minimum stocks per day for IC
        min_obs: minimum non-NaN IC values

    Returns:
        DataFrame(dates × factor_cols) of momentum-aware weights
    """
    mean_ic = rolling_ic_weights(
        factor_panel,
        returns_panel,
        window=window,
        min_stocks=min_stocks,
        min_obs=min_obs,
    )
    if mean_ic.empty:
        return pd.DataFrame()

    # Rolling std of IC for IR
    daily_ics = {}
    for col in factor_panel.columns:
        ic_series = cross_sectional_ic(
            factor_panel[[col]], returns_panel, min_stocks=min_stocks
        )
        daily_ics[col] = ic_series
    ic_df = pd.DataFrame(daily_ics)

    rolling_std = (
        ic_df.rolling(window=ir_window, min_periods=min_obs).std().replace(0, np.nan)
    )
    rolling_ir = mean_ic / rolling_std

    weights = mean_ic * rolling_ir.abs()
    return weights.dropna(how="all")


def _softmax_weights(weight_df: pd.DataFrame, temperature: float = 1.0) -> pd.DataFrame:
    """Apply softmax normalization across columns per date."""
    arr = weight_df.values.copy()
    arr = arr - arr.mean(axis=1, keepdims=True)
    arr = np.exp(arr / temperature)
    col_sum = np.nansum(arr, axis=1, keepdims=True)
    col_sum = np.where(col_sum == 0, 1, col_sum)
    arr = arr / col_sum
    result = pd.DataFrame(arr, index=weight_df.index, columns=weight_df.columns)
    # Zero out NaN rows
    result[weight_df.isna().all(axis=1)] = 0.0
    return result


def _minmax_weights(weight_df: pd.DataFrame) -> pd.DataFrame:
    """Min-max normalize weights to [0, 1] per date, then sum to 1."""
    result = weight_df.copy()
    for date in result.index:
        row = result.loc[date].dropna()
        if len(row) == 0:
            result.loc[date] = 0.0
            continue
        rmin, rmax = row.min(), row.max()
        if rmax > rmin:
            result.loc[date] = (result.loc[date] - rmin) / (rmax - rmin)
        else:
            result.loc[date] = 0.0
        col_sum = result.loc[date].sum()
        if col_sum > 0:
            result.loc[date] = result.loc[date] / col_sum
    return result


def _l2_regularized_weights(
    weight_df: pd.DataFrame,
    prev_weights: pd.DataFrame | None = None,
    l2_lambda: float = 0.01,
    turnover_lambda: float = 0.0,
    temperature: float = 1.0,
) -> pd.DataFrame:
    """Softmax with L2 regularization and optional turnover constraint.

    L2 shrinkage pulls weights toward zero (prevents over-concentration).
    Turnover penalty smooths changes from prev_weights (reduces trading costs).

    Args:
        weight_df: raw IC-based weights (date × factor_cols)
        prev_weights: previous period weights for turnover constraint
        l2_lambda: L2 regularization strength (0 = no shrinkage)
        turnover_lambda: turnover penalty strength (0 = no constraint)
        temperature: softmax temperature (higher = more uniform)

    Returns:
        DataFrame(date × factor_cols) of regularized weights
    """
    arr = weight_df.values.copy()

    # L2 shrinkage: pull toward zero
    if l2_lambda > 0:
        arr = arr - l2_lambda * arr

    # Turnover penalty: penalize deviation from previous weights
    if turnover_lambda > 0 and prev_weights is not None:
        prev = prev_weights.reindex(index=weight_df.index).ffill().values
        arr = arr - turnover_lambda * (arr - prev)

    # Softmax
    arr = arr - arr.mean(axis=1, keepdims=True)
    arr = np.exp(arr / temperature)
    col_sum = np.nansum(arr, axis=1, keepdims=True)
    col_sum = np.where(col_sum == 0, 1, col_sum)
    arr = arr / col_sum

    result = pd.DataFrame(arr, index=weight_df.index, columns=weight_df.columns)
    result[weight_df.isna().all(axis=1)] = 0.0
    return result


def combine_with_timing(
    factor_panels: dict[str, pd.DataFrame] | pd.DataFrame,
    returns_panel: pd.DataFrame,
    *,
    method: Literal["rolling_ic", "momentum_aware"] = "rolling_ic",
    window: int = 60,
    ir_window: int = 120,
    normalize: Literal["softmax", "minmax", "none", "l2_regularized"] = "softmax",
    min_stocks: int = 30,
    l2_lambda: float = 0.01,
    turnover_lambda: float = 0.0,
) -> pd.DataFrame:
    """Combine multiple factor panels using dynamic timing weights.

    Args:
        factor_panels: dict of {name: date×symbol panel} or single MultiIndex DF
        returns_panel: date×symbol forward returns
        method: weight computation method
        window: rolling window for IC
        ir_window: rolling window for IR (only used with momentum_aware)
        normalize: how to normalize weights across factors per date
        min_stocks: minimum stocks per day for IC
        l2_lambda: L2 regularization shrinkage (0 = no shrinkage)
        turnover_lambda: turnover penalty strength (0 = no constraint)

    Returns:
        DataFrame(date × symbol) of combined factor values
    """
    if isinstance(factor_panels, dict) and len(factor_panels) == 0:
        msg = "factor_panels is empty"
        raise ValueError(msg)
    if isinstance(factor_panels, dict) and len(factor_panels) == 1:
        _name, panel = next(iter(factor_panels.items()))
        return panel

    if isinstance(factor_panels, dict):
        return _combine_dict_with_timing(
            factor_panels,
            returns_panel,
            method=method,
            window=window,
            ir_window=ir_window,
            normalize=normalize,
            min_stocks=min_stocks,
            l2_lambda=l2_lambda,
            turnover_lambda=turnover_lambda,
        )

    # DataFrame path
    multi = factor_panels
    names = list(multi.columns)
    # Compute timing weights
    if method == "rolling_ic":
        weights = rolling_ic_weights(
            multi, returns_panel, window=window, min_stocks=min_stocks
        )
    elif method == "momentum_aware":
        weights = momentum_aware_weights(
            multi,
            returns_panel,
            window=window,
            ir_window=ir_window,
            min_stocks=min_stocks,
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    if weights.empty:
        logger.warning(
            "No valid weights computed, falling back to equal-weight average"
        )
        n = len(names)
        return (
            multi.mean(axis=1)
            .to_frame("combined")
            .reindex(columns=multi.columns, method="ffill")
            .fillna(0.0)
        )

    # Normalize
    if normalize == "softmax":
        weights = _softmax_weights(weights)
    elif normalize == "minmax":
        weights = _minmax_weights(weights)
    elif normalize == "l2_regularized":
        weights = _l2_regularized_weights(
            weights, l2_lambda=l2_lambda, turnover_lambda=turnover_lambda
        )
    # "none" → use raw weights as-is

    # Apply weights
    combined = pd.DataFrame(
        0.0,
        index=multi.index,
        columns=multi.columns if isinstance(multi, pd.DataFrame) else multi.index,
    )
    if not isinstance(multi, pd.DataFrame):
        combined = pd.DataFrame(index=combined.index)

    # Weighted sum across factor columns
    combined_values = np.zeros(multi.shape[0])
    for col in multi.columns:
        w = weights[col].reindex(multi.index).fillna(0.0).values
        combined_values += w * multi[col].values

    return pd.DataFrame(
        combined_values,
        index=multi.index,
        columns=multi.columns if isinstance(multi, pd.DataFrame) else multi.index,
    )



def _combine_dict_with_timing(
    factor_panels: dict[str, pd.DataFrame],
    returns_panel: pd.DataFrame,
    *,
    method: str = "rolling_ic",
    window: int = 60,
    ir_window: int = 120,
    normalize: str = "softmax",
    min_stocks: int = 30,
    l2_lambda: float = 0.01,
    turnover_lambda: float = 0.0,
) -> pd.DataFrame:
    """Handle dict input: compute per-factor IC, then weighted combination.

    Unlike the DataFrame path (which flattens all columns into one panel),
    this computes one IC series per factor panel and uses those as weights
    for the final weighted sum. This avoids the n_factors x n_stocks column
    explosion that breaks the rolling_ic_weights approach.
    """
    names = list(factor_panels.keys())

    # Common dates across all factors + returns
    common_dates = sorted(
        set.intersection(
            *[set(p.index) for p in factor_panels.values()],
            set(returns_panel.index),
        )
    )
    if len(common_dates) < window + 20:
        raise ValueError(f"Not enough dates ({len(common_dates)}) for window={window}")

    # Per-factor IC: one IC series per factor (across all stocks)
    ic_dict: dict[str, pd.Series] = {}
    for name in names:
        panel = factor_panels[name]
        ic = cross_sectional_ic(panel, returns_panel, min_stocks=min_stocks)
        ic_dict[name] = ic

    ic_df = pd.DataFrame(ic_dict).reindex(common_dates)

    # Compute weights from IC history
    if method == "rolling_ic":
        weights_raw = ic_df.rolling(window=window, min_periods=20).mean()
    elif method == "momentum_aware":
        mean_ic = ic_df.rolling(window=window, min_periods=20).mean()
        ic_std = (
            ic_df.rolling(window=ir_window, min_periods=20).std().replace(0, np.nan)
        )
        weights_raw = mean_ic / ic_std * mean_ic
    else:
        raise ValueError(f"Unknown method: {method}")

    weights_raw = weights_raw.dropna(how="all")
    if weights_raw.empty:
        msg = "No valid rolling IC weights computed"
        raise ValueError(msg)

    # Normalize
    if normalize == "softmax":
        weights = _softmax_weights(weights_raw)
    elif normalize == "minmax":
        weights = _minmax_weights(weights_raw)
    elif normalize == "l2_regularized":
        weights = _l2_regularized_weights(
            weights_raw, l2_lambda=l2_lambda, turnover_lambda=turnover_lambda
        )
    else:
        weights = weights_raw.fillna(0.0)

    # Weighted sum of factor panels (symbol union to maximize coverage)
    all_symbols = sorted(set.union(*[set(p.columns) for p in factor_panels.values()]))
    combined = pd.DataFrame(0.0, index=common_dates, columns=all_symbols)
    coverage = pd.DataFrame(0, index=common_dates, columns=all_symbols)

    for name in names:
        w = weights[name].reindex(common_dates).fillna(0.0)
        p = factor_panels[name].reindex(index=common_dates, columns=all_symbols)
        combined += w * p.fillna(0.0)
        coverage += (~p.isna()).astype(int)

    # Stocks with zero coverage from any factor get NaN (excluded from selection)
    return combined.where(coverage > 0, np.nan)


def evaluate_timing_improvement(
    factor_panels: dict[str, pd.DataFrame] | pd.DataFrame,
    returns_panel: pd.DataFrame,
    *,
    window: int = 60,
    methods: list[str] | None = None,
) -> dict[str, Any]:
    """Compare static-weight IC vs dynamic-weight IC.

    Returns dict with IC statistics for each method.

    Args:
        factor_panels: dict or multi-column DataFrame of factor panels
        returns_panel: date×symbol forward returns
        window: rolling window
        methods: methods to compare, default ["static", "rolling_ic"]

    Returns:
        dict with per-method IC stats
    """
    if methods is None:
        methods = ["static", "rolling_ic"]

    if isinstance(factor_panels, dict):
        names = list(factor_panels.keys())
        panels = list(factor_panels.values())
        n = len(names)
        static_combined = sum(panels) / n
    else:
        static_combined = factor_panels.mean(axis=1).to_frame("combined")
        static_combined.columns = [static_combined.columns[0]]

    results: dict[str, Any] = {}

    for method in methods:
        if method == "static":
            combined = static_combined
        else:
            combined = combine_with_timing(
                factor_panels,
                returns_panel,
                method=method,
                window=window,  # type: ignore[arg-type]
            )

        ic_series = cross_sectional_ic(
            combined if isinstance(combined, pd.DataFrame) else combined.to_frame("f"),
            returns_panel,
        ).dropna()

        ic_mean = float(ic_series.mean())
        ic_std = float(ic_series.std())
        ic_ir = ic_mean / ic_std if ic_std > 1e-10 else 0.0
        ic_pos_ratio = float((ic_series > 0).mean())

        results[method] = {
            "mean_ic": round(ic_mean, 5),
            "ic_std": round(ic_std, 5),
            "ic_ir": round(ic_ir, 5),
            "pos_ratio": round(ic_pos_ratio, 3),
            "n_days": len(ic_series),
        }

    results["_improvement"] = {}
    if "static" in results and "rolling_ic" in results:
        static_ic = abs(results["static"]["mean_ic"])
        dynamic_ic = abs(results["rolling_ic"]["mean_ic"])
        if static_ic > 1e-10:
            results["_improvement"]["ic_change_pct"] = round(
                (dynamic_ic - static_ic) / static_ic * 100, 1
            )

    return results


__all__ = [
    "combine_with_timing",
    "evaluate_timing_improvement",
    "momentum_aware_weights",
    "rolling_ic_weights",
]
