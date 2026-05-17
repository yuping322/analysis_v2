"""Batch factor discovery with regime-awareness and correlation dedup."""

from __future__ import annotations

import ast
import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


from analysis_v2.factors.expression.evaluator import is_safe


def detect_regime(close: pd.Series) -> pd.Series:
    """Label each date as 'uptrend', 'downtrend', or 'range' using SMA20/SMA60.

    Args:
        close: Price series indexed by date.

    Returns:
        Series with same index, values in {"uptrend", "downtrend", "range"}.
    """
    sma20 = close.rolling(20).mean()
    sma60 = close.rolling(60).mean()
    regime = pd.Series("range", index=close.index)
    regime[(sma20 > sma60) & (close > sma20)] = "uptrend"
    regime[(sma20 < sma60) & (close < sma20)] = "downtrend"
    return regime


def compute_factor_values(
    expression: str,
    stock_data: dict[str, pd.DataFrame],
) -> dict[str, pd.Series]:
    """Compute factor values for each stock given an expression.

    Supports simple column arithmetic and rolling operations.
    """
    safe_ops = {
        "+": lambda a, b: a + b,
        "-": lambda a, b: a - b,
        "*": lambda a, b: a * b,
        "/": lambda a, b: a / b,
    }

    results: dict[str, pd.Series] = {}
    for symbol, df in stock_data.items():
        try:
            result = _eval_expression(expression, df, safe_ops)
            if result is not None:
                results[symbol] = result
        except Exception as exc:
            logger.debug("Failed to compute '%s' for %s: %s", expression, symbol, exc)
    return results


def _eval_expression(
    expr: str,
    df: pd.DataFrame,
    safe_ops: dict[str, Any],
) -> pd.Series | None:
    safe_builtins: dict[str, Any] = {
        "abs": abs,
        "log": np.log,
        "sqrt": np.sqrt,
        "exp": np.exp,
        "sign": np.sign,
        "max": max,
        "min": min,
        "sum": sum,
    }
    for col in df.columns:
        safe_builtins[col] = df[col]

    if not is_safe(expr):
        logger.warning("Unsafe or invalid expression: %s", expr)
        return None

    tree = ast.parse(expr, mode="eval")
    return eval(compile(tree, "<expression>", "eval"), {"__builtins__": {}}, safe_builtins)  # noqa: S307


def evaluate_ic(
    factor_values: dict[str, pd.Series],
    stock_data: dict[str, pd.DataFrame],
    return_col: str = "returns",
) -> pd.Series:
    """Compute daily cross-sectional IC (rank correlation) for a factor.

    For each date, rank factor values and returns across stocks, then
    compute Spearman correlation.
    """
    all_dates: set[pd.Timestamp] = set()
    for sv in factor_values.values():
        all_dates.update(sv.index)
    for sd in stock_data.values():
        if return_col in sd.columns:
            all_dates.update(sd.index)

    ic_values: dict[pd.Timestamp, float] = {}
    for date in sorted(all_dates):
        factor_slice: dict[str, float] = {}
        return_slice: dict[str, float] = {}
        for symbol in factor_values:
            fv = factor_values.get(symbol)
            sd = stock_data.get(symbol)
            if fv is None or sd is None:
                continue
            if date in fv.index and date in sd.index:
                fval = fv.loc[date]
                rval = sd.loc[date, return_col] if return_col in sd.columns else None
                if pd.notna(fval) and rval is not None and pd.notna(rval):
                    factor_slice[symbol] = fval
                    return_slice[symbol] = rval

        if len(factor_slice) < 10:
            continue

        f_series = pd.Series(factor_slice)
        r_series = pd.Series(return_slice)
        ic_val = f_series.corr(r_series, method="spearman")
        if pd.notna(ic_val):
            ic_values[date] = ic_val

    return pd.Series(ic_values)


def discover_recent_factors(
    factor_defs: dict[str, str],
    stock_data: dict[str, pd.DataFrame],
    end_date: str,
    eval_days: int = 90,
) -> list[dict]:
    """Score factor definitions in a recent window with regime-awareness.

    For each factor:
      - Compute factor values per stock
      - Compute daily IC time-series over the eval window
      - Detect market regime using a representative stock or composite
      - Score: weighted combination of mean_IC, IC_IR, and regime bonus

    Args:
        factor_defs: Mapping of factor name -> expression string
        stock_data: Mapping of symbol -> OHLCV/returns DataFrame
        end_date: Upper bound for evaluation window
        eval_days: Number of days to look back

    Returns:
        Scored factors sorted by composite score descending.
    """
    end = pd.Timestamp(end_date)
    start = end - pd.Timedelta(days=eval_days)

    # Use first stock for regime detection
    representative = next(iter(stock_data.values())) if stock_data else pd.DataFrame()
    if "close" in representative.columns:
        regime = detect_regime(representative["close"].loc[start:end])
        current_regime = regime.iloc[-1] if not regime.empty else "range"
    else:
        current_regime = "range"

    results: list[dict] = []
    for name, expr in factor_defs.items():
        factor_vals = compute_factor_values(expr, stock_data)
        if not factor_vals:
            continue

        ic_series = evaluate_ic(factor_vals, stock_data)
        ic_window = (
            ic_series.loc[start:end] if not ic_series.empty else pd.Series(dtype=float)
        )
        if len(ic_window) < 5:
            continue

        mean_ic = float(ic_window.mean())
        std_ic = float(ic_window.std())
        ic_ir = mean_ic / (std_ic + 1e-8)

        # Regime bonus: +0.02 if factor performs well in current regime
        regime_ic = (
            ic_window.loc[regime.loc[ic_window.index] == current_regime]
            if not regime.empty
            else ic_window
        )
        regime_mean = float(regime_ic.mean()) if len(regime_ic) > 0 else 0.0
        regime_bonus = (
            0.02 if regime_mean > mean_ic else -0.02 if regime_mean < 0 else 0.0
        )

        positive_ratio = float((ic_window > 0).mean())
        composite = mean_ic * 0.3 + ic_ir * 0.3 + positive_ratio * 0.2 + regime_bonus

        results.append(
            {
                "name": name,
                "expression": expr,
                "mean_ic": mean_ic,
                "ic_std": std_ic,
                "ic_ir": ic_ir,
                "positive_ratio": positive_ratio,
                "regime_mean_ic": regime_mean,
                "regime": str(current_regime),
                "composite_score": composite,
                "n_days": len(ic_window),
            }
        )

    results.sort(key=lambda r: r["composite_score"], reverse=True)
    return results


def dedup_by_correlation(
    factors: list[dict],
    factor_values: dict[str, pd.DataFrame],
    threshold: float = 0.7,
) -> tuple[list[dict], dict]:
    """Greedily deduplicate factors by IC time-series correlation.

    Starting from the highest-scored factor, keep it, then skip any
    subsequent factor whose IC time-series has correlation > threshold
    with any kept factor.

    Args:
        factors: Scored factors sorted descending by score.
        factor_values: Mapping of factor name -> daily IC Series.
        threshold: Correlation threshold (default 0.7).

    Returns:
        (selected_factors, redundant_map) where redundant_map maps
        factor name -> {"correlated_with": <name>, "correlation": <value>}.
    """
    selected: list[dict] = []
    redundant_map: dict[str, dict[str, Any]] = {}

    kept_ic: dict[str, pd.Series] = {}

    for factor in factors:
        name = factor.get("name") or factor.get("factor_name", "")
        if not name:
            selected.append(factor)
            continue
        ic_series = factor_values.get(name)
        if (
            ic_series is None
            or not isinstance(ic_series, pd.Series)
            or ic_series.dropna().empty
        ):
            selected.append(factor)
            continue

        redundant = False
        for kept_name, kept_ic_series in kept_ic.items():
            aligned = pd.concat([ic_series, kept_ic_series], axis=1).dropna()
            if len(aligned) < 10:
                continue
            corr = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))
            if corr > threshold:
                redundant_map[name] = {
                    "correlated_with": kept_name,
                    "correlation": round(corr, 4),
                }
                redundant = True
                break

        if not redundant:
            selected.append(factor)
            kept_ic[name] = ic_series

    return selected, redundant_map


def compute_rank_ic(factor_wide: pd.DataFrame, rets: pd.DataFrame) -> pd.Series:
    """Compute daily cross-sectional rank IC between factor and forward returns.

    Parameters
    ----------
    factor_wide : DataFrame with dates as index, symbols as columns
    rets        : Forward return DataFrame with same index/column structure

    Returns
    -------
    Series of daily rank IC values (indexed by date).
    """
    common_d = factor_wide.index.intersection(rets.index)
    common_s = factor_wide.columns.intersection(rets.columns)
    if len(common_d) < 5 or len(common_s) < 30:
        return pd.Series(dtype=float)
    f = factor_wide.loc[common_d, common_s]
    r = rets.loc[common_d, common_s]
    rank_ic = f.rank(axis=1).corrwith(r.rank(axis=1), axis=1).dropna()
    return rank_ic
