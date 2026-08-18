"""Bridge ML/backtest outputs to canonical performance analytics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.backtesting.metrics import calculate_metrics


def _returns(performance: pd.DataFrame | pd.Series) -> pd.Series:
    if isinstance(performance, pd.Series):
        return performance.astype(float).dropna().sort_index()
    date_col = "trade_date" if "trade_date" in performance.columns else "date"
    if date_col in performance.columns:
        performance = performance.set_index(date_col)
    for name in ("net_return", "gross_return", "return", "returns"):
        if name in performance.columns:
            return (
                pd.to_numeric(performance[name], errors="coerce").dropna().sort_index()
            )
    msg = "performance requires net_return, gross_return, or return"
    raise ValueError(msg)


def compute_advanced_analytics(
    performance: pd.DataFrame,
    benchmark_returns: pd.Series | None = None,
    weights: pd.DataFrame | None = None,
    trade_log: list[dict[str, Any]] | pd.DataFrame | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Return stable metrics, risk quantiles, and optional benchmark spread."""
    returns = _returns(performance)
    metrics = calculate_metrics(returns)
    result: dict[str, Any] = {
        "metrics": metrics.__dict__,
        "risk": {
            "var_95": float(returns.quantile(0.05)) if len(returns) else 0.0,
            "cvar_95": float(returns[returns <= returns.quantile(0.05)].mean())
            if len(returns)
            else 0.0,
            "n_days": len(returns),
        },
    }
    if benchmark_returns is not None:
        aligned = pd.concat([returns, benchmark_returns], axis=1, join="inner").dropna()
        if not aligned.empty:
            spread = aligned.iloc[:, 0] - aligned.iloc[:, 1]
            result["benchmark"] = {
                "mean_daily_excess": float(spread.mean()),
                "excess_t_stat": float(
                    spread.mean() / (spread.std(ddof=1) / np.sqrt(len(spread)))
                )
                if len(spread) > 1 and spread.std(ddof=1) > 0
                else 0.0,
            }
    if weights is not None and not weights.empty:
        result["weights"] = {
            "rows": len(weights),
            "columns": list(weights.columns),
        }
    if trade_log is not None:
        result["trade_log_rows"] = len(trade_log)
    if verbose:
        print(
            f"total_return={metrics.total_return:.4f} sharpe={metrics.sharpe_ratio:.3f}"
        )
    return result


def export_v3_to_markdown(
    v3_result: dict[str, Any],
    output_path: str | None = None,
    **kwargs: Any,
) -> str:
    """Render a small Markdown report for a V3-compatible result dictionary."""
    performance = v3_result.get("performance", pd.DataFrame())
    analytics = (
        compute_advanced_analytics(performance, **kwargs)
        if not performance.empty
        else {}
    )
    lines = ["# ML 回测报告", ""]
    for name, value in analytics.get("metrics", {}).items():
        if isinstance(value, (int, float)):
            lines.append(f"- {name}: {value:.6g}")
    report = "\n".join(lines) + "\n"
    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            handle.write(report)
    return report


__all__ = ["compute_advanced_analytics", "export_v3_to_markdown"]
