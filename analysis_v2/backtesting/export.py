"""Backtest results export module."""
from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analysis_v2.types_integration import BacktestResult


def export_to_parquet(result: BacktestResult, path: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = asdict(result)
    scalars = {k: [v] for k, v in d.items() if isinstance(v, (int, float, str, bool))}
    df = pd.DataFrame(scalars)
    df.to_parquet(path, index=False)


def export_to_json(result: BacktestResult, path: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(result), indent=2, ensure_ascii=False), encoding="utf-8")


def _compute_risk_metrics(result: BacktestResult) -> dict[str, float]:
    equity = pd.Series(result.equity_curve)
    returns = equity.pct_change().dropna()
    if len(returns) < 2:
        return {"var_95": 0.0, "cvar_95": 0.0, "skewness": 0.0, "kurtosis": 0.0}
    var_95 = float(returns.quantile(0.05))
    cvar_95 = float(returns[returns <= var_95].mean()) if (returns <= var_95).any() else 0.0
    skewness = float(returns.skew())
    kurtosis = float(returns.kurtosis())
    return {"var_95": var_95, "cvar_95": cvar_95, "skewness": skewness, "kurtosis": kurtosis}


def export_to_markdown(result: BacktestResult, path: str | None = None) -> str:
    name = result.backtest_id or "Backtest"
    ts = result.timestamp or datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines: list[str] = []
    lines.append(f"# Backtest Report: {name}")
    lines.append(f"**Date:** {ts}")
    lines.append("")

    lines.append("## Performance Metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| Total Return | {result.total_return:.2%} |")
    lines.append(f"| Annual Return | {result.annual_return:.2%} |")
    lines.append(f"| Sharpe Ratio | {result.sharpe_ratio:.3f} |")
    lines.append(f"| Calmar Ratio | {result.calmar_ratio:.3f} |")
    lines.append(f"| Max Drawdown | {result.max_drawdown:.2%} |")
    lines.append(f"| Win Rate | {result.win_rate:.2%} |")
    lines.append(f"| Volatility | {result.volatility:.2%} |")
    lines.append("")

    risk = _compute_risk_metrics(result)
    lines.append("## Risk Metrics")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| VaR (95%) | {risk['var_95']:.2%} |")
    lines.append(f"| CVaR (95%) | {risk['cvar_95']:.2%} |")
    lines.append(f"| Skewness | {risk['skewness']:.3f} |")
    lines.append(f"| Kurtosis | {risk['kurtosis']:.3f} |")
    lines.append("")

    lines.append("## Statistical Significance")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|--------|-------|")
    lines.append(f"| Sharpe CI (95%) | [{result.sharpe_ci_lower:.3f}, {result.sharpe_ci_upper:.3f}] |")
    lines.append(f"| Annual Return CI (95%) | [{result.annual_return_ci_lower:.2%}, {result.annual_return_ci_upper:.2%}] |")
    lines.append(f"| t-statistic (return vs zero) | {result.return_t_stat:.3f} |")
    lines.append(f"| p-value | {result.return_p_value:.4f} |")
    lines.append("")

    ta = result.trade_analysis
    if ta:
        lines.append("## Trade Analysis")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|--------|-------|")
        lines.append(f"| Total Trades | {ta.get('total_trades', 0)} |")
        lines.append(f"| Win Rate | {ta.get('win_rate', 0):.2%} |")
        lines.append(f"| Avg Win P&L | {ta.get('avg_win_pnl_pct', 0):.2%} |")
        lines.append(f"| Avg Loss P&L | {ta.get('avg_loss_pnl_pct', 0):.2%} |")
        lines.append(f"| Payoff Ratio | {ta.get('payoff_ratio', 0):.3f} |")
        lines.append(f"| Avg Holding Days | {ta.get('avg_holding_days', 0):.1f} |")
        lines.append("")

    if path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines), encoding="utf-8")

    return "\n".join(lines)


def export_comparison_to_markdown(results: dict[str, BacktestResult], path: str | None = None) -> str:
    names = list(results.keys())
    lines: list[str] = []
    lines.append("# Strategy Comparison Report")
    lines.append("")
    lines.append(f"**Strategies:** {len(results)}  ")
    lines.append("")

    metrics = [
        ("Total Return", "total_return", "{:.2%}"),
        ("Annual Return", "annual_return", "{:.2%}"),
        ("Sharpe Ratio", "sharpe_ratio", "{:.3f}"),
        ("Calmar Ratio", "calmar_ratio", "{:.3f}"),
        ("Max Drawdown", "max_drawdown", "{:.2%}"),
        ("Win Rate", "win_rate", "{:.2%}"),
        ("Volatility", "volatility", "{:.2%}"),
        ("Trades", "trades", "{}"),
        ("Alpha", "alpha", "{:.4f}"),
        ("Beta", "beta", "{:.3f}"),
        ("Information Ratio", "information_ratio", "{:.3f}"),
        ("Tracking Error", "tracking_error", "{:.2%}"),
    ]

    header = "| Metric | " + " | ".join(names) + " |"
    sep = "|--------|" + "--------|" * len(names)
    lines.append(header)
    lines.append(sep)

    for label, attr, fmt in metrics:
        row = f"| {label} |"
        for name in names:
            val = getattr(results[name], attr, 0)
            row += f" {fmt.format(val)} |"
        lines.append(row)

    lines.append("")
    lines.append("### Statistical Significance")
    lines.append("")
    lines.append("| Metric | " + " | ".join(names) + " |")
    lines.append("|--------|" + "--------|" * len(names))
    for label, attr, fmt in [("Sharpe CI Lower", "sharpe_ci_lower", "{:.3f}"),
                               ("Sharpe CI Upper", "sharpe_ci_upper", "{:.3f}"),
                               ("p-value", "return_p_value", "{:.4f}")]:
        row = f"| {label} |"
        for name in names:
            val = getattr(results[name], attr, 0)
            row += f" {fmt.format(val)} |"
        lines.append(row)

    if path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(lines), encoding="utf-8")

    return "\n".join(lines)
