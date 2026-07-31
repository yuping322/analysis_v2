"""Backtest results export module."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pandas as pd

from analysis_v2.core.types import BacktestResult

# 2026-07-31 修复 backtesting → visualization 反向依赖：和 framework.py 一致
# 全部延迟 import 避免 import 期静态反向依赖。
_MARKDOWN_REPORT = None


def _markdown_report():
    global _MARKDOWN_REPORT
    if _MARKDOWN_REPORT is None:
        _MARKDOWN_REPORT = importlib.import_module(
            "analysis_v2.visualization.markdown_report"
        )
    return _MARKDOWN_REPORT


def export_to_parquet(result: BacktestResult, path: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = result.to_dict()
    scalars = {k: [v] for k, v in d.items() if isinstance(v, (int, float, str, bool))}
    df = pd.DataFrame(scalars)
    df.to_parquet(path, index=False)


def export_to_json(result: BacktestResult, path: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8"
    )


def export_to_markdown(result: BacktestResult, path: str | None = None) -> str:
    MarkdownReportGenerator = _markdown_report().MarkdownReportGenerator

    equity = pd.Series(result.equity_curve)
    returns = equity.pct_change().dropna()
    var_95 = float(returns.quantile(0.05)) if len(returns) >= 2 else 0.0
    cvar_95 = (
        float(returns[returns <= var_95].mean())
        if len(returns[returns <= var_95]) > 0
        else 0.0
    )
    skew = float(returns.skew()) if len(returns) >= 3 else 0.0
    kurt = float(returns.kurtosis()) if len(returns) >= 4 else 0.0
    gen = MarkdownReportGenerator(result)
    md = (
        gen.add_overview()
        .add_benchmark_comparison()
        .add_risk_metrics()
        .add_var_metrics(var_95, cvar_95, skew, kurt)
        .add_period_breakdown()
        .add_trade_analysis()
        .generate()
    )
    if path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
    return md


def export_comparison_to_markdown(
    results: dict[str, BacktestResult], path: str | None = None
) -> str:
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
    for label, attr, fmt in [
        ("Sharpe CI Lower", "sharpe_ci_lower", "{:.3f}"),
        ("Sharpe CI Upper", "sharpe_ci_upper", "{:.3f}"),
        ("p-value", "return_p_value", "{:.4f}"),
    ]:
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
