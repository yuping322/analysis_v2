"""Tear sheet and report generation for factor analysis."""
from __future__ import annotations

import base64
import io
import json
import textwrap
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis_v2.backtesting.metrics import BacktestMetrics
from analysis_v2.evaluation.types import EvaluationResult
from analysis_v2.types_integration import BacktestResult, MiningResult


class FactorTearSheet:
    """HTML/Markdown tear sheet for a single factor."""

    def __init__(
        self,
        factor_name: str,
        ic_series: pd.Series,
        group_returns: list[float],
        metrics: dict,
        equity_curve: pd.Series | None = None,
    ):
        self.factor_name = factor_name
        self.ic_series = ic_series
        self.group_returns = group_returns
        self.metrics = metrics
        self.equity_curve = equity_curve
        self._generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    @staticmethod
    def _fig_to_b64(fig: plt.Figure) -> str:
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        buf.seek(0)
        data = base64.b64encode(buf.read()).decode("utf-8")
        plt.close(fig)
        return data

    def _build_charts(self) -> dict[str, str]:
        from analysis_v2.visualization.charts import (
            plot_equity_curve,
            plot_group_returns,
            plot_ic_decay,
            plot_ic_timeseries,
        )

        charts = {}
        ic_decay_data = {}
        for k, v in self.metrics.get("ic_decay", {}).items():
            ic_decay_data[int(k)] = v
        if isinstance(ic_decay_data.get(1), (float, int)):
            charts["ic_decay"] = self._fig_to_b64(
                plot_ic_decay(ic_decay_data)
            )
        charts["ic_timeseries"] = self._fig_to_b64(plot_ic_timeseries(self.ic_series))
        charts["group_returns"] = self._fig_to_b64(plot_group_returns(self.group_returns))
        if self.equity_curve is not None:
            charts["equity_curve"] = self._fig_to_b64(
                plot_equity_curve(self.equity_curve)
            )
        if "correlation" in self.metrics:
            from analysis_v2.visualization.charts import plot_correlation_heatmap

            charts["correlation"] = self._fig_to_b64(
                plot_correlation_heatmap(self.metrics["correlation"])
            )
        return charts

    def generate_html(self, output_path: str | None = None) -> str:
        charts = self._build_charts()
        metrics_html = "".join(
            f"<tr><td>{k}</td><td>{v:.4f}</td></tr>\n"
            for k, v in sorted(self.metrics.items())
            if isinstance(v, (int, float))
        )
        chart_sections = ""
        for name, b64 in charts.items():
            chart_sections += (
                f'<div class="chart">\n'
                f"  <h3>{name.replace('_', ' ').title()}</h3>\n"
                f'  <img src="data:image/png;base64,{b64}" alt="{name}" style="max-width:100%;">\n'
                f"</div>\n"
            )

        html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>Factor Report - {self.factor_name}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 20px; color: #333; }}
  h1 {{ color: #2c3e50; border-bottom: 2px solid #3498db; padding-bottom: 8px; }}
  h2 {{ color: #2980b9; }}
  table {{ border-collapse: collapse; width: 100%; margin: 16px 0; }}
  th, td {{ border: 1px solid #ddd; padding: 8px 12px; text-align: left; }}
  th {{ background-color: #3498db; color: white; }}
  tr:nth-child(even) {{ background-color: #f2f2f2; }}
  .chart {{ margin: 24px 0; }}
  .chart h3 {{ margin-bottom: 8px; }}
  .summary {{ color: #7f8c8d; font-size: 14px; margin-bottom: 20px; }}
</style>
</head>
<body>
<h1>{self.factor_name}</h1>
<p class="summary">Generated at: {self._generated_at}</p>

<h2>Performance Summary</h2>
<table>
<tr><th>Metric</th><th>Value</th></tr>
{metrics_html}
</table>

<h2>Charts</h2>
{chart_sections}
</body>
</html>"""
        if output_path:
            Path(output_path).write_text(html, encoding="utf-8")
        return html

    def generate_markdown(self, output_path: str | None = None) -> str:
        lines = [
            f"# {self.factor_name}",
            f"",
            f"**Generated at:** {self._generated_at}",
            f"",
            f"## Performance Summary",
            f"",
            f"| Metric | Value |",
            f"| ------ | ----- |",
        ]
        for k, v in sorted(self.metrics.items()):
            if isinstance(v, (int, float)):
                lines.append(f"| {k} | {v:.4f} |")

        lines.extend([
            f"",
            f"## Key Metrics",
            f"",
        ])
        ic_mean = self.metrics.get("ic_mean", 0)
        ic_ir = self.metrics.get("ic_ir", 0)
        sharpe = self.metrics.get("sharpe_ratio", 0)
        lines.append(f"- **IC Mean:** {ic_mean:.4f}")
        lines.append(f"- **IC IR:** {ic_ir:.4f}")
        lines.append(f"- **Sharpe Ratio:** {sharpe:.4f}")

        lines.extend([
            f"",
            f"## Interpretation",
            f"",
        ])
        if ic_mean > 0.02:
            lines.append(f"- The factor shows a **strong positive IC**, indicating good predictive power.")
        elif ic_mean > 0:
            lines.append(f"- The factor shows a **weak positive IC**.")
        else:
            lines.append(f"- The factor shows a **negative IC**, consider inverting the signal.")

        if ic_ir > 0.5:
            lines.append(f"- High IC IR suggests the predictive signal is **consistent** over time.")
        else:
            lines.append(f"- Low IC IR suggests the predictive signal is **noisy**.")

        q_returns = self.group_returns
        if len(q_returns) >= 5:
            spread = q_returns[-1] - q_returns[0]
            if spread > 0:
                lines.append(f"- The **Q5 - Q1 spread** is positive ({spread:.4f}), indicating good monotonicity.")
            else:
                lines.append(f"- The **Q5 - Q1 spread** is negative ({spread:.4f}), the factor may lack monotonicity.")

        md = "\n".join(lines)
        if output_path:
            Path(output_path).write_text(md, encoding="utf-8")
        return md

    def save(self, output_path: str, format: str = "html") -> str:
        path = Path(output_path)
        if format == "html":
            self.generate_html(str(path))
        elif format == "md":
            self.generate_markdown(str(path))
        else:
            raise ValueError(f"Unsupported format: {format}")
        return str(path)


def generate_mining_report(mining_result: MiningResult) -> str:
    """Generate a Markdown report from a MiningResult."""
    lines = [
        f"# Factor Mining Report",
        f"",
        f"**Generated at:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"",
        f"## Mining Configuration",
        f"",
    ]
    stats = mining_result.generation_stats or {}
    for k, v in stats.items():
        if k == "config":
            for ck, cv in v.items() if isinstance(v, dict) else []:
                lines.append(f"- **{ck}:** {cv}")
        else:
            lines.append(f"- **{k}:** {v}")

    lines.extend([
        f"",
        f"## Evolution Progress",
        f"",
        f"| Generation | Max Fitness | Avg Fitness |",
        f"| ---------- | ----------- | ----------- |",
    ])
    for gen_idx, fits in enumerate(mining_result.fitness_history):
        if fits:
            lines.append(f"| {gen_idx} | {max(fits):.6f} | {np.mean(fits):.6f} |")

    lines.extend([
        f"",
        f"## Top-10 Discovered Factors",
        f"",
        f"| Rank | Expression | Fitness |",
        f"| ---- | ---------- | ------- |",
    ])
    for i, factor in enumerate(mining_result.best_factors[:10]):
        expr = factor.get("expression", factor.get("expr", "N/A"))
        fitness = factor.get("fitness", factor.get("score", 0))
        lines.append(f"| {i + 1} | `{expr}` | {fitness:.6f} |")

    if "diversity" in stats:
        lines.extend([
            f"",
            f"## Diversity Trend",
            f"",
            f"Diversity metric: {stats['diversity']:.4f}",
        ])

    if "early_stop_generation" in stats:
        lines.extend([
            f"",
            f"## Early Stopping",
            f"",
            f"Training stopped early at generation {stats['early_stop_generation']} due to convergence.",
        ])

    lines.append(f"\n**Elapsed time:** {mining_result.elapsed_seconds:.2f}s")
    return "\n".join(lines)


def generate_comparison_report(
    results: dict[str, BacktestResult],
    metric_names: list[str] | None = None,
) -> str:
    """Generate a comparison Markdown report for multiple backtest results."""
    if metric_names is None:
        metric_names = [
            "total_return", "annual_return", "sharpe_ratio", "max_drawdown",
            "calmar_ratio", "win_rate", "volatility",
        ]

    rows = []
    for name, result in results.items():
        row = {"Strategy": name}
        for metric in metric_names:
            row[metric] = getattr(result, metric, result.metrics.get(metric, 0))
        rows.append(row)

    df = pd.DataFrame(rows).set_index("Strategy")

    lines = [
        f"# Strategy Comparison Report",
        f"",
        f"**Generated at:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"",
        f"## Performance Comparison",
        f"",
    ]

    header = "| Strategy | " + " | ".join(metric_names) + " |"
    sep = "| -------- | " + " | ".join("--------" for _ in metric_names) + " |"
    lines.append(header)
    lines.append(sep)

    rankings = {}
    for metric in metric_names:
        best_val = df[metric].max() if metric not in ("max_drawdown", "volatility") else df[metric].min()
        rankings[metric] = df[metric].idxmax() if metric not in ("max_drawdown", "volatility") else df[metric].idxmin()

    for strategy, row in df.iterrows():
        parts = [f"| {strategy}"]
        for metric in metric_names:
            val = row[metric]
            is_best = rankings[metric] == strategy
            formatted = f"**{val:.4f}**" if is_best else f"{val:.4f}"
            parts.append(formatted)
        parts.append("|")
        lines.append(" ".join(parts))

    lines.extend([
        f"",
        f"## Rankings",
        f"",
    ])
    for metric in metric_names:
        lines.append(f"- **Best {metric}:** {rankings[metric]} ({df[metric].max() if metric not in ('max_drawdown', 'volatility') else df[metric].min():.4f})")

    overall = df.mean(axis=1).sort_values(ascending=False)
    lines.extend([
        f"",
        f"## Overall Rank",
        f"",
    ])
    for rank, (strategy, _) in enumerate(overall.items(), 1):
        lines.append(f"{rank}. {strategy}")

    return "\n".join(lines)


def generate_full_report(
    factor_name: str,
    evaluation_result: Any,
    backtest_result: BacktestResult | None = None,
    output_dir: str = ".",
) -> str:
    """Generate a comprehensive HTML tear sheet combining evaluation and backtest results."""
    ic_series = None
    group_returns = []
    metrics = {}

    if hasattr(evaluation_result, "quality_gate") and evaluation_result.quality_gate:
        qg = evaluation_result.quality_gate
        ic_analysis = qg.ic_analysis
        group_analysis = qg.group_analysis
        ic_series = ic_analysis.rolling_ic
        group_returns = [
            group_analysis.q1_return,
            group_analysis.q_returns.get("q2", 0),
            group_analysis.q_returns.get("q3", 0),
            group_analysis.q_returns.get("q4", 0),
            group_analysis.q5_return,
        ]
        metrics = {
            "ic_mean": ic_analysis.ic_mean,
            "ic_std": ic_analysis.ic_std,
            "ic_ir": ic_analysis.ic_ir,
            "ic_positive_ratio": ic_analysis.ic_positive_ratio,
            "ic_half_life": ic_analysis.ic_half_life,
            "spread_return": group_analysis.spread_return,
            "annualized_spread": group_analysis.annualized_spread,
            "monotonicity": group_analysis.monotonicity,
            "quality_score": qg.score,
        }
    elif isinstance(evaluation_result, dict):
        ic_series = pd.Series(evaluation_result.get("ic_series", []))
        group_returns = evaluation_result.get("group_returns", [])
        metrics = evaluation_result.get("metrics", {})

    equity_curve = None
    if backtest_result is not None:
        ec = backtest_result.equity_curve
        if isinstance(ec, list):
            equity_curve = pd.Series(ec)
        elif isinstance(ec, pd.Series):
            equity_curve = ec
        metrics.update({
            "total_return": backtest_result.total_return,
            "annual_return": backtest_result.annual_return,
            "sharpe_ratio": backtest_result.sharpe_ratio,
            "max_drawdown": backtest_result.max_drawdown,
            "calmar_ratio": backtest_result.calmar_ratio,
            "win_rate": backtest_result.win_rate,
            "volatility": backtest_result.volatility,
        })

    sheet = FactorTearSheet(factor_name, ic_series, group_returns, metrics, equity_curve)

    output_path = str(Path(output_dir) / f"{factor_name}_report.html")
    sheet.save(output_path, format="html")
    return output_path
