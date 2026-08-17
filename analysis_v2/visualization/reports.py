"""Tear sheet and report generation for factor analysis."""

from __future__ import annotations

import base64
import html
import io
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis_v2.core.types import BacktestResult, MiningResult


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
            charts["ic_decay"] = self._fig_to_b64(plot_ic_decay(ic_decay_data))
        charts["ic_timeseries"] = self._fig_to_b64(plot_ic_timeseries(self.ic_series))
        charts["group_returns"] = self._fig_to_b64(
            plot_group_returns(self.group_returns)
        )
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
        esc_name = html.escape(str(self.factor_name), quote=True)
        metrics_html = "".join(
            f"<tr><td>{html.escape(str(k))}</td><td>{v:.4f}</td></tr>\n"
            for k, v in sorted(self.metrics.items())
            if isinstance(v, (int, float))
        )
        chart_sections = ""
        for name, b64 in charts.items():
            title = html.escape(name.replace("_", " ").title(), quote=True)
            alt = html.escape(name, quote=True)
            chart_sections += (
                f'<div class="chart">\n'
                f"  <h3>{title}</h3>\n"
                f'  <img src="data:image/png;base64,{b64}" alt="{alt}" style="max-width:100%;">\n'
                f"</div>\n"
            )

        html_out = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>Factor Report - {esc_name}</title>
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
<h1>{esc_name}</h1>
<p class="summary">Generated at: {html.escape(self._generated_at, quote=True)}</p>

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
            Path(output_path).write_text(html_out, encoding="utf-8")
        return html_out

    def generate_markdown(self, output_path: str | None = None) -> str:
        lines = [
            f"# {self.factor_name}",
            "",
            f"**Generated at:** {self._generated_at}",
            "",
            "## Performance Summary",
            "",
            "| Metric | Value |",
            "| ------ | ----- |",
        ]
        for k, v in sorted(self.metrics.items()):
            if isinstance(v, (int, float)):
                lines.append(f"| {k} | {v:.4f} |")

        lines.extend(
            [
                "",
                "## Key Metrics",
                "",
            ]
        )
        ic_mean = self.metrics.get("ic_mean", 0)
        ic_ir = self.metrics.get("ic_ir", 0)
        sharpe = self.metrics.get("sharpe_ratio", 0)
        lines.append(f"- **IC Mean:** {ic_mean:.4f}")
        lines.append(f"- **IC IR:** {ic_ir:.4f}")
        lines.append(f"- **Sharpe Ratio:** {sharpe:.4f}")

        lines.extend(
            [
                "",
                "## Interpretation",
                "",
            ]
        )
        if ic_mean > 0.02:
            lines.append(
                "- The factor shows a **strong positive IC**, indicating good predictive power."
            )
        elif ic_mean > 0:
            lines.append("- The factor shows a **weak positive IC**.")
        else:
            lines.append(
                "- The factor shows a **negative IC**, consider inverting the signal."
            )

        if ic_ir > 0.5:
            lines.append(
                "- High IC IR suggests the predictive signal is **consistent** over time."
            )
        else:
            lines.append("- Low IC IR suggests the predictive signal is **noisy**.")

        q_returns = self.group_returns
        if len(q_returns) >= 5:
            spread = q_returns[-1] - q_returns[0]
            if spread > 0:
                lines.append(
                    f"- The **Q5 - Q1 spread** is positive ({spread:.4f}), indicating good monotonicity."
                )
            else:
                lines.append(
                    f"- The **Q5 - Q1 spread** is negative ({spread:.4f}), the factor may lack monotonicity."
                )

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
        "# Factor Mining Report",
        "",
        f"**Generated at:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Mining Configuration",
        "",
    ]
    stats = mining_result.generation_stats or {}
    for k, v in stats.items():
        if k == "config":
            for ck, cv in v.items() if isinstance(v, dict) else []:
                lines.append(f"- **{ck}:** {cv}")
        else:
            lines.append(f"- **{k}:** {v}")

    lines.extend(
        [
            "",
            "## Evolution Progress",
            "",
            "| Generation | Max Fitness | Avg Fitness |",
            "| ---------- | ----------- | ----------- |",
        ]
    )
    for gen_idx, fits in enumerate(mining_result.fitness_history):
        if fits:
            lines.append(f"| {gen_idx} | {max(fits):.6f} | {np.mean(fits):.6f} |")

    lines.extend(
        [
            "",
            "## Top-10 Discovered Factors",
            "",
            "| Rank | Expression | Fitness |",
            "| ---- | ---------- | ------- |",
        ]
    )
    for i, factor in enumerate(mining_result.best_factors[:10]):
        expr = factor.get("expression", factor.get("expr", "N/A"))
        fitness = factor.get("fitness", factor.get("score", 0))
        lines.append(f"| {i + 1} | `{expr}` | {fitness:.6f} |")

    if "diversity" in stats:
        lines.extend(
            [
                "",
                "## Diversity Trend",
                "",
                f"Diversity metric: {stats['diversity']:.4f}",
            ]
        )

    if "early_stop_generation" in stats:
        lines.extend(
            [
                "",
                "## Early Stopping",
                "",
                f"Training stopped early at generation {stats['early_stop_generation']} due to convergence.",
            ]
        )

    lines.append(f"\n**Elapsed time:** {mining_result.elapsed_seconds:.2f}s")
    return "\n".join(lines)


def generate_comparison_report(
    results: dict[str, BacktestResult],
    metric_names: list[str] | None = None,
) -> str:
    """Generate a comparison Markdown report for multiple backtest results."""
    if metric_names is None:
        metric_names = [
            "total_return",
            "annual_return",
            "sharpe_ratio",
            "max_drawdown",
            "calmar_ratio",
            "win_rate",
            "volatility",
        ]

    rows = []
    for name, result in results.items():
        row = {"Strategy": name}
        for metric in metric_names:
            row[metric] = getattr(result, metric, result.metrics.get(metric, 0))
        rows.append(row)

    df = pd.DataFrame(rows).set_index("Strategy")

    lines = [
        "# Strategy Comparison Report",
        "",
        f"**Generated at:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Performance Comparison",
        "",
    ]

    header = "| Strategy | " + " | ".join(metric_names) + " |"
    sep = "| -------- | " + " | ".join("--------" for _ in metric_names) + " |"
    lines.append(header)
    lines.append(sep)

    rankings = {}
    for metric in metric_names:
        best_val = (
            df[metric].max()
            if metric not in ("max_drawdown", "volatility")
            else df[metric].min()
        )
        rankings[metric] = (
            df[metric].idxmax()
            if metric not in ("max_drawdown", "volatility")
            else df[metric].idxmin()
        )

    for strategy, row in df.iterrows():
        parts = [f"| {strategy}"]
        for metric in metric_names:
            val = row[metric]
            is_best = rankings[metric] == strategy
            formatted = f"**{val:.4f}**" if is_best else f"{val:.4f}"
            parts.append(formatted)
        parts.append("|")
        lines.append(" ".join(parts))

    lines.extend(
        [
            "",
            "## Rankings",
            "",
        ]
    )
    for metric in metric_names:
        lines.append(
            f"- **Best {metric}:** {rankings[metric]} ({df[metric].max() if metric not in ('max_drawdown', 'volatility') else df[metric].min():.4f})"
        )

    overall = df.mean(axis=1).sort_values(ascending=False)
    lines.extend(
        [
            "",
            "## Overall Rank",
            "",
        ]
    )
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
            "quality_score": evaluation_result.score.total_score
            if evaluation_result.score
            else 0,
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
        metrics.update(
            {
                "total_return": backtest_result.total_return,
                "annual_return": backtest_result.annual_return,
                "sharpe_ratio": backtest_result.sharpe_ratio,
                "max_drawdown": backtest_result.max_drawdown,
                "calmar_ratio": backtest_result.calmar_ratio,
                "win_rate": backtest_result.win_rate,
                "volatility": backtest_result.volatility,
            }
        )

    sheet = FactorTearSheet(
        factor_name, ic_series, group_returns, metrics, equity_curve
    )

    output_path = str(Path(output_dir) / f"{factor_name.lower()}_report.html")
    sheet.save(output_path, format="html")
    return output_path


# ======================================================================
# Backtest report generators (HTML + Excel)
# ======================================================================


class HTMLReporter:
    """Generate a standalone HTML backtest report with embedded charts.

    Parameters
    ----------
    output_dir : str
        Directory to write the HTML file into.
    """

    def __init__(self, output_dir: str = "./outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        metrics: dict[str, dict],
        image_paths: list[Path],
        title: str = "Backtest Report",
        filename: str = "report.html",
    ) -> Path:
        metrics_table = self._build_metrics_table(metrics)
        images_html = self._build_images_section(image_paths)

        html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>{title}</title>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:#f5f5f5; color:#333; line-height:1.6; padding:20px; }}
.container {{ max-width:1400px; margin:0 auto; background:white; border-radius:8px; box-shadow:0 2px 10px rgba(0,0,0,0.1); padding:30px; }}
h1 {{ text-align:center; color:#2c3e50; margin-bottom:10px; font-size:28px; }}
.subtitle {{ text-align:center; color:#7f8c8d; margin-bottom:30px; font-size:14px; }}
.metrics-section {{ margin-bottom:40px; }}
.metrics-section h2 {{ color:#34495e; margin-bottom:15px; padding-bottom:10px; border-bottom:2px solid #3498db; }}
table {{ width:100%; border-collapse:collapse; margin-bottom:20px; font-size:13px; }}
th {{ background:#3498db; color:white; padding:12px; text-align:left; font-weight:600; }}
td {{ padding:10px 12px; border-bottom:1px solid #ecf0f1; }}
tr:hover {{ background:#f8f9fa; }}
.positive {{ color:#27ae60; font-weight:600; }}
.negative {{ color:#e74c3c; font-weight:600; }}
.neutral {{ color:#7f8c8d; }}
.chart-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(600px,1fr)); gap:20px; margin-top:20px; }}
.chart-item {{ background:#fafafa; border-radius:6px; padding:15px; text-align:center; }}
.chart-item img {{ max-width:100%; height:auto; border-radius:4px; }}
.chart-item h3 {{ margin-bottom:10px; color:#2c3e50; font-size:14px; }}
.summary {{ background:#ecf0f1; padding:20px; border-radius:6px; margin-bottom:30px; }}
.summary-item {{ display:inline-block; margin-right:30px; margin-bottom:10px; }}
.summary-label {{ font-size:12px; color:#7f8c8d; }}
.summary-value {{ font-size:18px; font-weight:700; }}
</style>
</head>
<body>
<div class="container">
<h1>{title}</h1>
<p class="subtitle">生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
<div class="metrics-section"><h2>绩效指标对比</h2>{metrics_table}</div>
<div class="metrics-section"><h2>图表分析</h2>{images_html}</div>
</div>
</body>
</html>"""
        output_path = self.output_dir / filename
        output_path.write_text(html, encoding="utf-8")
        return output_path

    def _build_metrics_table(self, metrics: dict[str, dict]) -> str:
        if not metrics:
            return "<p>无数据</p>"
        labels = list(metrics.keys())
        metric_defs = [
            (
                "total_return",
                "总收益",
                lambda x: f"{x:+.2%}",
                lambda x: "positive" if x > 0 else "negative",
            ),
            (
                "annual_return",
                "年化收益",
                lambda x: f"{x:+.2%}",
                lambda x: "positive" if x > 0 else "negative",
            ),
            (
                "sharpe",
                "Sharpe",
                lambda x: f"{x:.2f}",
                lambda x: "positive" if x > 1 else "neutral",
            ),
            (
                "sortino",
                "Sortino",
                lambda x: f"{x:.2f}",
                lambda x: "positive" if x > 1 else "neutral",
            ),
            ("max_drawdown", "最大回撤", lambda x: f"{x:.2%}", lambda x: "negative"),
            ("volatility", "波动率", lambda x: f"{x:.2%}", lambda x: "neutral"),
            (
                "calmar",
                "Calmar",
                lambda x: f"{x:.2f}",
                lambda x: "positive" if x > 1 else "neutral",
            ),
            (
                "win_rate",
                "胜率",
                lambda x: f"{x:.1%}",
                lambda x: "positive" if x > 0.5 else "neutral",
            ),
            (
                "profit_factor",
                "盈亏比",
                lambda x: f"{x:.2f}",
                lambda x: "positive" if x > 1 else "neutral",
            ),
            ("trades", "交易次数", lambda x: f"{x}", lambda x: "neutral"),
            ("beta", "Beta", lambda x: f"{x:.2f}", lambda x: "neutral"),
            (
                "alpha",
                "Alpha",
                lambda x: f"{x:+.2%}",
                lambda x: "positive" if x > 0 else "negative",
            ),
            (
                "info_ratio",
                "信息比率",
                lambda x: f"{x:.2f}",
                lambda x: "positive" if x > 0.5 else "neutral",
            ),
        ]
        html = (
            "<table><tr><th>指标</th>"
            + "".join(f"<th>{label}</th>" for label in labels)
            + "</tr>"
        )
        for key, name, fmt, style_fn in metric_defs:
            html += f"<tr><td><strong>{name}</strong></td>"
            for label in labels:
                value = metrics[label].get(key, 0)
                html += f'<td class="{style_fn(value)}">{fmt(value)}</td>'
            html += "</tr>"
        html += "</table>"
        return html

    def _build_images_section(self, image_paths: list[Path]) -> str:
        if not image_paths:
            return "<p>无图表</p>"
        html = '<div class="chart-grid">'
        for path in image_paths:
            if not path.exists():
                continue
            try:
                img_data = base64.b64encode(path.read_bytes()).decode()
                ext = path.suffix.lower().replace(".", "").replace("jpg", "jpeg")
                html += f"""
                <div class="chart-item">
                <h3>{path.stem}</h3>
                <img src="data:image/{ext};base64,{img_data}" alt="{path.stem}">
                </div>"""
            except Exception:
                continue
        html += "</div>"
        return html


class ExcelReporter:
    """Generate a multi-sheet Excel backtest report.

    Parameters
    ----------
    output_dir : str
        Directory to write the Excel file into.
    """

    def __init__(self, output_dir: str = "./outputs"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate(
        self,
        results: dict[str, dict],
        metrics: dict[str, dict],
        filename: str = "report.xlsx",
    ) -> Path:
        output_path = self.output_dir / filename
        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            self._write_metrics_sheet(writer, metrics)
            self._write_equity_sheet(writer, results)
            self._write_monthly_returns_sheet(writer, results)
            self._write_daily_returns_sheet(writer, results)
            self._write_holdings_sheet(writer, results)
        return output_path

    def _write_metrics_sheet(self, writer, metrics: dict[str, dict]):
        if not metrics:
            return
        data = []
        for label, m in metrics.items():
            row = {"策略": label}
            row.update(m)
            data.append(row)
        df = pd.DataFrame(data)
        priority_cols = [
            "策略",
            "total_return",
            "annual_return",
            "sharpe",
            "sortino",
            "calmar",
            "max_drawdown",
            "volatility",
            "win_rate",
            "profit_factor",
            "trades",
            "beta",
            "alpha",
            "info_ratio",
            "correlation",
            "benchmark_return",
            "excess_return",
        ]
        cols = [c for c in priority_cols if c in df.columns]
        cols += [c for c in df.columns if c not in priority_cols]
        df = df[cols]
        rename_map = {
            "total_return": "总收益",
            "annual_return": "年化收益",
            "sharpe": "Sharpe",
            "sortino": "Sortino",
            "calmar": "Calmar",
            "max_drawdown": "最大回撤",
            "volatility": "波动率",
            "win_rate": "胜率",
            "profit_factor": "盈亏比",
            "trades": "交易次数",
            "avg_trade_return": "平均收益",
            "std_trade_return": "收益标准差",
            "avg_monthly_trades": "月均交易",
            "beta": "Beta",
            "alpha": "Alpha",
            "info_ratio": "信息比率",
            "correlation": "相关系数",
            "benchmark_return": "基准收益",
            "excess_return": "超额收益",
        }
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
        df.to_excel(writer, sheet_name="绩效指标", index=False)

    def _write_equity_sheet(self, writer, results: dict[str, dict]):
        if not results:
            return
        all_dates = None
        for r in results.values():
            if all_dates is None or len(r["dates"]) > len(all_dates):
                all_dates = r["dates"]
        df = pd.DataFrame(index=all_dates)
        for label, r in results.items():
            df[label] = pd.Series(r["equity"], index=r["dates"])
        df.index.name = "日期"
        df.to_excel(writer, sheet_name="净值序列")

    def _write_monthly_returns_sheet(self, writer, results: dict[str, dict]):
        if not results:
            return
        monthly_data = {}
        for label, r in results.items():
            dr = r["daily_rets"]
            monthly_data[label] = dr.resample("ME").apply(lambda x: (1 + x).prod() - 1)
        df = pd.DataFrame(monthly_data)
        df.index = [d.strftime("%Y-%m") for d in df.index]
        df.index.name = "月份"
        df.loc["平均"] = df.mean()
        df.to_excel(writer, sheet_name="月度收益")

    def _write_daily_returns_sheet(self, writer, results: dict[str, dict]):
        if not results:
            return
        daily_data = {}
        for label, r in results.items():
            daily_data[label] = r["daily_rets"]
        df = pd.DataFrame(daily_data)
        df.index = [d.strftime("%Y-%m-%d") for d in df.index]
        df.index.name = "日期"
        df.to_excel(writer, sheet_name="每日收益")

    def _write_holdings_sheet(self, writer, results: dict[str, dict]):
        if not results:
            return
        holdings_data = []
        for label, r in results.items():
            holdings = r.get("daily_holdings", [])
            if holdings:
                holdings_data.append(
                    {
                        "策略": label,
                        "平均持仓": float(np.mean(holdings)),
                        "最大持仓": int(np.max(holdings)),
                        "最小持仓": int(np.min(holdings)),
                        "中位数持仓": float(np.median(holdings)),
                    }
                )
        if holdings_data:
            pd.DataFrame(holdings_data).to_excel(
                writer, sheet_name="持仓统计", index=False
            )
