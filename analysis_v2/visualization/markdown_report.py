"""Report generation — Markdown backtest reports."""

from __future__ import annotations

from pathlib import Path

from analysis_v2.core.types import BacktestResult


class MarkdownReportGenerator:
    """Build a Markdown report from a BacktestResult section by section."""

    def __init__(self, result: BacktestResult):
        self._r = result
        self._sections: list[str] = []

    def add_overview(self) -> MarkdownReportGenerator:
        self._sections.append(f"""## Overview

| Metric | Value |
|--------|-------|
| Total Return | {self._r.total_return:.2%}
| Annual Return | {self._r.annual_return:.2%}
| Sharpe Ratio | {self._r.sharpe_ratio:.3f}
| Max Drawdown | {self._r.max_drawdown:.2%}
| Win Rate | {self._r.win_rate:.2%}
| Volatility | {self._r.volatility:.2%}
| Calmar Ratio | {self._r.calmar_ratio:.3f}
| Total Trades | {self._r.trades}
""")
        return self

    def add_benchmark_comparison(self) -> MarkdownReportGenerator:
        if self._r.benchmark_returns:
            self._sections.append(f"""## Benchmark Comparison

| Metric | Value |
|--------|-------|
| Alpha | {self._r.alpha:.4f}
| Beta | {self._r.beta:.3f}
| Information Ratio | {self._r.information_ratio:.3f}
| Tracking Error | {self._r.tracking_error:.2%}
| Up Capture | {self._r.up_capture:.2%}
| Down Capture | {self._r.down_capture:.2%}
| Treynor Ratio | {self._r.treynor_ratio:.3f}
| Relative Drawdown | {self._r.relative_drawdown:.2%}
""")
        return self

    def add_period_breakdown(self) -> MarkdownReportGenerator:
        if self._r.monthly_returns:
            self._sections.append(f"""## Period Breakdown

| Metric | Value |
|--------|-------|
| Monthly Win Rate | {self._r.monthly_win_rate:.2%}
| Best Month | {self._r.best_month[0]} ({self._r.best_month[1]:.2%})
| Worst Month | {self._r.worst_month[0]} ({self._r.worst_month[1]:.2%})
""")
        return self

    def add_risk_metrics(self) -> MarkdownReportGenerator:
        self._sections.append(f"""## Risk Metrics

| Metric | Value |
|--------|-------|
| Annual Volatility | {self._r.volatility:.2%}
| Max Drawdown | {self._r.max_drawdown:.2%}
| Sharpe Ratio (95% CI) | [{self._r.sharpe_ci_lower:.3f}, {self._r.sharpe_ci_upper:.3f}]
| Annual Return (95% CI) | [{self._r.annual_return_ci_lower:.2%}, {self._r.annual_return_ci_upper:.2%}]
| t-statistic (vs zero) | {self._r.return_t_stat:.3f}
| p-value | {self._r.return_p_value:.4f}
""")
        return self

    def add_trade_analysis(self) -> MarkdownReportGenerator:
        ta = self._r.trade_analysis
        if ta:
            self._sections.append(f"""## Trade Analysis

| Metric | Value |
|--------|-------|
| Total Trades | {ta.get("total_trades", 0)}
| Win Count / Loss Count | {ta.get("win_count", 0)} / {ta.get("loss_count", 0)}
| Win Rate | {ta.get("win_rate", 0):.2%}
| Avg Win P&L | {ta.get("avg_win_pnl_pct", 0):.2%}
| Avg Loss P&L | {ta.get("avg_loss_pnl_pct", 0):.2%}
| Payoff Ratio | {ta.get("payoff_ratio", 0):.3f}
| Expectancy | {ta.get("expectancy", 0):.4f}
| Avg Holding Days | {ta.get("avg_holding_days", 0):.1f}
| Max Consecutive Wins | {ta.get("max_consecutive_wins", 0)}
| Max Consecutive Losses | {ta.get("max_consecutive_losses", 0)}
| Avg Win Holding Days | {ta.get("avg_win_holding_days", 0):.1f}
| Avg Loss Holding Days | {ta.get("avg_loss_holding_days", 0):.1f}
""")
        return self

    def add_var_metrics(
        self,
        var_95: float = 0.0,
        cvar_95: float = 0.0,
        skewness: float = 0.0,
        kurtosis: float = 0.0,
    ) -> MarkdownReportGenerator:
        self._sections.append(f"""## Value-at-Risk Metrics

| Metric | Value |
|--------|-------|
| VaR (95%) | {var_95:.2%}
| CVaR (95%) | {cvar_95:.2%}
| Skewness | {skewness:.3f}
| Kurtosis | {kurtosis:.3f}
""")
        return self

    def add_charts_section(self, chart_rel_paths: list[str]) -> MarkdownReportGenerator:
        """Embed chart images at the end of the report.

        Parameters
        ----------
        chart_rel_paths : list[str]
            Relative paths from the report's location to the chart PNG files.
        """
        if not chart_rel_paths:
            return self
        lines = ["\n## Charts\n"]
        for f in chart_rel_paths:
            name = Path(f).stem.replace("_", " ").title()
            lines.append(f"\n![{name}]({f})\n")
        self._sections.extend(lines)
        return self

    def generate(self) -> str:
        header = f"# Backtest Report\n\n**Backtest ID:** {self._r.backtest_id}  \n**Timestamp:** {self._r.timestamp}\n"
        return header + "\n".join(self._sections)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(self.generate(), encoding="utf-8")
