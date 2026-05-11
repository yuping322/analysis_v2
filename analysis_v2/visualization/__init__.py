"""Factor visualization and reporting module.

Includes charts, tear sheets, and markdown report generation (formerly reporting/).
"""

from __future__ import annotations

from analysis_v2.visualization.charts import (
    plot_correlation_heatmap,
    plot_cumulative_returns_comparison,
    plot_drawdown_curve,
    plot_equity_curve,
    plot_equity_curves_multi,
    plot_factor_radar,
    plot_group_returns,
    plot_holdings_count,
    plot_ic_decay,
    plot_ic_distribution,
    plot_ic_timeseries,
    plot_metrics_comparison_bar,
    plot_monthly_distribution,
    plot_monthly_returns_bar,
    plot_rolling_metrics,
)
from analysis_v2.visualization.markdown_report import MarkdownReportGenerator
from analysis_v2.visualization.reports import (
    ExcelReporter,
    FactorTearSheet,
    HTMLReporter,
    generate_comparison_report,
    generate_full_report,
    generate_mining_report,
)

__all__ = [
    # Factor charts
    "plot_ic_timeseries",
    "plot_ic_decay",
    "plot_group_returns",
    "plot_correlation_heatmap",
    "plot_factor_radar",
    "plot_equity_curve",
    "plot_rolling_metrics",
    "plot_ic_distribution",
    # Backtest charts
    "plot_equity_curves_multi",
    "plot_cumulative_returns_comparison",
    "plot_holdings_count",
    "plot_monthly_distribution",
    "plot_metrics_comparison_bar",
    "plot_drawdown_curve",
    "plot_monthly_returns_bar",
    # Reports
    "FactorTearSheet",
    "generate_mining_report",
    "generate_comparison_report",
    "generate_full_report",
    "MarkdownReportGenerator",
    "HTMLReporter",
    "ExcelReporter",
]
