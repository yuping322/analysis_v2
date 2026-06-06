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
from analysis_v2.visualization.plotly_charts import (
    make_single_col_layout,
    plot_correlation_matrix,
    plot_cumulative_returns,
    plot_equity_drawdown,
    plot_ic_autocorrelation,
    plot_ic_cumulative,
    plot_ic_heatmap,
    plot_ic_monthly_heatmap,
    plot_ic_qq,
    plot_ic_stats_heatmap,
    plot_ic_timeseries,  # noqa: F811 — overrides charts.py version
    plot_industry_returns_bar,
    plot_monthly_returns_heatmap,
    plot_rolling_metrics,  # noqa: F811 — overrides charts.py version
    plot_seasonal_box,
    plot_stats_heatmap,
    plot_turnover_scatter,
)
from analysis_v2.visualization.reports import (
    ExcelReporter,
    FactorTearSheet,
    HTMLReporter,
    generate_comparison_report,
    generate_full_report,
    generate_mining_report,
)

__all__ = [
    "ExcelReporter",
    # Reports
    "FactorTearSheet",
    "HTMLReporter",
    "MarkdownReportGenerator",
    "generate_comparison_report",
    "generate_full_report",
    "generate_mining_report",
    "plot_correlation_heatmap",
    "plot_cumulative_returns_comparison",
    "plot_drawdown_curve",
    "plot_equity_curve",
    # Backtest charts
    "plot_equity_curves_multi",
    "plot_factor_radar",
    "plot_group_returns",
    "plot_holdings_count",
    "plot_ic_decay",
    "plot_ic_distribution",
    # Factor charts
    "plot_ic_timeseries",
    "plot_metrics_comparison_bar",
    "plot_monthly_distribution",
    "plot_monthly_returns_bar",
    "plot_rolling_metrics",
]
