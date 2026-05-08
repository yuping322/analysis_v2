"""Factor visualization and reporting module.

Includes charts, tear sheets, and markdown report generation (formerly reporting/).
"""
from __future__ import annotations

from analysis_v2.visualization.charts import (
    plot_correlation_heatmap,
    plot_equity_curve,
    plot_factor_radar,
    plot_group_returns,
    plot_ic_decay,
    plot_ic_distribution,
    plot_ic_timeseries,
    plot_rolling_metrics,
)
from analysis_v2.visualization.reports import (
    FactorTearSheet,
    generate_comparison_report,
    generate_full_report,
    generate_mining_report,
)
from analysis_v2.visualization.markdown_report import MarkdownReportGenerator

__all__ = [
    "plot_ic_timeseries",
    "plot_ic_decay",
    "plot_group_returns",
    "plot_correlation_heatmap",
    "plot_factor_radar",
    "plot_equity_curve",
    "plot_rolling_metrics",
    "plot_ic_distribution",
    "FactorTearSheet",
    "generate_mining_report",
    "generate_comparison_report",
    "generate_full_report",
    "MarkdownReportGenerator",
]
