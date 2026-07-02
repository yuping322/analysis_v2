"""Factor visualization and reporting module.

Charts: IC analysis, backtest reports, strategy comparison, research reports
Reports: FactorTearSheet, HTMLReporter, ExcelReporter, MarkdownReportGenerator
Tools: FactorVisualizer (unified entry point), presets, HTML reports
"""

from __future__ import annotations

# =====================================================================
# Theme constants
# =====================================================================
from analysis_v2.visualization.theme import (
    BOX_FILL_COLOR,
    BOX_LINE_COLOR,
    COLOR_BENCHMARK,
    COLOR_LOSS,
    COLOR_MEAN_LINE,
    COLOR_NEUTRAL,
    COLOR_PROFIT,
    COLOR_PROFIT_LIGHT,
    FONT_AXIS_TITLE_SIZE,
    FONT_FAMILY,
    FONT_LEGEND_SIZE,
    FONT_SUBTITLE_SIZE,
    FONT_TICK_SIZE,
    FONT_TITLE_SIZE,
    HEATMAP_COLORSCALE,
    MARGIN,
    ROW_CONTENT_PX,
    ROW_GAP_PX,
    TEMPLATE,
)

# =====================================================================
# Chart functions (new charts/ subpackage + legacy charts.py)
# =====================================================================
from analysis_v2.visualization.charts import (
    # --- Utils ---
    apply_plotly_layout,
    empty_figure,
    setup_cjk_font,
    style_chart_axis,
    # --- IC analysis (factor_ic) ---
    plot_ic_autocorrelation,
    plot_ic_cumulative,
    plot_ic_decay,
    plot_ic_distribution,
    plot_ic_heatmap,
    plot_ic_qq,
    plot_ic_stats_heatmap,
    plot_ic_timeseries,
    plot_rolling_ic_stability,
    # --- Comparison ---
    plot_correlation_heatmap,
    plot_factor_radar,
    plot_factor_radar_multi,
    plot_holdings_count,
    plot_industry_returns,
    plot_metrics_comparison,
    plot_monthly_distribution,
    plot_seasonal_box,
    # --- Research ---
    plot_category_cards,
    plot_category_pie,
    plot_grade_pie,
    plot_grade_summary,
    plot_ref_vs_actual,
    plot_score_bar,
    plot_sharpe_comparison,
    plot_strategy_status,
    # --- Strategy summary ---
    plot_summary_heatmap,
    # --- Trade analysis (new) ---
    plot_duration_vs_pnl,
    plot_exit_reason_pie,
    plot_returns_distribution,
    plot_trade_pnl_distribution,
    # --- Comparison overlays (new) ---
    plot_turnover_comparison,
    plot_drawdown_comparison,
    plot_method_metrics_comparison,
    # --- Rolling returns (new) ---
    plot_rolling_returns,
    # --- Legacy matplotlib (from original charts.py) ---
    plot_cumulative_returns_comparison,
    plot_drawdown_curve,
    plot_equity_curve,
    plot_equity_curves_multi,
    plot_group_returns,
    plot_metrics_comparison_bar,
    plot_monthly_returns_bar,
    plot_rolling_metrics,
)

# =====================================================================
# Legacy plotly charts (plotly_charts.py)
# Intentionally imported second so these override any duplicates
# from charts.py / charts subpackage (matching pre-migration behaviour).
# =====================================================================
from analysis_v2.visualization.plotly_charts import (  # noqa: F811
    make_single_col_layout,
    plot_correlation_matrix,
    plot_cumulative_returns,
    plot_daily_returns,
    plot_equity_drawdown,
    plot_ic_monthly_heatmap,
    plot_industry_returns_bar,
    plot_monthly_returns_heatmap,
    plot_pnl_distribution,
    plot_quantile_returns_bar,
    plot_regime_ic_bar,
    plot_rolling_sharpe,
    plot_spread_timeseries,
    plot_stats_heatmap,
    plot_turnover_scatter,
)

# =====================================================================
# Reports
# =====================================================================
from analysis_v2.visualization.reports import (
    ExcelReporter,
    FactorTearSheet,
    HTMLReporter,
    generate_comparison_report,
    generate_full_report,
    generate_mining_report,
)
from analysis_v2.visualization.markdown_report import MarkdownReportGenerator

# =====================================================================
# New modules
# =====================================================================
from analysis_v2.visualization.core import (
    AnalysisData,
    BacktestResult,
    FactorMetrics,
    FactorVisualizer,
)
from analysis_v2.visualization.html_report import HTMLReport
from analysis_v2.visualization.presets import (
    PresetConfig,
    get_charts_for_preset,
    get_groups_for_preset,
    get_preset,
    list_presets,
)

# =====================================================================
# Public API
# =====================================================================
__all__ = [
    # Theme
    "BOX_FILL_COLOR",
    "BOX_LINE_COLOR",
    "COLOR_BENCHMARK",
    "COLOR_LOSS",
    "COLOR_MEAN_LINE",
    "COLOR_NEUTRAL",
    "COLOR_PROFIT",
    "COLOR_PROFIT_LIGHT",
    "FONT_AXIS_TITLE_SIZE",
    "FONT_FAMILY",
    "FONT_LEGEND_SIZE",
    "FONT_SUBTITLE_SIZE",
    "FONT_TICK_SIZE",
    "FONT_TITLE_SIZE",
    "HEATMAP_COLORSCALE",
    "MARGIN",
    "ROW_CONTENT_PX",
    "ROW_GAP_PX",
    "TEMPLATE",
    # Utils
    "apply_plotly_layout",
    "empty_figure",
    "setup_cjk_font",
    "style_chart_axis",
    # Chart functions
    "make_single_col_layout",
    "plot_category_cards",
    "plot_category_pie",
    "plot_correlation_heatmap",
    "plot_correlation_matrix",
    "plot_cumulative_returns",
    "plot_cumulative_returns_comparison",
    "plot_daily_returns",
    "plot_drawdown_comparison",
    "plot_drawdown_curve",
    "plot_duration_vs_pnl",
    "plot_equity_curve",
    "plot_equity_curves_multi",
    "plot_equity_drawdown",
    "plot_exit_reason_pie",
    "plot_factor_radar",
    "plot_factor_radar_multi",
    "plot_grade_pie",
    "plot_grade_summary",
    "plot_group_returns",
    "plot_holdings_count",
    "plot_ic_autocorrelation",
    "plot_ic_cumulative",
    "plot_ic_decay",
    "plot_ic_distribution",
    "plot_ic_heatmap",
    "plot_ic_monthly_heatmap",
    "plot_ic_qq",
    "plot_ic_stats_heatmap",
    "plot_ic_timeseries",
    "plot_industry_returns",
    "plot_industry_returns_bar",
    "plot_method_metrics_comparison",
    "plot_metrics_comparison",
    "plot_metrics_comparison_bar",
    "plot_monthly_distribution",
    "plot_monthly_returns_bar",
    "plot_monthly_returns_heatmap",
    "plot_pnl_distribution",
    "plot_quantile_returns_bar",
    "plot_ref_vs_actual",
    "plot_regime_ic_bar",
    "plot_returns_distribution",
    "plot_rolling_ic_stability",
    "plot_rolling_metrics",
    "plot_rolling_returns",
    "plot_rolling_sharpe",
    "plot_score_bar",
    "plot_seasonal_box",
    "plot_sharpe_comparison",
    "plot_spread_timeseries",
    "plot_stats_heatmap",
    "plot_strategy_status",
    "plot_summary_heatmap",
    "plot_turnover_comparison",
    "plot_turnover_scatter",
    "plot_trade_pnl_distribution",
    # Reports
    "ExcelReporter",
    "FactorTearSheet",
    "HTMLReporter",
    "MarkdownReportGenerator",
    "generate_comparison_report",
    "generate_full_report",
    "generate_mining_report",
    # Core
    "AnalysisData",
    "BacktestResult",
    "FactorMetrics",
    "FactorVisualizer",
    # Presets
    "PresetConfig",
    "get_charts_for_preset",
    "get_groups_for_preset",
    "get_preset",
    "list_presets",
    # HTML
    "HTMLReport",
]
