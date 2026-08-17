"""Chart functions — consolidated namespace.

Re-exports from submodules (factor_ic, comparison, research, utils).
Legacy matplotlib functions from the original charts.py are loaded
via importlib (the charts/ directory shadows charts.py in Python's
import resolution).
"""

from __future__ import annotations

# ------------------------------------------------------------------
# Legacy matplotlib functions — loaded from the renamed _mpl_backend.py
# (originally charts.py, but the charts/ package shadows that name).
# ------------------------------------------------------------------
import importlib.util
import os

from analysis_v2.visualization.charts.backtest import (
    plot_rolling_returns,
)
from analysis_v2.visualization.charts.comparison import (
    plot_correlation_heatmap,
    plot_drawdown_comparison,
    plot_factor_radar,
    plot_factor_radar_multi,
    plot_holdings_count,
    plot_industry_returns,
    plot_method_metrics_comparison,
    plot_metrics_comparison,
    plot_monthly_distribution,
    plot_seasonal_box,
    plot_turnover_comparison,
)
from analysis_v2.visualization.charts.factor_ic import (
    plot_ic_autocorrelation,
    plot_ic_cumulative,
    plot_ic_decay,
    plot_ic_distribution,
    plot_ic_heatmap,
    plot_ic_qq,
    plot_ic_stats_heatmap,
    plot_ic_timeseries,
    plot_rolling_ic_stability,
)
from analysis_v2.visualization.charts.research import (
    plot_category_cards,
    plot_category_pie,
    plot_grade_pie,
    plot_grade_summary,
    plot_ref_vs_actual,
    plot_score_bar,
    plot_sharpe_comparison,
    plot_strategy_status,
)
from analysis_v2.visualization.charts.strategy import (
    plot_correlation_bar,
    plot_market_sentiment,
    plot_strategy_comparison,
    plot_strategy_matrix,
    plot_strategy_metrics,
    plot_strategy_nav,
    plot_summary_heatmap,
)
from analysis_v2.visualization.charts.trade import (
    plot_duration_vs_pnl,
    plot_exit_reason_pie,
    plot_returns_distribution,
    plot_trade_pnl_distribution,
)
from analysis_v2.visualization.charts.utils import (
    apply_plotly_layout,
    empty_figure,
    setup_cjk_font,
    style_chart_axis,
)

_legacy_path = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "_mpl_backend.py"
)
if os.path.isfile(_legacy_path):
    _spec = importlib.util.spec_from_file_location("_legacy_charts_mod", _legacy_path)
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)

    _LEGACY_NAMES = [
        "plot_group_returns",
        "plot_equity_curves_multi",
        "plot_cumulative_returns_comparison",
        "plot_drawdown_curve",
        "plot_monthly_returns_bar",
        "plot_metrics_comparison_bar",
        "plot_equity_curve",
        "plot_rolling_metrics",
        "plot_holdings_count",
        "plot_monthly_distribution",
    ]
    for _name in _LEGACY_NAMES:
        if hasattr(_mod, _name):
            globals()[_name] = getattr(_mod, _name)

__all__ = [
    k
    for k in globals()
    if k.startswith("plot_")
    or k.startswith("apply_")
    or k.startswith("empty_")
    or k.startswith("setup_")
    or k.startswith("style_")
]
