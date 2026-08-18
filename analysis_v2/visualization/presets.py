"""
Preset configurations for FactorVisualizer.generate_all().

Each preset defines which charts to generate, their order, and output settings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class PresetConfig:
    """Configuration for a single preset mode."""

    name: str
    description: str
    charts: list[dict[str, Any]]  # list of {name, func, kwargs, group}
    figsize: tuple = (10, 6)
    dpi: int = 150
    fmt: str = "png"
    include_html: bool = False
    parallel: bool = True


# =====================================================================
# Chart definitions: (name, function_ref, kwargs, group)
# =====================================================================
# function_ref is a string like "factor_ic.plot_ic_timeseries"
# that core.py resolves to the actual function

# Quick preset: 4 core charts for fast overview
QUICK_CHARTS = [
    {
        "name": "ic_timeseries",
        "func": "factor_ic.plot_ic_timeseries",
        "kwargs": {},
        "group": "IC分析",
    },
    {
        "name": "equity_curve",
        "func": "backtest.plot_equity_curve",
        "kwargs": {},
        "group": "回测表现",
    },
    {
        "name": "quantile_returns",
        "func": "backtest.plot_quantile_returns",
        "kwargs": {},
        "group": "分组收益",
    },
    {
        "name": "ic_decay",
        "func": "factor_ic.plot_ic_decay",
        "kwargs": {},
        "group": "IC分析",
    },
]

# Full preset: 12 charts for comprehensive analysis
FULL_CHARTS = [*QUICK_CHARTS, {"name": "ic_distribution", "func": "factor_ic.plot_ic_distribution", "kwargs": {}, "group": "IC分析"}, {"name": "ic_heatmap", "func": "factor_ic.plot_ic_heatmap", "kwargs": {}, "group": "IC分析"}, {"name": "factor_radar", "func": "comparison.plot_factor_radar_multi", "kwargs": {"top_n": 5}, "group": "因子对比"}, {"name": "correlation_heatmap", "func": "comparison.plot_correlation_heatmap", "kwargs": {}, "group": "因子对比"}, {"name": "metrics_comparison", "func": "comparison.plot_metrics_comparison", "kwargs": {}, "group": "因子对比"}, {"name": "drawdown", "func": "backtest.plot_drawdown", "kwargs": {}, "group": "回测表现"}, {"name": "monthly_returns", "func": "backtest.plot_monthly_returns", "kwargs": {}, "group": "回测表现"}, {"name": "rolling_metrics", "func": "backtest.plot_rolling_metrics", "kwargs": {}, "group": "回测表现"}]

# Email preset: 6 charts for weekly email reports
EMAIL_CHARTS = [
    {
        "name": "score_bar",
        "func": "research.plot_score_bar",
        "kwargs": {},
        "group": "因子评分",
    },
    {
        "name": "grade_pie",
        "func": "research.plot_grade_pie",
        "kwargs": {},
        "group": "因子分布",
    },
    {
        "name": "grade_summary",
        "func": "research.plot_grade_summary",
        "kwargs": {},
        "group": "因子分布",
    },
    {
        "name": "factor_radar",
        "func": "comparison.plot_factor_radar_multi",
        "kwargs": {"top_n": 5},
        "group": "多维对比",
    },
    {
        "name": "metrics_comparison",
        "func": "comparison.plot_metrics_comparison",
        "kwargs": {},
        "group": "指标对比",
    },
    {
        "name": "ic_timeseries",
        "func": "factor_ic.plot_ic_timeseries",
        "kwargs": {},
        "group": "IC分析",
    },
]

# Dashboard preset: all charts + HTML report
DASHBOARD_CHARTS = [*FULL_CHARTS, {"name": "strategy_nav", "func": "strategy.plot_strategy_nav", "kwargs": {}, "group": "策略对比"}, {"name": "strategy_comparison", "func": "strategy.plot_strategy_comparison", "kwargs": {}, "group": "策略对比"}, {"name": "strategy_matrix", "func": "strategy.plot_strategy_matrix", "kwargs": {}, "group": "策略评估"}, {"name": "sharpe_comparison", "func": "research.plot_sharpe_comparison", "kwargs": {}, "group": "研究报告"}, {"name": "ref_vs_actual", "func": "research.plot_ref_vs_actual", "kwargs": {}, "group": "研究报告"}, {"name": "market_sentiment", "func": "strategy.plot_market_sentiment", "kwargs": {}, "group": "市场情绪"}]

# Strategy preset: focused on strategy analysis
STRATEGY_CHARTS = [
    {
        "name": "strategy_nav",
        "func": "strategy.plot_strategy_nav",
        "kwargs": {},
        "group": "净值对比",
    },
    {
        "name": "strategy_comparison",
        "func": "strategy.plot_strategy_comparison",
        "kwargs": {},
        "group": "数据验证",
    },
    {
        "name": "strategy_metrics",
        "func": "strategy.plot_strategy_metrics",
        "kwargs": {},
        "group": "指标对比",
    },
    {
        "name": "correlation_bar",
        "func": "strategy.plot_correlation_bar",
        "kwargs": {},
        "group": "相关性",
    },
    {
        "name": "strategy_matrix",
        "func": "strategy.plot_strategy_matrix",
        "kwargs": {},
        "group": "分类评估",
    },
    {
        "name": "summary_heatmap",
        "func": "strategy.plot_summary_heatmap",
        "kwargs": {},
        "group": "综合对比",
    },
    {
        "name": "market_sentiment",
        "func": "strategy.plot_market_sentiment",
        "kwargs": {},
        "group": "市场情绪",
    },
]


# =====================================================================
# Preset registry
# =====================================================================

PRESETS: dict[str, PresetConfig] = {
    "quick": PresetConfig(
        name="quick",
        description="快速概览: 4张核心图 (IC时序、权益曲线、分组收益、IC衰减)",
        charts=QUICK_CHARTS,
        figsize=(10, 6),
        dpi=150,
    ),
    "full": PresetConfig(
        name="full",
        description="完整分析: 12张全量图 (IC分析×4 + 因子对比×3 + 回测表现×4 + 分组收益)",
        charts=FULL_CHARTS,
        figsize=(12, 7),
        dpi=150,
    ),
    "email": PresetConfig(
        name="email",
        description="邮件报告: 6张图 (评分条形、饼图、雷达、指标对比、IC时序)",
        charts=EMAIL_CHARTS,
        figsize=(8, 5),
        dpi=120,
        include_html=True,
    ),
    "dashboard": PresetConfig(
        name="dashboard",
        description="综合看板: 全量图 + HTML + 策略对比 + 市场情绪 (24张)",
        charts=DASHBOARD_CHARTS,
        figsize=(14, 8),
        dpi=180,
        include_html=True,
    ),
    "strategy": PresetConfig(
        name="strategy",
        description="策略分析: 7张图 (净值对比、数据验证、指标、相关性、分类矩阵、热力图、情绪)",
        charts=STRATEGY_CHARTS,
        figsize=(12, 7),
        dpi=150,
        include_html=True,
    ),
}


def get_preset(name: str) -> PresetConfig:
    """Get a preset config by name. Raises KeyError if not found."""
    if name not in PRESETS:
        available = ", ".join(PRESETS.keys())
        raise KeyError(f"Unknown preset '{name}'. Available: {available}")
    return PRESETS[name]


def list_presets() -> list[dict[str, str]]:
    """List all available presets with descriptions."""
    return [{"name": p.name, "description": p.description} for p in PRESETS.values()]


def get_charts_for_preset(name: str) -> list[dict]:
    """Get the chart list for a preset."""
    return get_preset(name).charts


def get_groups_for_preset(name: str) -> list[str]:
    """Get unique chart groups for a preset, preserving order."""
    seen = set()
    groups = []
    for c in get_preset(name).charts:
        g = c.get("group", "其他")
        if g not in seen:
            seen.add(g)
            groups.append(g)
    return groups
