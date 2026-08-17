"""
analysis_v2.scoring.crowding — 策略拥挤度分析

检测多策略组合在权重集中度、风格暴露、相关性、波动率、流动性
五个维度的拥挤程度，提供三级警报和专项分析。
"""

from __future__ import annotations

from .alerts import (
    CrowdingAlertEngine,
    CrowdingAlertLevel,
    determine_escalation_action,
)
from .config import CrowdingConfig
from .dashboard import (
    CrowdingScore,
    compute_crowding_score,
    render_dashboard_ascii,
    render_dashboard_compact,
)
from .metrics import (
    CrowdingMetrics,
    compute_all_metrics,
    compute_correlation_inflation,
    compute_liquidity_crowding,
    compute_style_exposure_concentration,
    compute_volatility_expansion,
    compute_weight_concentration,
)
from .reporter import (
    CrowdingReport,
    generate_crowding_report,
    render_report_ascii,
)
from .smallcap import (
    SmallCapCrowdingReport,
    analyze_smallcap_crowding,
    compute_smallcap_lowvol_index,
)

__all__ = [
    "CrowdingAlertEngine",
    "CrowdingAlertLevel",
    "CrowdingConfig",
    "CrowdingMetrics",
    "CrowdingReport",
    "CrowdingScore",
    "SmallCapCrowdingReport",
    "analyze_smallcap_crowding",
    "compute_all_metrics",
    "compute_correlation_inflation",
    "compute_crowding_score",
    "compute_liquidity_crowding",
    "compute_smallcap_lowvol_index",
    "compute_style_exposure_concentration",
    "compute_volatility_expansion",
    "compute_weight_concentration",
    "determine_escalation_action",
    "generate_crowding_report",
    "render_dashboard_ascii",
    "render_dashboard_compact",
    "render_report_ascii",
]
