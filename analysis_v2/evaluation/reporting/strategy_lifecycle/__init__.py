"""
analysis_v2.evaluation.strategy_lifecycle — 策略生命周期管理

追踪策略从研究(Research)到验证(Verified)到生产(Production)
到实盘(Live)的全流程，分析漏斗瓶颈和滞留原因。
"""

from __future__ import annotations

from .config import LifecycleConfig, Stage
from .funnel import (
    FunnelReport,
    StageBreakdown,
    compute_funnel,
    find_bottleneck,
    render_funnel_ascii,
)
from .reporter import LifecycleReport, generate_lifecycle_report, render_report_ascii
from .tracker import (
    StrategyLifecycleEntry,
    StrategyLifecycleTracker,
    StrategyStatus,
)

__all__ = [
    "FunnelReport",
    "LifecycleConfig",
    "LifecycleReport",
    "Stage",
    "StageBreakdown",
    "StrategyLifecycleEntry",
    "StrategyLifecycleTracker",
    "StrategyStatus",
    "compute_funnel",
    "find_bottleneck",
    "generate_lifecycle_report",
    "render_funnel_ascii",
    "render_report_ascii",
]
