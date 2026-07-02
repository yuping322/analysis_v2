"""
analysis_v2.evaluation.regime — 市场状态分析与策略适配评估

将市场分为牛市/熊市/震荡/高波动四种状态，评估策略在各状态下的表现，
识别全天候策略和极端依赖策略。
"""

from __future__ import annotations

from .all_weather import (
    identify_all_weather_strategies,
    identify_extreme_dependent,
)
from .classifier import Regime, RegimeConfig, classify_regime, regime_series_to_labels
from .config import RegimeAnalysisConfig
from .heatmap import (
    RegimeHeatmap,
    StrategyRegimeScore,
    compute_regime_heatmap,
    render_heatmap_ascii,
)

__all__ = [
    "Regime",
    "RegimeConfig",
    "RegimeAnalysisConfig",
    "RegimeHeatmap",
    "StrategyRegimeScore",
    "classify_regime",
    "regime_series_to_labels",
    "compute_regime_heatmap",
    "render_heatmap_ascii",
    "identify_all_weather_strategies",
    "identify_extreme_dependent",
]
