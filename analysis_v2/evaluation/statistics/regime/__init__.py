"""
analysis_v2.evaluation.regime — 市场状态分析与策略适配评估

将市场分为牛市/熊市/震荡/高波动四种状态，评估策略在各状态下的表现。
"""

from __future__ import annotations

from .classifier import Regime, RegimeConfig, classify_regime, regime_series_to_labels

__all__ = [
    "Regime",
    "RegimeConfig",
    "classify_regime",
    "regime_series_to_labels",
]
