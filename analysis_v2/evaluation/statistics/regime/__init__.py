"""
analysis_v2.evaluation.regime — 市场状态分析与策略适配评估

将市场分为牛市/熊市/震荡/高波动四种状态，评估策略在各状态下的表现。
"""

from __future__ import annotations

# classifier 2026-08-15 下沉到 `indicators/regime.py`（零依赖纯计算，
# factors/strategies/evaluation 三层都在消费）。此处保持本包公开 API 不变。
from analysis_v2.indicators.regime import (
    Regime,
    RegimeConfig,
    classify_regime,
    regime_series_to_labels,
)

__all__ = [
    "Regime",
    "RegimeConfig",
    "classify_regime",
    "regime_series_to_labels",
]
