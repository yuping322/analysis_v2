"""
RegimeAnalysisConfig — Regime 分析整体配置
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .classifier import Regime, RegimeConfig


@dataclass
class RegimeAnalysisConfig:
    regime_config: RegimeConfig = field(default_factory=RegimeConfig)
    min_obs_per_regime: int = 20
    top_k_for_portfolio: int = 5
    strategy_type_hints: dict[str, str] = field(default_factory=dict)
