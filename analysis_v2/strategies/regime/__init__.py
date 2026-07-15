"""Regime-family strategies (S1-S4), migrated from the repo-root ``strategies/``
package into the single strategy registry (ADR-0004).

These implement ``analysis_v2.strategies.protocol.Strategy`` directly (custom
signal-construction logic, not a static factor-weight composite) and are
backtested via ``analysis_v2.backtesting.run_strategy_backtest``.
"""

from __future__ import annotations

from analysis_v2.strategies.config import StrategyMeta, WeightComposeSpec
from analysis_v2.strategies.regime.s1_regime_conditional import (
    REGIME_FACTORS,
    RegimeConditionalStrategy,
)
from analysis_v2.strategies.regime.s2_dynamic_weights import (
    DYNAMIC_WEIGHT_FACTORS,
    DynamicWeightsStrategy,
)
from analysis_v2.strategies.regime.s3_fscore_quality import (
    FSCORE_FACTORS,
    FscoreQualityStrategy,
)
from analysis_v2.strategies.regime.s4_low_vol_defensive import (
    DEFENSIVE_FACTORS,
    LowVolDefensiveStrategy,
)

_ALL_REGIME_FACTORS = sorted({f for facs in REGIME_FACTORS.values() for f in facs})

REGIME_STRATEGIES: dict[str, StrategyMeta] = {
    "S1_RegimeConditional": StrategyMeta(
        name="S1_RegimeConditional",
        display="市场状态依赖因子选择",
        group="regime",
        weights={},
        factors_needed=_ALL_REGIME_FACTORS,
        description="按市场状态（bull/bear/sideways/high_vol）切换因子组合 + regime 控仓",
        strategy_class="analysis_v2.strategies.regime.s1_regime_conditional.RegimeConditionalStrategy",
        tags=["regime", "conditional", "factor-selection"],
    ),
    "S2_DynamicWeights": StrategyMeta(
        name="S2_DynamicWeights",
        display="动态因子权重 (AlphaForge)",
        group="regime",
        weights={},
        factors_needed=list(DYNAMIC_WEIGHT_FACTORS),
        description="因子权重正比于滚动 60 日 IR，好因子权重大/差因子权重小",
        strategy_class="analysis_v2.strategies.regime.s2_dynamic_weights.DynamicWeightsStrategy",
        tags=["regime", "dynamic-weight", "ic-ir"],
    ),
    "S3_FscoreQuality": StrategyMeta(
        name="S3_FscoreQuality",
        display="F-Score 质量价值合成",
        group="regime",
        weights={},
        # ── P0 declarative shell (I5 + I7 v2) ──
        directional_weights={
            "f_score": +1.0,
            "accrual": -1.0,
            "gross_profitability": +1.0,
            "grossprofit": +1.0,
            "debt_to_equity_ratio": -1.0,
            "current_ratio": +1.0,
        },
        standardize="zscore",
        top_k=30,
        rebalance_days=5,
        min_factors_required=1,
        weight_compose=WeightComposeSpec(op="equal"),
        factors_needed=list(FSCORE_FACTORS),
        description="F-Score + 质量 + 价值因子等权 z-score 合成",
        strategy_class="analysis_v2.strategies.regime.s3_fscore_quality.FscoreQualityStrategy",
        tags=["regime", "fscore", "quality", "value"],
    ),
    "S4_LowVolDefensive": StrategyMeta(
        name="S4_LowVolDefensive",
        display="低波防御",
        group="regime",
        weights={},
        factors_needed=list(DEFENSIVE_FACTORS),
        description="低波/反转/动量跨家族防御，熊市/高波动 regime 减仓",
        strategy_class="analysis_v2.strategies.regime.s4_low_vol_defensive.LowVolDefensiveStrategy",
        tags=["regime", "defensive", "low-vol"],
    ),
}

__all__ = ["REGIME_STRATEGIES"]
