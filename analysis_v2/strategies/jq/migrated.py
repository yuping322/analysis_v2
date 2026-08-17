"""Migrated JQ strategies — promoted from abstract JQ_MAP to first-class platform strategies.

These three strategies were identified as the top performers from the JQ strategy library
(``/Users/fengzhi/Downloads/git/webcli/jqtest/strategies/``).

Unlike JQ_STRATEGIES in jq_strategies.py, which use abstract factor names mapped via JQ_MAP,
these entries use direct platform factor names (cached + computed) and work without any
mapping layer.

Strategies:
    1. JQ1_MoneyFlow   — Money Flow Dominant Csi1000 (资金流主导)
    2. JQ2_QualityValue — Quality Value Buffett Csi500 (质量价值巴菲特)
    3. JQ3_MultiAlpha   — V8 S2 Multi Alpha (多源Alpha)

Derived factors needed (computed from OHLCV):
    - computed_rev5       = -close.pct_change(5)       (5-day price reversal)
    - computed_davol      = volume / vol_ma20           (volume ratio)
    - meta_value          = -rank(pb_wide)              (value via PB inversion)
    - neg_amount_ratio    = -amount_ratio               (low turnover proxy)
"""

from __future__ import annotations

from analysis_v2.strategies.config import StrategyMeta

MIGRATED_JQ_STRATEGIES: dict[str, StrategyMeta] = {}


def _register(meta: StrategyMeta) -> None:
    MIGRATED_JQ_STRATEGIES[meta.name] = meta


# ═════════════════════════════════════════════════════════════════════════
# JQ1 — Money Flow Dominant Csi1000 (资金流主导)
# ═════════════════════════════════════════════════════════════════════════
# Source: money_flow_dominant_csi1000/strategy.py
#
# Original JQ 4-factor:
#   flow_20 (20d cumulative money flow)          W=0.30 — money_flow_20
#   reversal -5d (5-day price reversal)           W=0.25 — computed_rev5
#   davol 5/20 (vol_ma5/vol_ma20)                 W=0.25 — computed_davol
#   north_flow proxy (large order net inflow)     W=0.20 — raw_money_flow_large_net_inflow_lag0

_register(
    StrategyMeta(
        name="JQ1_MoneyFlow",
        display="资金流主导 (迁移JQ)",
        group="migrated_jq",
        weights={},
        rebalance_days=1,
        min_factors_required=1,
        standardize="rank_pct",
        directional_weights={
            "money_flow_20": 0.30,
            "computed_rev5": 0.25,
            "computed_davol": 0.25,
            "raw_money_flow_large_net_inflow_lag0": 0.20,
        },
        description=(
            "Migrated from JQ money_flow_dominant_csi1000. "
            "4因子: money_flow_20(30%) + rev5(25%) + davol(25%) + large_net_inflow(20%). "
            "Platform comparison: Sharpe 1.21, Ann 35.96%, DD -17.58%."
        ),
    )
)


# ═════════════════════════════════════════════════════════════════════════
# JQ2 — Quality Value Buffett Csi500 (质量价值巴菲特)
# ═════════════════════════════════════════════════════════════════════════
# Source: quality_value_buffett_csi500/strategy.py
#
# Original JQ: pure low-PE selection (CSI500, pick top-25 by PE ascending).
# Platform approximation: quality(40%) + value(30%) + profitability(30%)

_register(
    StrategyMeta(
        name="JQ2_QualityValue",
        display="质量价值巴菲特 (迁移JQ)",
        group="migrated_jq",
        weights={},
        rebalance_days=1,
        min_factors_required=1,
        standardize="rank_pct",
        directional_weights={
            "dim_quality": 0.40,
            "meta_value": 0.30,
            "defense_profitability": 0.30,
        },
        description=(
            "Migrated from JQ quality_value_buffett_csi500. "
            "Original pure low-PE; approximated as dim_quality(40%)+meta_value(30%)+defense(30%). "
            "Platform comparison: Sharpe 0.83, Ann 17.11%, DD -24.46%."
        ),
    )
)


# ═════════════════════════════════════════════════════════════════════════
# JQ3 — V8 S2 Multi Alpha (多源Alpha)
# ═════════════════════════════════════════════════════════════════════════
# Source: v8_s2_multi_alpha/strategy.py
#
# Original JQ 4-factor IC-weighted:
#   pb_inv (low PB, value proxy)                 W=0.30 — meta_value
#   turnover_reverse (low turnover)               W=0.25 — neg_amount_ratio
#   high_pct_52w (52-week high)                   W=0.25 — fifty_two_week_close_rank
#   net_inflow_20 (20d money flow)                W=0.20 — money_flow_20
#
# NOTE: The old JQ_MAP mapped v8_s2_multi_alpha's 'reversal' to computed_rev10,
#       but the JQ source uses 'turnover_reverse' (low turnover, not price reversal).
#       The correct mapping (used here) is neg_amount_ratio.

_register(
    StrategyMeta(
        name="JQ3_MultiAlpha",
        display="多源Alpha (迁移JQ)",
        group="migrated_jq",
        weights={},
        rebalance_days=1,
        min_factors_required=1,
        standardize="rank_pct",
        directional_weights={
            "meta_value": 0.30,
            "neg_amount_ratio": 0.25,
            "fifty_two_week_close_rank": 0.25,
            "money_flow_20": 0.20,
        },
        description=(
            "Migrated from JQ v8_s2_multi_alpha. "
            "4因子: meta_value(30%) + neg_amount_ratio(25%) + 52w_high(25%) + flow_20(20%). "
            "Platform comparison: Sharpe 0.81, Ann 20.34%, DD -20.90%."
        ),
    )
)


__all__ = ["MIGRATED_JQ_STRATEGIES"]
