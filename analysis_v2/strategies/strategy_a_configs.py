"""Strategy A — baseline factor weights (data only, no backtesting dependency).

This module defines STRATEGY_A_CONFIGS as a lightweight dict, safe to import
without triggering circular dependencies.  The backtesting-related classes
(StrategyA_Base, StrategyA classes) remain in
analysis_v2.ml.platform.components.strategy.strategy_a.
"""

STRATEGY_A_CONFIGS: dict[str, dict] = {
    "S8_GrowthDefense": {
        "weights": {"yoy_eps_q": 0.6, "defense_profitability": 0.4},
        "description": "Growth + Defense: yoy_eps_q 60% + defense_profitability 40%",
        "tags": ["growth", "defense", "strategy-a"],
    },
    "S16_QualityGrowth": {
        "weights": {"dim_quality": 0.6, "yoy_eps_q": 0.4},
        "description": "Quality + Growth: dim_quality 60% + yoy_eps_q 40%",
        "tags": ["quality", "growth", "strategy-a"],
    },
    "S1_YoyOnly": {
        "weights": {"yoy_eps_q": 1.0},
        "description": "Pure yoy_eps_q (growth)",
        "tags": ["growth", "strategy-a"],
    },
    "S2_GrowthFlow": {
        "weights": {"yoy_eps_q": 0.5, "flow_net_mom_20": 0.5},
        "description": "Growth + Fund Flow: yoy_eps_q 50% + flow_net_mom_20 50%",
        "tags": ["growth", "flow", "strategy-a"],
    },
    "S3_LiqOnly": {
        "weights": {"liquidity_amihud": 1.0},
        "description": "Pure liquidity_amihud (illiquidity premium)",
        "tags": ["liquidity", "strategy-a"],
    },
    "S4_DefOnly": {
        "weights": {"defense_profitability": 1.0},
        "description": "Pure defense_profitability (price momentum defense)",
        "tags": ["defense", "strategy-a"],
    },
    "S5_DimOnly": {
        "weights": {"dim_quality": 1.0},
        "description": "Pure dim_quality (quality composite)",
        "tags": ["quality", "strategy-a"],
    },
    "S6_FlowOnly": {
        "weights": {"flow_net_mom_20": 1.0},
        "description": "Pure flow_net_mom_20 (fund flow momentum)",
        "tags": ["flow", "strategy-a"],
    },
    "S12_StrategyA": {
        "weights": {
            "defense_profitability": 0.40,
            "dim_quality": 0.30,
            "liquidity_amihud": 0.15,
            "flow_net_mom_20": 0.15,
        },
        "description": "Strategy A official: defense 40% + quality 30% + liq 15% + flow 15%",
        "tags": ["strategy-a", "composite", "official"],
    },
}

__all__ = ["STRATEGY_A_CONFIGS"]
