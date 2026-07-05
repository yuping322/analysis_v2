"""Strategy Registry — authoritative registry of all backtestable strategies.

Mirrors scripts/strategy_a/src/strategy_definitions.py exactly.
Exports ALL_STRATEGIES dict, helper functions, and group-level dicts.

Usage::

    from analysis_v2.ml.platform.components.strategy.strategy_registry import (
        ALL_STRATEGIES, get_weights, get_strategies_by_group
    )
    weights = get_weights("S4_Composite")
    baseline_strategies = get_strategies_by_group("baseline")
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from analysis_v2.ml.platform.components.strategy.config import StrategyMeta

from analysis_v2.ml.platform.components.strategy.production_strategies import (
    PRODUCTION_STRATEGIES,
)


# ── Baseline Strategies (old quality-factor strategies) ────────────────────

BASELINE_STRATEGIES: Dict[str, StrategyMeta] = {
    "S8_GrowthDefense": StrategyMeta(
        name="S8_GrowthDefense",
        display="增长防御",
        group="baseline",
        weights={"yoy_eps_q": 0.6, "defense_profitability": 0.4},
        description="YOY(60%) + DEF(40%) — 质量多因子推荐策略",
        factors_needed=["yoy_eps_q", "defense_profitability"],
    ),
    "S16_QualityGrowth": StrategyMeta(
        name="S16_QualityGrowth",
        display="品质增长",
        group="baseline",
        weights={"dim_quality": 0.6, "yoy_eps_q": 0.4},
        description="DimQuality(60%) + YOY(40%) — 备选策略",
        factors_needed=["dim_quality", "yoy_eps_q"],
    ),
    "S1_YoyOnly": StrategyMeta(
        name="S1_YoyOnly",
        display="纯成长",
        group="baseline",
        weights={"yoy_eps_q": 1.0},
        description="纯 yoy_eps_q (成长) — 单因子 baseline",
        factors_needed=["yoy_eps_q"],
    ),
    "S2_GrowthFlow": StrategyMeta(
        name="S2_GrowthFlow",
        display="成长+资金流",
        group="baseline",
        weights={"yoy_eps_q": 0.5, "flow_net_mom_20": 0.5},
        description="YOY(50%) + Flow(50%)",
        factors_needed=["yoy_eps_q", "flow_net_mom_20"],
    ),
    "S3_LiqOnly": StrategyMeta(
        name="S3_LiqOnly",
        display="纯流动性",
        group="baseline",
        weights={"liquidity_amihud": 1.0},
        description="纯 liquidity_amihud (非流动性溢价)",
        factors_needed=["liquidity_amihud"],
    ),
    "S4_DefOnly": StrategyMeta(
        name="S4_DefOnly",
        display="纯防御",
        group="baseline",
        weights={"defense_profitability": 1.0},
        description="纯 defense_profitability",
        factors_needed=["defense_profitability"],
    ),
    "S5_DimOnly": StrategyMeta(
        name="S5_DimOnly",
        display="纯质量",
        group="baseline",
        weights={"dim_quality": 1.0},
        description="纯 dim_quality",
        factors_needed=["dim_quality"],
    ),
    "S6_FlowOnly": StrategyMeta(
        name="S6_FlowOnly",
        display="纯资金流",
        group="baseline",
        weights={"flow_net_mom_20": 1.0},
        description="纯 flow_net_mom_20",
        factors_needed=["flow_net_mom_20"],
    ),
    "S12_StrategyA": StrategyMeta(
        name="S12_StrategyA",
        display="原策略A",
        group="baseline",
        weights={
            "defense_profitability": 0.40,
            "dim_quality": 0.30,
            "liquidity_amihud": 0.15,
            "flow_net_mom_20": 0.15,
        },
        description="原策略A四因子 (已弃用)",
        factors_needed=[
            "defense_profitability",
            "dim_quality",
            "liquidity_amihud",
            "flow_net_mom_20",
        ],
    ),
}

# ── New Factor Strategies ─────────────────────────────────────────────────

NEW_FACTOR_STRATEGIES: Dict[str, StrategyMeta] = {
    "S1_CorrCore": StrategyMeta(
        name="S1_CorrCore",
        display="价量稳定核心",
        group="new_factor",
        weights={"corr_c10_amt20": 1.0},
        description="价量稳定/成交额稳定 — 第一优先核心因子",
        factors_needed=["corr_c10_amt20"],
        holding_periods=["5d", "10d"],
    ),
    "S2_ValStable": StrategyMeta(
        name="S2_ValStable",
        display="价值稳定",
        group="new_factor",
        weights={"val_pb_amt_corr": 1.0},
        description="低PB + 成交额稳定 + 价量稳定 — 价值方向最强",
        factors_needed=["val_pb_amt_corr"],
        holding_periods=["5d", "10d"],
    ),
    "S3_XaRisk": StrategyMeta(
        name="S3_XaRisk",
        display="跨资产风险调制",
        group="new_factor",
        weights={"xa_qvix500_mom10_amt_corr": 1.0},
        description="跨资产风险状态 × 个股稳态动量 — 跨资产方向最强",
        factors_needed=["xa_qvix500_mom10_amt_corr"],
        holding_periods=["5d", "10d"],
    ),
    "S4_Composite": StrategyMeta(
        name="S4_Composite",
        display="综合多因子",
        group="new_factor",
        weights={
            "corr_c10_amt20": 0.40,
            "val_pb_amt_corr": 0.35,
            "xa_qvix500_mom10_amt_corr": 0.20,
            "llr_low_corr_amt": 0.05,
        },
        description="Corr(40%)+Val(35%)+Xa(20%)+LLR(5%) — 多因子组合",
        factors_needed=[
            "corr_c10_amt20",
            "val_pb_amt_corr",
            "xa_qvix500_mom10_amt_corr",
            "llr_low_corr_amt",
        ],
    ),
    "S5_Quick": StrategyMeta(
        name="S5_Quick",
        display="简配价量价值",
        group="new_factor",
        weights={
            "corr_c10_amt20": 0.50,
            "val_pb_corr_only": 0.50,
        },
        description="Corr(50%)+ValPbCorr(50%) — 极简双因子组合",
        factors_needed=["corr_c10_amt20", "val_pb_corr_only"],
        holding_periods=["5d", "10d"],
    ),
    "S6_Full": StrategyMeta(
        name="S6_Full",
        display="全因子综合",
        group="new_factor",
        weights={
            "corr_c10_amt20": 0.40,
            "val_pb_amt_corr": 0.30,
            "xa_qvix500_mom10_amt_corr": 0.20,
            "v34a_simple": 0.10,
        },
        description="Corr(40%)+Val(30%)+Xa(20%)+V34a(10%) — 含低位压缩卫星",
        factors_needed=[
            "corr_c10_amt20",
            "val_pb_amt_corr",
            "xa_qvix500_mom10_amt_corr",
            "v34a_simple",
        ],
    ),
}

# ── Single-Factor Strategies (new-factor decompositions) ───────────────────

SINGLE_FACTOR_STRATEGIES: Dict[str, StrategyMeta] = {
    "F1_CorrOnly": StrategyMeta(
        name="F1_CorrOnly",
        display="价量稳定 (纯corr)",
        group="single",
        weights={"corr_c10_only": 1.0},
        description="纯价量相关系数 — 极简 baseline",
        factors_needed=["corr_c10_only"],
        holding_periods=["5d", "10d"],
    ),
    "F2_CorrVol60": StrategyMeta(
        name="F2_CorrVol60",
        display="价量稳定 (含成交量稳定)",
        group="single",
        weights={"corr_c10_vol60": 1.0},
        description="价量不共振 + 中期成交量稳定",
        factors_needed=["corr_c10_vol60"],
        holding_periods=["5d", "10d"],
    ),
    "F3_ValPbCorr": StrategyMeta(
        name="F3_ValPbCorr",
        display="价值备选 (含价量稳定)",
        group="single",
        weights={"val_pb_corr_only": 1.0},
        description="低 PB + 价量稳定 — 简洁版价值因子",
        factors_needed=["val_pb_corr_only"],
        holding_periods=["5d", "10d"],
    ),
    "F4_LlrLow": StrategyMeta(
        name="F4_LlrLow",
        display="低位压缩观察",
        group="single",
        weights={"llr_low_corr_amt": 1.0},
        description="低位 + 价量稳定 + 成交额稳定",
        factors_needed=["llr_low_corr_amt"],
        holding_periods=["5d", "10d"],
    ),
    "F5_V34a": StrategyMeta(
        name="F5_V34a",
        display="低位压缩苏醒",
        group="single",
        weights={"v34a_simple": 1.0},
        description="低位窄幅价量背离小市值低换手",
        factors_needed=["v34a_simple"],
        holding_periods=["20d"],
    ),
}

# ── Combined Strategies (orthogonal alpha blending) ───────────────────────

COMBINED_STRATEGIES: Dict[str, StrategyMeta] = {
    "S7_Combo_S8_S3": StrategyMeta(
        name="S7_Combo_S8_S3",
        display="旧新正交组合",
        group="baseline",
        weights={
            "yoy_eps_q": 0.36,
            "defense_profitability": 0.24,
            "xa_qvix500_mom10_amt_corr": 0.40,
        },
        description="60% S8_GrowthDefense + 40% S3_XaRisk",
        factors_needed=[
            "yoy_eps_q",
            "defense_profitability",
            "xa_qvix500_mom10_amt_corr",
        ],
    ),
}

# ── Merged Registry ───────────────────────────────────────────────────────

ALL_STRATEGIES: Dict[str, StrategyMeta] = {}
ALL_STRATEGIES.update(BASELINE_STRATEGIES)
ALL_STRATEGIES.update(NEW_FACTOR_STRATEGIES)
ALL_STRATEGIES.update(SINGLE_FACTOR_STRATEGIES)
ALL_STRATEGIES.update(COMBINED_STRATEGIES)
ALL_STRATEGIES.update(PRODUCTION_STRATEGIES)
from analysis_v2.ml.platform.components.strategy.jq_strategies import JQ_STRATEGIES
ALL_STRATEGIES.update(JQ_STRATEGIES)
from analysis_v2.ml.platform.components.strategy.migrated_jq_strategies import MIGRATED_JQ_STRATEGIES
ALL_STRATEGIES.update(MIGRATED_JQ_STRATEGIES)



# ── Helper Functions ──────────────────────────────────────────────────────


def get_weights(name: str) -> Dict[str, float]:
    """Get factor weights for a strategy by name."""
    meta = ALL_STRATEGIES.get(name)
    if meta is None:
        raise KeyError(f"Unknown strategy: {name}")
    return dict(meta.weights)


def get_strategy_group(name: str) -> str:
    """Get the group label for a strategy."""
    meta = ALL_STRATEGIES.get(name)
    if meta is None:
        raise KeyError(f"Unknown strategy: {name}")
    return meta.group


def get_strategies_by_group(group: str) -> Dict[str, StrategyMeta]:
    """Get all strategies in a group."""
    return {k: v for k, v in ALL_STRATEGIES.items() if v.group == group}


def get_factor_names() -> List[str]:
    """Get sorted list of all unique factor names across all strategies."""
    factors: set[str] = set()
    for meta in ALL_STRATEGIES.values():
        factors.update(meta.factors_needed)
    return sorted(factors)


def get_strategy_names() -> List[str]:
    """Get sorted list of all strategy names."""
    return sorted(ALL_STRATEGIES.keys())


def get_strategy_display(name: str) -> str:
    """Get display name for a strategy."""
    meta = ALL_STRATEGIES.get(name)
    return meta.display if meta else name


__all__ = [
    "ALL_STRATEGIES",
    "BASELINE_STRATEGIES",
    "BT_PERIODS",
    "COMBINED_STRATEGIES",
    "PRODUCTION_STRATEGIES",
    "NEW_FACTOR_STRATEGIES",
    "SINGLE_FACTOR_STRATEGIES",
    "get_factor_names",
    "get_strategies_by_group",
    "get_strategy_display",
    "get_strategy_group",
    "get_strategy_names",
    "get_weights",
]


# ── Default Backtest Periods ────────────────────────────────────────────
# Matches scripts/strategy_a/lib/common.py::BT_PERIODS and
# scripts/strategy_b/run_compare.py::BT_PERIODS exactly.

BT_PERIODS: List[Tuple[str, str, str]] = [
    ("2024全年", "2024-01-01", "2024-12-31"),
    ("2025H1", "2025-01-01", "2025-06-30"),
    ("2025H2", "2025-07-01", "2025-12-31"),
    ("2026H1", "2026-01-01", "2026-06-30"),
]
