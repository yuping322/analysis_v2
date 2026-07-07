"""Strategy Registry — authoritative registry of all backtestable strategies.

Exports ALL_STRATEGIES dict, helper functions, and group-level dicts.

Usage::

    from analysis_v2.strategies.registry import (
        ALL_STRATEGIES, get_weights, get_strategies_by_group
    )
    weights = get_weights("S4_Composite")
    baseline_strategies = get_strategies_by_group("baseline")
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from analysis_v2.strategies.config import StrategyMeta
from analysis_v2.strategies.production import PRODUCTION_STRATEGIES
from analysis_v2.strategies.strategy_a_configs import STRATEGY_A_CONFIGS
from analysis_v2.strategies.legacy import LEGACY_STRATEGIES


# ── Baseline Strategies ────────────────────────────────────────────────

_BASELINE_DISPLAY_NAMES: Dict[str, str] = {
    "S8_GrowthDefense": "增长防御",
    "S16_QualityGrowth": "品质增长",
    "S1_YoyOnly": "纯成长",
    "S2_GrowthFlow": "成长+资金流",
    "S3_LiqOnly": "纯流动性",
    "S4_DefOnly": "纯防御",
    "S5_DimOnly": "纯质量",
    "S6_FlowOnly": "纯资金流",
    "S12_StrategyA": "原策略A",
}

_BASELINE_EXTRA_DESCRIPTIONS: Dict[str, str] = {
    "S8_GrowthDefense": "YOY(60%) + DEF(40%) — 质量多因子推荐策略",
    "S16_QualityGrowth": "DimQuality(60%) + YOY(40%) — 备选策略",
    "S1_YoyOnly": "纯 yoy_eps_q (成长) — 单因子 baseline",
    "S2_GrowthFlow": "YOY(50%) + Flow(50%)",
    "S3_LiqOnly": "纯 liquidity_amihud (非流动性溢价)",
    "S4_DefOnly": "纯 defense_profitability",
    "S5_DimOnly": "纯 dim_quality",
    "S6_FlowOnly": "纯 flow_net_mom_20",
    "S12_StrategyA": "原策略A四因子 (已弃用)",
}


def _build_baseline_strategies() -> Dict[str, StrategyMeta]:
    result: Dict[str, StrategyMeta] = {}
    for name, cfg in STRATEGY_A_CONFIGS.items():
        result[name] = StrategyMeta(
            name=name,
            display=_BASELINE_DISPLAY_NAMES.get(name, name),
            group="baseline",
            weights=dict(cfg["weights"]),
            description=_BASELINE_EXTRA_DESCRIPTIONS.get(name, cfg.get("description", "")),
            factors_needed=sorted(cfg["weights"].keys()),
        )
    return result


BASELINE_STRATEGIES: Dict[str, StrategyMeta] = _build_baseline_strategies()

# ── New Factor Strategies ──────────────────────────────────────────────

NEW_FACTOR_STRATEGIES: Dict[str, StrategyMeta] = {
    "S1_CorrCore": StrategyMeta(
        name="S1_CorrCore", display="价量稳定核心", group="new_factor",
        weights={"corr_c10_amt20": 1.0},
        description="价量稳定/成交额稳定 — 第一优先核心因子",
        factors_needed=["corr_c10_amt20"], holding_periods=["5d", "10d"],
    ),
    "S2_ValStable": StrategyMeta(
        name="S2_ValStable", display="价值稳定", group="new_factor",
        weights={"val_pb_amt_corr": 1.0},
        description="低PB + 成交额稳定 + 价量稳定 — 价值方向最强",
        factors_needed=["val_pb_amt_corr"], holding_periods=["5d", "10d"],
    ),
    "S3_XaRisk": StrategyMeta(
        name="S3_XaRisk", display="跨资产风险调制", group="new_factor",
        weights={"xa_qvix500_mom10_amt_corr": 1.0},
        description="跨资产风险状态 × 个股稳态动量 — 跨资产方向最强",
        factors_needed=["xa_qvix500_mom10_amt_corr"], holding_periods=["5d", "10d"],
    ),
    "S4_Composite": StrategyMeta(
        name="S4_Composite", display="综合多因子", group="new_factor",
        weights={
            "corr_c10_amt20": 0.40, "val_pb_amt_corr": 0.35,
            "xa_qvix500_mom10_amt_corr": 0.20, "llr_low_corr_amt": 0.05,
        },
        description="Corr(40%)+Val(35%)+Xa(20%)+LLR(5%) — 多因子组合",
    ),
    "S5_Quick": StrategyMeta(
        name="S5_Quick", display="简配价量价值", group="new_factor",
        weights={"corr_c10_amt20": 0.50, "val_pb_corr_only": 0.50},
        description="Corr(50%)+ValPbCorr(50%) — 极简双因子组合",
        factors_needed=["corr_c10_amt20", "val_pb_corr_only"], holding_periods=["5d", "10d"],
    ),
    "S6_Full": StrategyMeta(
        name="S6_Full", display="全因子综合", group="new_factor",
        weights={
            "corr_c10_amt20": 0.40, "val_pb_amt_corr": 0.30,
            "xa_qvix500_mom10_amt_corr": 0.20, "v34a_simple": 0.10,
        },
        description="Corr(40%)+Val(30%)+Xa(20%)+V34a(10%) — 含低位压缩卫星",
    ),
}

# ── Single-Factor Strategies ───────────────────────────────────────────

SINGLE_FACTOR_STRATEGIES: Dict[str, StrategyMeta] = {
    "F1_CorrOnly": StrategyMeta(
        name="F1_CorrOnly", display="价量稳定 (纯corr)", group="single",
        weights={"corr_c10_only": 1.0},
        description="纯价量相关系数 — 极简 baseline",
        factors_needed=["corr_c10_only"], holding_periods=["5d", "10d"],
    ),
    "F2_CorrVol60": StrategyMeta(
        name="F2_CorrVol60", display="价量稳定 (含成交量稳定)", group="single",
        weights={"corr_c10_vol60": 1.0},
        description="价量不共振 + 中期成交量稳定",
        factors_needed=["corr_c10_vol60"], holding_periods=["5d", "10d"],
    ),
    "F3_ValPbCorr": StrategyMeta(
        name="F3_ValPbCorr", display="价值备选 (含价量稳定)", group="single",
        weights={"val_pb_corr_only": 1.0},
        description="低 PB + 价量稳定 — 简洁版价值因子",
        factors_needed=["val_pb_corr_only"], holding_periods=["5d", "10d"],
    ),
    "F4_LlrLow": StrategyMeta(
        name="F4_LlrLow", display="低位压缩观察", group="single",
        weights={"llr_low_corr_amt": 1.0},
        description="低位 + 价量稳定 + 成交额稳定",
        factors_needed=["llr_low_corr_amt"], holding_periods=["5d", "10d"],
    ),
    "F5_V34a": StrategyMeta(
        name="F5_V34a", display="低位压缩苏醒", group="single",
        weights={"v34a_simple": 1.0},
        description="低位窄幅价量背离小市值低换手",
        factors_needed=["v34a_simple"], holding_periods=["20d"],
    ),
}

# ── Combined Strategies ────────────────────────────────────────────────

COMBINED_STRATEGIES: Dict[str, StrategyMeta] = {
    "S7_Combo_S8_S3": StrategyMeta(
        name="S7_Combo_S8_S3", display="旧新正交组合", group="baseline",
        weights={
            "yoy_eps_q": 0.36, "defense_profitability": 0.24,
            "xa_qvix500_mom10_amt_corr": 0.40,
        },
        description="60% S8_GrowthDefense + 40% S3_XaRisk",
    ),
}

# ── Merged Registry ────────────────────────────────────────────────────

ALL_STRATEGIES: Dict[str, StrategyMeta] = {}
ALL_STRATEGIES.update(BASELINE_STRATEGIES)
ALL_STRATEGIES.update(NEW_FACTOR_STRATEGIES)
ALL_STRATEGIES.update(SINGLE_FACTOR_STRATEGIES)
ALL_STRATEGIES.update(COMBINED_STRATEGIES)
ALL_STRATEGIES.update(PRODUCTION_STRATEGIES)
from analysis_v2.strategies.jq.original import JQ_STRATEGIES
ALL_STRATEGIES.update(JQ_STRATEGIES)
from analysis_v2.strategies.jq.migrated import MIGRATED_JQ_STRATEGIES
ALL_STRATEGIES.update(MIGRATED_JQ_STRATEGIES)
ALL_STRATEGIES.update(LEGACY_STRATEGIES)
from analysis_v2.strategies.production import get_fusion_strategies
from analysis_v2.strategies.etf_rotation import ETF_ROTATION_STRATEGIES
ALL_STRATEGIES.update(ETF_ROTATION_STRATEGIES)
FUSION_STRATEGIES = get_fusion_strategies()
ALL_STRATEGIES.update(FUSION_STRATEGIES)


# ── Helpers ────────────────────────────────────────────────────────────

def get_weights(name: str) -> Dict[str, float]:
    meta = ALL_STRATEGIES.get(name)
    if meta is None:
        raise KeyError(f"Unknown strategy: {name}")
    return dict(meta.weights)


def get_strategy_group(name: str) -> str:
    meta = ALL_STRATEGIES.get(name)
    if meta is None:
        raise KeyError(f"Unknown strategy: {name}")
    return meta.group


def get_strategies_by_group(group: str) -> Dict[str, StrategyMeta]:
    return {k: v for k, v in ALL_STRATEGIES.items() if v.group == group}


def get_factor_names() -> List[str]:
    factors: set[str] = set()
    for meta in ALL_STRATEGIES.values():
        factors.update(meta.factors_needed)
    return sorted(factors)


def get_strategy_names() -> List[str]:
    return sorted(ALL_STRATEGIES.keys())


def get_strategy_display(name: str) -> str:
    meta = ALL_STRATEGIES.get(name)
    return meta.display if meta else name


__all__ = [
    "ALL_STRATEGIES", "BASELINE_STRATEGIES", "BT_PERIODS", "COMBINED_STRATEGIES",
    "FUSION_STRATEGIES", "JQ_STRATEGIES", "LEGACY_STRATEGIES",
    "MIGRATED_JQ_STRATEGIES", "NEW_FACTOR_STRATEGIES", "PRODUCTION_STRATEGIES",
    "SINGLE_FACTOR_STRATEGIES",
    "get_factor_names", "get_strategies_by_group", "get_strategy_display",
    "get_strategy_group", "get_strategy_names", "get_weights",
]


BT_PERIODS: List[Tuple[str, str, str]] = [
    ("2024全年", "2024-01-01", "2024-12-31"),
    ("2025H1", "2025-01-01", "2025-06-30"),
    ("2025H2", "2025-07-01", "2025-12-31"),
    ("2026H1", "2026-01-01", "2026-06-30"),
]
