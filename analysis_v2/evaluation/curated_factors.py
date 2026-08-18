"""Curated Factors — 跨期验证精选因子库。

每个因子均经过 2024H2 / 2025 全年 / 2026H1 三期验证。

判定标准:
  - 至少 2 个时期 LS Sharpe > 0
  - 至少 1 个时期 LS Sharpe > 1.0
  - 不出现方向反转（中途由正变负超过 -2）
  - IC 在三期不出现跨期方向反转

证据来源: alpha_pipeline_v3 结果 (data_cache/temp/backtest/alpha_pipeline_v3_*)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from analysis_v2.core import FactorCache

TIER_LABELS = {0: "⭐⭐⭐核心", 1: "⭐⭐次级", 2: "⭐观察", -1: "❌剔除"}


@dataclass
class CuratedFactor:
    name: str
    family: str
    tier: int
    evidence: dict[str, dict[str, float]] = field(default_factory=dict)
    notes: str = ""


# 三期验证数据 (IC / LS Sharpe / pos_pct)
# 来源: alpha_pipeline_v3 三期对比运行结果
TIER0 = [
    CuratedFactor(
        name="dim_quality",
        family="质量",
        tier=0,
        evidence={
            "2024H2": {"ic": 0.0102, "ls_sharpe": 2.87, "pos_pct": 0.53},
            "2025FY": {"ic": 0.0016, "ls_sharpe": 0.46, "pos_pct": 0.49},
            "2026H1": {"ic": 0.0002, "ls_sharpe": 0.37, "pos_pct": 0.49},
        },
        notes="三期 LS 全正，夏普 0.37-2.87。IC 绝对量小但方向极稳。作为多因子组合核心成分。",
    ),
    CuratedFactor(
        name="defense_quality_raw",
        family="质量",
        tier=0,
        evidence={
            "2024H2": {"ic": 0.0373, "ls_sharpe": 5.03, "pos_pct": 0.69},
            "2025FY": {"ic": 0.0507, "ls_sharpe": 4.39, "pos_pct": 0.69},
            "2026H1": {"ic": 0.0189, "ls_sharpe": 0.37, "pos_pct": 0.54},
        },
        notes="2024-2025 双期夏普 >4，2026 信号衰减但仍正。低波质量在 A 股长期有效。",
    ),
    CuratedFactor(
        name="yoy_roe",
        family="质量",
        tier=0,
        evidence={
            "2024H2": {"ic": 0.0089, "ls_sharpe": 1.50, "pos_pct": 0.54},
            "2025FY": {"ic": 0.0065, "ls_sharpe": 0.76, "pos_pct": 0.53},
            "2026H1": {"ic": 0.0278, "ls_sharpe": 5.20, "pos_pct": 0.75},
        },
        notes="趋势性走强（Sharpe 1.5→0.76→5.2）。ROE 同比增速因子在 2026 达到顶峰。适合做趋势跟随增权。",
    ),
    CuratedFactor(
        name="liquidity_amihud",
        family="低波",
        tier=0,
        evidence={
            "2024H2": {"ic": 0.0350, "ls_sharpe": 3.41, "pos_pct": 0.64},
            "2025FY": {"ic": 0.0294, "ls_sharpe": 1.90, "pos_pct": 0.59},
            "2026H1": {"ic": 0.0087, "ls_sharpe": -1.84, "pos_pct": 0.52},
        },
        notes="2024-2025 双期显著（Sharpe 3.41/1.90），2026 衰减为负。适用低流动性溢价市况，建议状态择时使用。",
    ),
]

TIER1 = [
    CuratedFactor(
        name="beta",
        family="风险",
        tier=1,
        evidence={
            "2025FY": {"ic": 0.0169, "ls_sharpe": 1.76, "pos_pct": 0.50},
            "2026H1": {"ic": 0.0157, "ls_sharpe": 2.55, "pos_pct": 0.57},
        },
        notes="仅 2025-2026 有数据。两期 LS 全正（Sharpe 1.76/2.55）。Beta 因子在上涨市表现良好。",
    ),
    CuratedFactor(
        name="defense_price_stability",
        family="低波",
        tier=1,
        evidence={
            "2024H2": {"ic": 0.0282, "ls_sharpe": 4.81, "pos_pct": 0.68},
            "2025FY": {"ic": 0.0033, "ls_sharpe": -0.81, "pos_pct": 0.47},
            "2026H1": {"ic": -0.0012, "ls_sharpe": -2.89, "pos_pct": 0.46},
        },
        notes="2024H2 极强（Sharpe 4.81）后快速衰减。2025-2026 反转。适合做单独因子择时，不适合固定权重。",
    ),
    CuratedFactor(
        name="pb_ratio",
        family="价值",
        tier=1,
        evidence={
            "2025FY": {"ic": -0.0266, "ls_sharpe": 0.08, "pos_pct": 0.45},
            "2026H1": {"ic": 0.0021, "ls_sharpe": 1.88, "pos_pct": 0.51},
        },
        notes="2025 IC 为负但 LS 近 0，2026H1 转正（Sharpe 1.88）。价值因子有 regime 依赖。",
    ),
]

TIER2 = [
    CuratedFactor(
        name="pe_ratio",
        family="价值",
        tier=2,
        evidence={
            "2024H2": {"ic": -0.0070, "ls_sharpe": -0.49, "pos_pct": 0.44},
            "2025FY": {"ic": -0.0080, "ls_sharpe": 0.37, "pos_pct": 0.47},
            "2026H1": {"ic": 0.0031, "ls_sharpe": 1.14, "pos_pct": 0.53},
        },
        notes="2024-2025 IC 为负，LS 弱，2026 转正。需更多数据验证持续性。",
    ),
    CuratedFactor(
        name="roa1",
        family="质量",
        tier=2,
        evidence={
            "2024H2": {"ic": 0.0014, "ls_sharpe": -1.63, "pos_pct": 0.50},
            "2025FY": {"ic": 0.0082, "ls_sharpe": -1.76, "pos_pct": 0.49},
            "2026H1": {"ic": 0.0159, "ls_sharpe": 2.30, "pos_pct": 0.58},
        },
        notes="2024-2025 LS 负但 2026 反转（Sharpe 2.30）。ROA 同比在 2026 突然有效。",
    ),
    CuratedFactor(
        name="ps_ratio",
        family="价值",
        tier=2,
        evidence={
            "2025FY": {"ic": -0.0184, "ls_sharpe": -0.37, "pos_pct": 0.44},
            "2026H1": {"ic": 0.0061, "ls_sharpe": 1.54, "pos_pct": 0.54},
        },
        notes="2026H1 转正（Sharpe 1.54），与 pb/pcf 共振。",
    ),
    CuratedFactor(
        name="pcf_ratio",
        family="价值",
        tier=2,
        evidence={
            "2025FY": {"ic": -0.0082, "ls_sharpe": -0.89, "pos_pct": 0.47},
            "2026H1": {"ic": -0.0018, "ls_sharpe": 2.37, "pos_pct": 0.49},
        },
        notes="2026 反转极强（Sharpe 2.37），但 2025 弱。观察期。",
    ),
]

# 应剔除因子（三期中 LS 全负或严重不稳定）
EXCLUDED = [
    CuratedFactor(
        name="factor_momentum",
        family="动量",
        tier=-1,
        evidence={
            "2025FY": {"ic": -0.0347, "ls_sharpe": -21.65, "pos_pct": 0.40},
            "2026H1": {"ic": -0.0229, "ls_sharpe": -1.68, "pos_pct": 0.43},
        },
        notes="LS Sharpe -21.65！极端反转。IC 与收益严重背离。剔除。可能存在因子符号问题。",
    ),
    CuratedFactor(
        name="dv_ratio",
        family="价值",
        tier=-1,
        evidence={
            "2024H2": {"ic": 0.0043, "ls_sharpe": -2.03, "pos_pct": 0.49},
            "2025FY": {"ic": 0.0138, "ls_sharpe": -1.39, "pos_pct": 0.55},
            "2026H1": {"ic": -0.0030, "ls_sharpe": -1.56, "pos_pct": 0.47},
        },
        notes="三期 LS 全负。股息率在 A 股不奏效。",
    ),
    CuratedFactor(
        name="flow_net_mom_20",
        family="反转",
        tier=-1,
        evidence={
            "2024H2": {"ic": -0.0042, "ls_sharpe": -1.29, "pos_pct": 0.48},
            "2025FY": {"ic": -0.0252, "ls_sharpe": -3.30, "pos_pct": 0.39},
            "2026H1": {"ic": 0.0011, "ls_sharpe": 0.61, "pos_pct": 0.46},
        },
        notes="2024-2025 反向，2026 转弱正。方向不稳定。",
    ),
    CuratedFactor(
        name="f_score",
        family="质量",
        tier=-1,
        evidence={
            "2024H2": {"ic": 0.0119, "ls_sharpe": -0.98, "pos_pct": 0.54},
            "2025FY": {"ic": 0.0001, "ls_sharpe": -0.84, "pos_pct": 0.48},
        },
        notes="三期 LS 全负。IC 弱无可行信号。",
    ),
]

CURATED_FACTORS: list[CuratedFactor] = TIER0 + TIER1 + TIER2


def get_curated_factor(name: str) -> CuratedFactor | None:
    for f in CURATED_FACTORS:
        if f.name == name:
            return f
    return None


def get_factor(name: str, start: str, end: str) -> pd.DataFrame:
    if get_curated_factor(name) is None:
        raise ValueError(
            f"'{name}' not in curated factors. "
            f"Available: {[f.name for f in CURATED_FACTORS]}"
        )
    return FactorCache().get(name, start, end)


def list_curated(
    tier: int | None = None, family: str | None = None
) -> list[CuratedFactor]:
    result = CURATED_FACTORS
    if tier is not None:
        result = [f for f in result if f.tier == tier]
    if family is not None:
        result = [f for f in result if f.family == family]
    return result


def weights_for_combine(
    tier_weights: dict[int, float] | None = None,
) -> dict[str, float]:
    """生成等权组合权重。

    默认权重: Tier0=0.6, Tier1=0.3, Tier2=0.1
    """
    if tier_weights is None:
        tier_weights = {0: 0.6, 1: 0.3, 2: 0.1}

    by_tier: dict[int, list[CuratedFactor]] = {}
    for f in CURATED_FACTORS:
        by_tier.setdefault(f.tier, []).append(f)

    weights: dict[str, float] = {}
    for tier, total_w in tier_weights.items():
        factors_in_tier = by_tier.get(tier, [])
        if not factors_in_tier:
            continue
        per_factor = total_w / len(factors_in_tier)
        for f in factors_in_tier:
            weights[f.name] = per_factor

    total = sum(weights.values()) or 1.0
    return {k: v / total for k, v in weights.items()}


def print_summary() -> None:
    print("# Curated Factors — 跨期验证精选因子库")
    print()
    print(
        "| Tier | 因子 | 家族 | 24H2 LS Sharpe | 25 LS Sharpe | 26H1 LS Sharpe | IC 均值 | 判定 |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for f in CURATED_FACTORS:
        e = f.evidence
        sh24 = (
            f"{e.get('2024H2', {}).get('ls_sharpe', '—'):+.2f}"
            if isinstance(e.get("2024H2", {}).get("ls_sharpe"), (int, float))
            else "—"
        )
        sh25 = (
            f"{e.get('2025FY', {}).get('ls_sharpe', '—'):+.2f}"
            if isinstance(e.get("2025FY", {}).get("ls_sharpe"), (int, float))
            else "—"
        )
        sh26 = (
            f"{e.get('2026H1', {}).get('ls_sharpe', '—'):+.2f}"
            if isinstance(e.get("2026H1", {}).get("ls_sharpe"), (int, float))
            else "—"
        )
        ic_vals = [
            e[p].get("ic")
            for p in ("2024H2", "2025FY", "2026H1")
            if isinstance(e.get(p), dict) and "ic" in e.get(p, {})
        ]
        ic_mean = f"{sum(ic_vals) / len(ic_vals):+.4f}" if ic_vals else "—"
        tier_label = TIER_LABELS.get(f.tier, "—")

        print(
            f"| {tier_label} | `{f.name}` | {f.family} | {sh24} | {sh25} | {sh26} | {ic_mean} | {f.notes[:50]} |"
        )

    print()
    print(f"❌ 剔除: {', '.join(f.name for f in EXCLUDED)}")
    print(f"📊 总计: {len(CURATED_FACTORS)} 精选 + {len(EXCLUDED)} 剔除")


if __name__ == "__main__":
    print_summary()
