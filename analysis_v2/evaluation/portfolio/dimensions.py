"""四维度组合的默认配置

4 个维度的子因子清单与默认权重（基于现有 IC 经验值与可解释性配权）：

- DEFENSE 防御底仓：好公司 + 便宜 + 稳定 + 分红
- ALPHA   进攻 alpha：动量 + 行业动量 + 信息离散度 + 机构行为 + 分析师预期
- SIZE    小盘暴露：直接用 size（成熟维度，无需合成）
- THEME   短线题材：情绪 + 资金 + 形态 + 板块联动

子因子方向约定:
- "long"   加权和
- "short"  builder 中取反再加权和（如 volatility_60、pin_20）
- "auto"   默认 long；评估后可由调参脚本按 IC 符号翻转
"""

from __future__ import annotations

from .types import Dimension, SubFactor

# ── DEFENSE 防御底仓 ────────────────────────────────────────────────


DEFENSE = Dimension(
    name="defense",
    display_name="防御底仓",
    description=(
        "好公司 + 便宜 + 稳定 + 分红，4 维组合后形成防御性得分。"
        "默认权重偏价值与分红，因子方向以 long 为主，低波类因子取反。"
    ),
    sub_factors=(
        # 分红子维度 30%
        SubFactor("dividend_yield_trailing", 0.10, "long", "dividend"),
        SubFactor("dividend_payout_ratio", 0.07, "long", "dividend"),
        SubFactor("dividend_consistency_3y", 0.07, "long", "dividend"),
        SubFactor("dividend_growth_3y", 0.04, "long", "dividend"),
        SubFactor("dividend_coverage", 0.02, "short", "dividend"),
        # 价值子维度 30%
        SubFactor("earnings_yield", 0.10, "long", "value"),
        SubFactor("book_to_price", 0.10, "long", "value"),
        SubFactor("cash_flow_to_price_ratio", 0.10, "long", "value"),
        # 质量子维度 20%
        SubFactor("profitability", 0.07, "long", "quality"),
        SubFactor("ROAEBITTTM", 0.07, "long", "quality"),
        SubFactor("ACCA", 0.06, "long", "quality"),
        # 低波子维度 20%（short 方向）
        SubFactor("volatility_60", 0.05, "short", "low_vol"),
        SubFactor("downside_risk", 0.05, "short", "low_vol"),
        SubFactor("var_95_20", 0.05, "short", "low_vol"),
        SubFactor("beta", 0.05, "short", "low_vol"),
    ),
)


# ── ALPHA 进攻 alpha ────────────────────────────────────────────────


ALPHA = Dimension(
    name="alpha",
    display_name="进攻 alpha",
    description=(
        "动量 + 行业动量 + 信息离散度 + 机构行为 + 分析师预期。"
        "PIN/VPIN 短方向使用（信息不对称越严重，预期收益越低）。"
    ),
    sub_factors=(
        # 价格动量 30%
        SubFactor("momentum", 0.07, "long", "momentum"),
        SubFactor("price_1m", 0.05, "long", "momentum"),
        SubFactor("price_3m", 0.05, "long", "momentum"),
        SubFactor("price_1y", 0.05, "long", "momentum"),
        SubFactor("rank_1m", 0.04, "long", "momentum"),
        SubFactor("trix_10", 0.02, "long", "momentum"),
        SubFactor("bbic", 0.02, "long", "momentum"),
        # 行业动量 20%
        SubFactor("industry_relative_momentum_20", 0.07, "long", "industry_mom"),
        SubFactor("industry_relative_momentum_60", 0.07, "long", "industry_mom"),
        SubFactor("industry_rotation_score", 0.06, "long", "industry_mom"),
        # 信息离散度 15%（PIN/VPIN 短方向、OFI 长方向）
        SubFactor("pin_20", 0.05, "short", "info_asym"),
        SubFactor("vpin_20", 0.05, "short", "info_asym"),
        SubFactor("order_flow_imbalance_20", 0.05, "long", "info_asym"),
        # 机构行为 15%
        SubFactor("north_net_inflow", 0.05, "long", "institution"),
        SubFactor("north_momentum", 0.05, "long", "institution"),
        SubFactor("north_flow_ratio", 0.05, "long", "institution"),
        # 分析师预期 20%
        SubFactor("analyst_eps_growth", 0.20, "long", "analyst"),
    ),
)


# ── SIZE 小盘暴露 ──────────────────────────────────────────────────


SIZE = Dimension(
    name="size",
    display_name="小盘暴露",
    description=(
        "直接暴露市值对数（size 因子已成熟）。如需非线性格局，"
        "可通过传入 use_nonlinear=True 切换到 non_linear_size + cube_of_size。"
    ),
    sub_factors=(SubFactor("size", 1.0, "long", "size"),),
)


# ── THEME 短线题材 ──────────────────────────────────────────────────


THEME = Dimension(
    name="theme",
    display_name="短线题材",
    description=(
        "情绪 + 资金 + 形态 + 板块联动。Baker-Wurgler 风格综合情绪作为情绪维度的代表。"
    ),
    sub_factors=(
        # 情绪指标 26%
        SubFactor("ar", 0.04, "long", "sentiment"),
        SubFactor("br", 0.04, "long", "sentiment"),
        SubFactor("psy", 0.04, "long", "sentiment"),
        SubFactor("vr", 0.04, "long", "sentiment"),
        SubFactor("wvad", 0.03, "long", "sentiment"),
        SubFactor("vmacd", 0.03, "long", "sentiment"),
        SubFactor("baker_wurgler_sentiment", 0.04, "long", "sentiment"),
        # 资金博弈 24%
        SubFactor("cmf_20", 0.06, "long", "capital"),
        SubFactor("force_index", 0.06, "long", "capital"),
        SubFactor("obv_slope", 0.06, "long", "capital"),
        SubFactor("volume_ma_ratio", 0.06, "long", "capital"),
        # K线形态 20%
        SubFactor("body_ratio", 0.05, "long", "pattern"),
        SubFactor("upper_shadow_ratio", 0.05, "long", "pattern"),
        SubFactor("lower_shadow_ratio", 0.05, "long", "pattern"),
        SubFactor("close_location_value", 0.05, "long", "pattern"),
        # 板块联动 30%
        SubFactor("theme_persistence_20", 0.15, "long", "sector"),
        SubFactor("sector_relative_strength_20", 0.15, "long", "sector"),
    ),
)


# ── GROWTH 成长 ──────────────────────────────────────────────────


GROWTH = Dimension(
    name="growth",
    display_name="成长",
    description=(
        "YoY EPS/ROE/NP/Revenue/OCFPS 基本面增长的复合维度。"
        "作为 Fama-French CMA（保守减激进投资）和 RMW（稳健减弱盈利能力）"
        "的代理指数，成长维度在牛市/低利率环境中通常跑赢。"
        "默认等权分配各 YoY 因子。"
    ),
    sub_factors=(
        SubFactor("yoy_eps", 0.15, "long", "eps_growth"),
        SubFactor("yoy_roe", 0.15, "long", "roe_growth"),
        SubFactor("yoy_np", 0.15, "long", "profit_growth"),
        SubFactor("yoy_or", 0.15, "long", "revenue_growth"),
        SubFactor("yoy_ocfps", 0.10, "long", "cashflow_growth"),
        SubFactor("yoy_bps", 0.10, "long", "book_growth"),
        SubFactor("yoy_np_q", 0.10, "long", "profit_momentum"),
        SubFactor("yoy_or_q", 0.10, "long", "revenue_momentum"),
    ),
)


# ── MACRO 宏观 ──────────────────────────────────────────────────


MACRO = Dimension(
    name="macro",
    display_name="宏观",
    description=(
        "利率敏感度 beta + 信用利差 beta + 流动性敏感度 beta。"
        "对宏观因子敏感度低的股票（低 beta 组合）在不确定性时期通常表现更好。"
        "默认对利率/利差 beta 取反（short 方向：低敏感 = 防御性好）。"
    ),
    sub_factors=(
        SubFactor("macro_rate_beta_60", 0.15, "short", "rate_sensitivity"),
        SubFactor("macro_rate_beta_120", 0.15, "short", "rate_sensitivity"),
        SubFactor("macro_rate_beta_60_defensive", 0.10, "long", "rate_defensive"),
        SubFactor("macro_spread_beta_60", 0.15, "short", "credit_sensitivity"),
        SubFactor("macro_spread_beta_120", 0.15, "short", "credit_sensitivity"),
        SubFactor("macro_shibor_beta_60", 0.075, "short", "liquidity_sensitivity"),
        SubFactor("macro_shibor_beta_120", 0.075, "short", "liquidity_sensitivity"),
        SubFactor("macro_defensive_composite", 0.15, "long", "macro_defensive"),
    ),
)


# ── 全部 6 个维度的快速访问 ────────────────────────────────────────


ALL_DIMENSIONS: dict[str, Dimension] = {
    "defense": DEFENSE,
    "alpha": ALPHA,
    "size": SIZE,
    "theme": THEME,
    "growth": GROWTH,
    "macro": MACRO,
}


def get_dimension(name: str) -> Dimension:
    """按名称取维度配置，未找到则抛 KeyError。"""
    if name not in ALL_DIMENSIONS:
        raise KeyError(f"未知维度 '{name}'，可选: {sorted(ALL_DIMENSIONS.keys())}")
    return ALL_DIMENSIONS[name]
