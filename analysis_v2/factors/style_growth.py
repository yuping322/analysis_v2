"""
成长因子模块 (Style - Growth)

本模块实现了三个成长类风格因子，用于衡量上市公司盈利与收入的增长能力：

  因子名                 中文名                      核心逻辑
  ─────────────────────────────────────────────────────────────────
  np_parent_growth       归母净利润同比增长率 (YoY)   TTM归母净利润 / 上年TTM - 1
  revenue_growth         营业收入TTM同比增长率         TTM营业收入 / 上年TTM - 1
  earnings_growth        盈利增长率                    np_parent_growth 的别名

通过财务立方体 Mixin 实现 TTM YoY 增长计算。
"""

from __future__ import annotations

from .base import FactorRegistry
from .financial_cube_bases import FinancialIncomeCubeYoYGrowthDualFallback


@FactorRegistry.register(
    "np_parent_growth",
    aliases=["np_parent_company_owners_growth_rate", "净利润增长率"],
)
class NpParentGrowthFactor(FinancialIncomeCubeYoYGrowthDualFallback):
    _growth_suffix_primary = "net_profit_parent"
    _growth_suffix_fallback = "net_profit"
    name = "np_parent_growth"
    category = "growth"
    description = "归母净利润同比增长率 (YoY)"
    detail = (
        "数据来源：从利润表（income）季度财务数据中获取，优先匹配列名 "
        "net_profit_parent / 归属于母公司股东的净利润 / 归母净利润 / 净利润(归属母公司股东的净利润)，"
        "回退匹配 net_profit / 净利润。"
        "\n构造/计算方法：\n1. 季度值 = 累计值.diff()（Q1直接取累计值）\n2. TTM = Σ(最近4个季度值)\n3. 去年同期TTM = TTM.shift(4)\n4. 增长率 = (TTM - TTM₋₄) / |TTM₋₄| × 100%\n注：去累计处理 + TTM展期 + 同比比较"
        "\n经济含义：衡量公司归属于母公司股东的净利润在最近四个完整季度相比于前四个季度的增长幅度，"
        "是核心的盈利成长性指标。"
        "\n符号处理/解读：正值表示归母净利润同比增长，越大说明盈利成长性越强；"
        "负值表示同比下滑。"
        "\n缺失处理：当财务数据为空、指定列名均不存在于 DataFrame 中时，返回空 pd.Series。"
        "\n使用场景/局限：广泛应用于多因子选股模型中的成长维度；"
        "需注意非经常性损益（资产处置、政府补助等）可能导致净利润大幅波动，"
        "建议结合扣非净利润因子使用以排除噪音。"
    )


@FactorRegistry.register(
    "revenue_growth",
    aliases=["营收增长率", "sales_growth"],
)
class RevenueGrowthFactor(FinancialIncomeCubeYoYGrowthDualFallback):
    _growth_suffix_primary = "operating_revenue"
    _growth_suffix_fallback = "total_revenue"
    name = "revenue_growth"
    category = "growth"
    description = "营业收入TTM同比增长率"
    detail = (
        "数据来源：从利润表（income）季度财务数据中获取，优先匹配列名 "
        "operating_revenue / 营业收入 / 营业总收入，回退匹配 total_revenue。"
        "\n构造/计算方法：\n1. 同NP增长率，先去累计得到季度营收\n2. TTM营收 = Σ(最近4个季度营收)\n3. YoY = TTM / TTM₋₄ - 1"
        "\n经济含义：衡量公司营业收入在最近四个完整季度相比于前四个季度的增长幅度，"
        "反映公司业务扩张速度和市场份额变化趋势。"
        "\n符号处理/解读：正值表示收入同比增长，越大说明业务成长性越好；"
        "负值表示收入同比萎缩。"
        "\n缺失处理：当财务数据为空、指定列名均不存在于 DataFrame 中时，返回空 pd.Series。"
        "\n使用场景/局限：营业收入相比净利润更稳定、不易被会计操纵，是衡量成长性的核心指标；"
        "但在高通胀环境下名义收入增长可能高估实际业务增长，"
        "且并购并表带来的收入增长并不反映内生增长能力。"
    )


@FactorRegistry.register(
    "earnings_growth",
    aliases=["earnings_growth", "盈利增长率"],
)
class EarningsGrowthFactor(FinancialIncomeCubeYoYGrowthDualFallback):
    """盈利增长率 — 与 np_parent_growth 相同计算逻辑，语义上作为盈利增长率别名。"""
    _growth_suffix_primary = "net_profit_parent"
    _growth_suffix_fallback = "net_profit"
    name = "earnings_growth"
    category = "growth"
    description = "盈利增长率 (同归母净利润增长率)"
    detail = (
        "数据来源：间接通过 FactorRegistry 获取 np_parent_growth 因子，不直接访问原始财务数据。"
        "\n构造/计算方法：\n1. 季度值 = 累计值.diff()（Q1直接取累计值）\n2. TTM = Σ(最近4个季度值)\n3. 去年同期TTM = TTM.shift(4)\n4. 增长率 = (TTM - TTM₋₄) / |TTM₋₄| × 100%\n注：去累计处理 + TTM展期 + 同比比较（委托 np_parent_growth 计算）"
        "\n经济含义：与归母净利润同比增长率完全一致，衡量公司盈利能力的成长性。"
        "\n符号处理/解读：同 np_parent_growth 因子，正值表示盈利同比增长，负值表示同比下滑。"
        "\n缺失处理：若 np_parent_growth 因子未在 FactorRegistry 中注册则返回空 pd.Series。"
        "\n使用场景/局限：与 np_parent_growth 因子计算逻辑完全相同，"
        "适用于策略中语义需要明确表达盈利增长而非归母净利润增长的场景；"
        "局限性与归母净利润增长率因子一致。"
    )


__all__ = [
    "EarningsGrowthFactor",
    "NpParentGrowthFactor",
    "RevenueGrowthFactor",
]
