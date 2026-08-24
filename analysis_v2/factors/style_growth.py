"""
成长因子模块 (Style - Growth)

本模块实现了三个成长类风格因子，用于衡量上市公司盈利与收入的增长能力：

  因子名                 中文名                      核心逻辑
  ─────────────────────────────────────────────────────────────────
  np_parent_growth       归母净利润同比增长率 (YoY)   TTM归母净利润 / 上年TTM - 1
  revenue_growth         营业收入TTM同比增长率         TTM营业收入 / 上年TTM - 1
  earnings_growth        盈利增长率                    np_parent_growth 的别名

所有因子共享相同的计算管线:
  1. 通过 `AbstractDataSource.get_financial()` 获取利润表季度原始数据
  2. 对累计值做差分 → 单季值
  3. 滚动 4 期求和 → TTM 值
  4. (TTM / 上年TTM绝对值) - 1 → 同比增长率

数据接口:
  - get_financial(table="income", period="quarterly") → 利润表季度数据
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.utils import safe_divide
from .base import FactorBase, FactorRegistry


def _find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """在 DataFrame 中查找匹配的列名。"""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _ttm_yoy(ctx, field: str) -> np.ndarray:
    """TTM 同比增长率 = (TTM - TTM₋₄) / |TTM₋₄|，对应 compute() 侧的
    `_calc_ttm_growth`（去累计 + 滚动4期求和 + 同比）。

    注意：不能直接用 `ctx.fin_yoy(field)`——那个是原始累计值的同比
    （(累计值 - 累计值₋₄) / |累计值₋₄|），语义上是"累计口径同比"，
    与这里"TTM 同比"是两个不同的量，只用同一个 fin_yoy 名字会把两类
    因子都算错（见 test_equivalence_misc.py 的回归）。
    """
    from analysis_v2.indicators.kernels.group_rolling import group_shift_n_periods

    ttm = ctx.fin_ttm(field)
    gl = ctx.gl
    ng = int(gl.max()) + 1 if len(gl) > 0 else 0
    ttm_lag4 = group_shift_n_periods(ttm, gl, ng, ctx.report_months, 4).to_numpy(
        dtype=float
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(
            np.abs(ttm_lag4) > 1e-12, (ttm - ttm_lag4) / np.abs(ttm_lag4), np.nan
        )


def _calc_ttm_growth(series: pd.Series) -> pd.Series:
    """
    计算 TTM 同比增长率。
    1. 对累计值去累计得到单季值
    2. 滚动4期求和得到 TTM
    3. TTM / 4期前TTM - 1
    """
    if series.empty or len(series) < 2:
        return pd.Series(dtype=float)

    series = series.sort_index()
    is_q1 = series.index.month == 3
    discrete = series.diff()
    discrete[is_q1] = series[is_q1]
    ttm = discrete.rolling(window=4, min_periods=4).sum()
    prev_ttm = ttm.shift(4)
    return safe_divide(ttm - prev_ttm, prev_ttm.abs())


@FactorRegistry.register(
    "np_parent_growth",
    aliases=["np_parent_company_owners_growth_rate", "净利润增长率"],
)
class NpParentGrowthFactor(FactorBase):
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

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        np_col = _find_column(
            df,
            [
                "net_profit_parent",
                "归属于母公司股东的净利润",
                "归母净利润",
                "净利润(归属母公司股东的净利润)",
            ],
        )
        if np_col is None:
            np_col = _find_column(df, ["net_profit", "净利润"])
        if np_col is None:
            return pd.Series(dtype=float)

        net_profit = df[np_col].astype(float)
        growth = _calc_ttm_growth(net_profit)

        if end_date:
            growth = growth[growth.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            growth = growth.tail(count)

        return growth

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        result = _ttm_yoy(ctx, "net_profit_parent")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "revenue_growth",
    aliases=["营收增长率", "sales_growth"],
)
class RevenueGrowthFactor(FactorBase):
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

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.data_source.get_financial(symbol, table="income", period="quarterly")
        if df.empty:
            return pd.Series(dtype=float)

        rev_col = _find_column(
            df,
            ["operating_revenue", "营业收入", "营业总收入"],
        )
        if rev_col is None:
            rev_col = _find_column(df, ["total_revenue"])
        if rev_col is None:
            return pd.Series(dtype=float)

        revenue = df[rev_col].astype(float)
        growth = _calc_ttm_growth(revenue)

        if end_date:
            growth = growth[growth.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            growth = growth.tail(count)

        return growth

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_financial=True,
            **kwargs,
        )
        result = _ttm_yoy(ctx, "operating_revenue")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "earnings_growth",
    aliases=["earnings_growth", "盈利增长率"],
)
class EarningsGrowthFactor(FactorBase):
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

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        factor = FactorRegistry.get("np_parent_growth")
        if factor is None:
            return pd.Series(dtype=float)
        return factor.compute(symbol, end_date=end_date, **kwargs)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        factor = FactorRegistry.get("np_parent_growth")
        if factor is None:
            return pd.DataFrame()
        return factor.compute_batch(
            symbols, end_date=end_date, start_date=start_date, _ctx=_ctx, **kwargs
        )


__all__ = [
    "EarningsGrowthFactor",
    "NpParentGrowthFactor",
    "RevenueGrowthFactor",
]
