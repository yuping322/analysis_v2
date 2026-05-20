"""
财报比率因子 (第三组) — 需要长期历史数据的因子

DEGM_8y, roe_ttm_8y, roa_ttm_8y, margin_stability

数据源: finance_indicators (roe, roa, gross_profit_margin)
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.core.utils import safe_divide
from analysis_v2.factors.base import Factor, FactorRegistry
from analysis_v2.factors.commercial._commercial_utils import _apply_filter, _col

def _eval_fallback(self, ctx):
    """默认 evaluate。"""
    from ..compute_fallback_factor import _evaluate_via_compute
    return _evaluate_via_compute(self, ctx)


def _geomean_8y(series: pd.Series) -> pd.Series:
    """8年几何平均增长率: (Π(1+r_i))^(1/8) - 1"""
    if series is None or len(series.dropna()) < 8:
        return pd.Series(dtype=float)
    values = series.dropna().sort_index().tail(8)
    geomean = (1 + values).prod() ** (1 / len(values)) - 1
    return pd.Series([geomean], index=[values.index[-1]])


def _rolling_std(series: pd.Series, periods: int = 8) -> pd.Series:
    """滚动标准差"""
    if series is None or series.empty:
        return pd.Series(dtype=float)
    return series.rolling(window=periods, min_periods=2).std()


# ============================================================================
#  1. DEGM_8y = (1 + DEGM)^(1/8) - 1
#     DEGM = (gross_margin_t - gross_margin_{t-4}) / |gross_margin_{t-4}|
# ============================================================================
@FactorRegistry.register("DEGM", aliases=["degm", "毛利率增长率"])
class DEGMFactor(Factor):
    evaluate = _eval_fallback
    name = "DEGM"
    category = "quality"
    description = "毛利率增长率: (gm_t - gm_{t-4}) / |gm_{t-4}|"
    detail = (
        "数据来源：财务指标表（finance_indicators）\n"
        "构造/计算方法：(本期毛利率 - 上年同期毛利率) / |上年同期毛利率|\n"
        "经济含义：衡量毛利率变化趋势，反映定价能力或成本变化\n"
        "符号处理/解读：正值表明毛利率扩张（竞争优势增强）；负值表明收缩\n"
        "缺失处理：数据不足5期或分母为0时返回空序列\n"
        "使用场景/局限：适合选股质量评估，但需注意行业周期性影响"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        ind = self.data_source.get_finance_indicators(symbol)
        if ind is None or ind.empty:
            return pd.Series(dtype=float)

        gm = _col(ind, ["gross_profit_margin"])
        if gm is None or len(gm.dropna()) < 5:
            return pd.Series(dtype=float)

        gm = gm.sort_index()
        result = safe_divide(gm - gm.shift(4), gm.shift(4).abs())

        return _apply_filter(result, end_date, **kwargs)


@FactorRegistry.register("DEGM_8y", aliases=["degm_8y", "8年复合毛利率增长"])
class DEGM8YFactor(Factor):
    evaluate = _eval_fallback
    name = "DEGM_8y"
    category = "quality"
    description = "(1 + DEGM)^(1/8) - 1: 8年复合毛利率增长率"
    detail = (
        "数据来源：财务指标表（finance_indicators）\n"
        "构造/计算方法：(1 + DEGM)求8期几何平均后再减1，即8年复合增长率\n"
        "经济含义：衡量长期毛利率变化趋势的复合增速，反映持续竞争力\n"
        "符号处理/解读：正值表明长期毛利率提升；负值表明长期毛利率下降\n"
        "缺失处理：数据不足8期时返回空序列\n"
        "使用场景/局限：适合价值投资长期选股，对短期波动不敏感"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        ind = self.data_source.get_finance_indicators(symbol)
        if ind is None or ind.empty:
            return pd.Series(dtype=float)

        gm = _col(ind, ["gross_profit_margin"])
        if gm is None or len(gm.dropna()) < 5:
            return pd.Series(dtype=float)

        gm = gm.sort_index()
        degm = safe_divide(gm - gm.shift(4), gm.shift(4).abs())

        degm = degm.dropna()
        if len(degm) == 0:
            return pd.Series(dtype=float)

        values = []
        indices = []
        for i in range(7, len(degm)):
            window = degm.iloc[i - 7 : i + 1]
            if len(window) >= 4:
                val = (1 + window).prod() ** (1 / 8) - 1
                values.append(val)
                indices.append(degm.index[i])

        rolling_result = pd.Series(values, index=indices, dtype=float)
        return _apply_filter(rolling_result, end_date, **kwargs)


# ============================================================================
#  2. roe_ttm_8y — 8年几何平均ROE
# ============================================================================
@FactorRegistry.register("roe_ttm_8y", aliases=["roe_ttm_8y", "8年滚动ROE"])
class RoeTTM8YFactor(Factor):
    evaluate = _eval_fallback
    name = "roe_ttm_8y"
    category = "financial"
    description = "ROE TTM 8年几何平均值"
    detail = (
        "数据来源：财务指标表（finance_indicators）\n"
        "构造/计算方法：ROE TTM的8年几何平均值\n"
        "经济含义：衡量长期股东权益回报率，反映持续盈利能力\n"
        "符号处理/解读：ROE高于10%表明良好；越高越表明股东回报优异\n"
        "缺失处理：数据不足8期或存在负值时返回空序列\n"
        "使用场景/局限：适合价值投资筛选，对杠杆率高的公司需谨慎解读"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        ind = self.data_source.get_finance_indicators(symbol)
        if ind is None or ind.empty:
            return pd.Series(dtype=float)

        roe = _col(ind, ["roe"])
        if roe is None or len(roe.dropna()) < 8:
            return pd.Series(dtype=float)

        roe = roe.sort_index() / 100.0

        values = []
        indices = []
        for i in range(7, len(roe)):
            window = roe.iloc[i - 7 : i + 1]
            if window.notna().all() and (1 + window).gt(0).all():
                val = (1 + window).prod() ** (1 / 8) - 1
                values.append(val)
                indices.append(roe.index[i])

        result = pd.Series(values, index=indices, dtype=float)
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
#  3. roa_ttm_8y — 8年几何平均ROA
# ============================================================================
@FactorRegistry.register("roa_ttm_8y", aliases=["roa_ttm_8y", "8年滚动ROA"])
class RoaTTM8YFactor(Factor):
    evaluate = _eval_fallback
    name = "roa_ttm_8y"
    category = "financial"
    description = "ROA TTM 8年几何平均值"
    detail = (
        "数据来源：财务指标表（finance_indicators）\n"
        "构造/计算方法：ROA TTM的8年几何平均值\n"
        "经济含义：衡量长期资产回报率，反映资产利用效率\n"
        "符号处理/解读：ROA高于5%表明良好；越高表明资产利用效率越高\n"
        "缺失处理：数据不足8期或存在负值时返回空序列\n"
        "使用场景/局限：适合综合评估经营效率，跨行业对比需谨慎"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        ind = self.data_source.get_finance_indicators(symbol)
        if ind is None or ind.empty:
            return pd.Series(dtype=float)

        roa = _col(ind, ["roa"])
        if roa is None or len(roa.dropna()) < 8:
            return pd.Series(dtype=float)

        roa = roa.sort_index() / 100.0

        values = []
        indices = []
        for i in range(7, len(roa)):
            window = roa.iloc[i - 7 : i + 1]
            if window.notna().all() and (1 + window).gt(0).all():
                val = (1 + window).prod() ** (1 / 8) - 1
                values.append(val)
                indices.append(roa.index[i])

        result = pd.Series(values, index=indices, dtype=float)
        return _apply_filter(result, end_date, **kwargs)


# ============================================================================
#  4. margin_stability — 毛利率近N期标准差 (默认8期)
# ============================================================================
@FactorRegistry.register(
    "margin_stability", aliases=["margin_stability", "毛利率标准差"]
)
class MarginStabilityFactor(Factor):
    evaluate = _eval_fallback
    name = "margin_stability"
    category = "financial"
    description = "毛利率近N期标准差 (默认8期)，衡量盈利稳定性"
    detail = (
        "数据来源：财务指标表（finance_indicators）\n"
        "构造/计算方法：毛利率近N期（默认8期）滚动标准差\n"
        "经济含义：衡量盈利波动性，标准差越大表明盈利越不稳定\n"
        "符号处理/解读：标准差越低，盈利越稳定；适合评估经营风险\n"
        "缺失处理：数据不足2期时返回空序列\n"
        "使用场景/局限：标准差受行业周期影响大，需结合行业平均对比"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        ind = self.data_source.get_finance_indicators(symbol)
        if ind is None or ind.empty:
            return pd.Series(dtype=float)

        gm = _col(ind, ["gross_profit_margin"])
        if gm is None or len(gm.dropna()) < 2:
            return pd.Series(dtype=float)

        periods = kwargs.get("periods", 8)
        gm = gm.sort_index()
        result = gm.rolling(window=periods, min_periods=2).std()

        return _apply_filter(result, end_date, **kwargs)
