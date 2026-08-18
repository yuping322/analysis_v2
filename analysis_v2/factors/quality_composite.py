"""质量/派息复合因子 — 可持续增长率 / 净股东收益率 / QMJ质量减垃圾

覆盖 docs/factors/economic_completeness_audit.md 中标记为 P2 "待确认口径"的三个
复合因子。原料均已在系统内注册，本次直接给出明确构造并实现（不再搁置）。

因子:
    - sustainable_growth: 可持续增长率 g* = ROE_ttm × 留存率
    - net_payout_yield: 净股东收益率 = 股息率+回购强度-股本发行代理
    - qmj_quality_minus_junk: QMJ质量减垃圾（AFP经典三分量：盈利/成长/安全）
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._vectorize import get_or_create_ctx, panel_to_row_array, vec_to_wide
from .base import FactorBase, FactorRegistry
from .cross_section_ops import cross_zscore


class _QualityCompositeBatchFactor(FactorBase):
    """本模块因子共享基类 — compute() 委托给 compute_batch([symbol])。"""

    category = "quality"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.compute_batch([symbol], end_date=end_date, **kwargs)
        if df is None or df.empty or symbol not in df.columns:
            return pd.Series(dtype=float)
        return df[symbol]


# =====================================================================
# 可持续增长率
# =====================================================================


@FactorRegistry.register(
    "sustainable_growth", aliases=["SUSTAINABLE_GROWTH", "可持续增长率"]
)
class SustainableGrowthFactor(_QualityCompositeBatchFactor):
    """可持续增长率 g* = ROE_ttm × 留存率(1-股利支付率)。"""

    name = "sustainable_growth"
    description = (
        "可持续增长率 g* = ROE_ttm × (1-股利支付率)，不依赖外部融资的内生增速上限"
    )
    min_history = 20
    detail = (
        "数据来源：复用已注册因子 roe_ttm、dividend_payout_ratio\n"
        "构造/计算方法：g* = ROE_ttm × (1 - 股利支付率)\n"
        "经济含义：企业仅靠留存收益（不发新股/不新增负债比例）能维持的最大增长率，"
        "是成长性与派息政策的联合考察——高ROE但高派息的公司可持续增长率可能低于"
        "中等ROE但低派息的公司\n"
        "缺失处理：ROE或支付率任一缺失时返回NaN；支付率>1（超额派息）时g*可能为负，"
        "属正常现象不做截断"
    )

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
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
        roe_df = FactorRegistry.get("roe_ttm").compute_batch(
            symbols,
            end_date=end_date,
            start_date=start_date,
            serial=serial,
            _ctx=ctx,
        )
        payout_df = FactorRegistry.get("dividend_payout_ratio").compute_batch(
            symbols,
            end_date=end_date,
            start_date=start_date,
        )
        roe_arr = panel_to_row_array(roe_df, ctx)
        payout_arr = panel_to_row_array(payout_df, ctx)

        result = roe_arr * (1 - payout_arr)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# =====================================================================
# 净股东收益率
# =====================================================================


@FactorRegistry.register(
    "net_payout_yield", aliases=["NET_PAYOUT_YIELD", "净股东收益率"]
)
class NetPayoutYieldFactor(_QualityCompositeBatchFactor):
    """净股东收益率 = 股息率 + 回购强度 - 股本发行代理。"""

    name = "net_payout_yield"
    description = "净股东收益率 = 股息率+回购强度-股本发行代理（Boudoukh et al. 2007 总回报价值口径）"
    min_history = 260
    detail = (
        "数据来源：复用已注册因子 dividend_yield_ttm、repurchase_intensity、"
        "net_stock_issuance\n"
        "构造/计算方法：NetPayoutYield = 股息率 + 回购强度 - 股本发行代理\n"
        "近似说明：标准定义中"
        '增发项应为"股权融资金额/市值"（与股息率、回购强度同为金额/市值的比率），'
        "但本地财务字段规范化层无股票发行的美元金额（见"
        "docs/factors/data_factor_roadmap.md §1.2 B2），此处用 net_stock_issuance"
        "（ln(本期总股本/去年同期总股本)，股本对数变化率）作为发行/回购的代理直接相减——"
        '量纲上是"比率-比率"而非严格的"比率-比率(同为金额/市值)"，在股价年内变动不大时'
        "近似成立，股价大幅波动的年份误差会放大\n"
        "经济含义：衡量公司通过分红+回购返还股东、扣除新增发行稀释后的净现金回报率，"
        "比单纯股息率更完整地捕捉股东总回报意图\n"
        "缺失处理：任一分量缺失时该分量按0处理（不缺失整体），三者都缺失时返回NaN"
    )

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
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
        dy_df = FactorRegistry.get("dividend_yield_ttm").compute_batch(
            symbols,
            end_date=end_date,
            start_date=start_date,
        )
        rp_df = FactorRegistry.get("repurchase_intensity").compute_batch(
            symbols,
            end_date=end_date,
            start_date=start_date,
            serial=serial,
            _ctx=ctx,
        )
        nsi_df = FactorRegistry.get("net_stock_issuance").compute_batch(
            symbols,
            end_date=end_date,
            start_date=start_date,
            serial=serial,
            _ctx=ctx,
        )
        dy_arr = panel_to_row_array(dy_df, ctx)
        rp_arr = panel_to_row_array(rp_df, ctx)
        nsi_arr = panel_to_row_array(nsi_df, ctx)

        result = np.nan_to_num(dy_arr) + np.nan_to_num(rp_arr) - np.nan_to_num(nsi_arr)
        all_missing = np.isnan(dy_arr) & np.isnan(rp_arr) & np.isnan(nsi_arr)
        result = np.where(all_missing, np.nan, result)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# =====================================================================
# QMJ 质量减垃圾
# =====================================================================


@FactorRegistry.register(
    "qmj_quality_minus_junk", aliases=["QMJ_QUALITY_MINUS_JUNK", "QMJ", "质量减垃圾"]
)
class QmjQualityMinusJunkFactor(FactorBase):
    """QMJ质量减垃圾（Asness-Frazzini-Pedersen）— 盈利/成长/安全三分量截面z-score均值。"""

    name = "qmj_quality_minus_junk"
    category = "quality"
    description = "QMJ质量减垃圾 = 盈利/成长/安全三维截面z-score均值，越高质量越好"
    cross_sectional = True
    min_history = 20
    detail = (
        "数据来源：复用已注册因子 gross_profitability（盈利）、earnings_growth（成长）、"
        "beta、debt_to_asset_ratio（安全，两者均取负号）\n"
        "构造/计算方法（Asness-Frazzini-Pedersen 2019 三分量简化版，不含派息维）：\n"
        "1. 盈利 = cross_zscore(gross_profitability)\n"
        "2. 成长 = cross_zscore(earnings_growth)\n"
        "3. 安全 = mean(cross_zscore(-beta), cross_zscore(-debt_to_asset_ratio))\n"
        "4. QMJ = mean(盈利, 成长, 安全) 三腿等权\n"
        "近似说明：原始AFP因子还含派息(payout)维度，本地 dividend_yield_ttm 未向量化，"
        "为保持一次批量计算内完成全部截面标准化，此版本略去派息维，"
        "改为盈利/成长/安全三维（学术上也有仅用三维的QMJ简化用法）\n"
        "经济含义：高质量（高盈利、高成长、低风险）公司相对低质量（垃圾）公司的综合打分，"
        "QMJ因子做多高质量做空低质量长期有效\n"
        "缺失处理：cross_sectional截面标准化，必须通过 compute_batch() 传入完整股票池调用；"
        '单股 compute() 下退化为该股自身在"1只股票截面"中的z-score(=0)，无实际意义\n'
        "使用场景/局限：cross_zscore 的均值/标准差基于 compute_batch 传入的股票池，"
        "跨不同股票池调用结果不可直接比较，仅同批次截面排序有意义"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        df = self.compute_batch([symbol], end_date=end_date, **kwargs)
        if df is None or df.empty or symbol not in df.columns:
            return pd.Series(dtype=float)
        return df[symbol]

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx=None,
        **kwargs,
    ) -> pd.DataFrame:
        gp_df = FactorRegistry.get("gross_profitability").compute_batch(
            symbols,
            end_date=end_date,
            start_date=start_date,
            serial=serial,
            _ctx=_ctx,
        )
        eg_df = FactorRegistry.get("earnings_growth").compute_batch(
            symbols,
            end_date=end_date,
            start_date=start_date,
            serial=serial,
            _ctx=_ctx,
        )
        beta_df = FactorRegistry.get("beta").compute_batch(
            symbols,
            end_date=end_date,
            start_date=start_date,
            serial=serial,
            _ctx=_ctx,
        )
        lev_df = FactorRegistry.get("debt_to_asset_ratio").compute_batch(
            symbols,
            end_date=end_date,
            start_date=start_date,
            serial=serial,
            _ctx=_ctx,
        )

        legs: list[pd.DataFrame] = []
        if gp_df is not None and not gp_df.empty:
            legs.append(cross_zscore(gp_df))
        if eg_df is not None and not eg_df.empty:
            legs.append(cross_zscore(eg_df))

        safety_components = []
        if beta_df is not None and not beta_df.empty:
            safety_components.append(cross_zscore(-beta_df))
        if lev_df is not None and not lev_df.empty:
            safety_components.append(cross_zscore(-lev_df))
        if safety_components:
            safety_leg = pd.concat(safety_components).groupby(level=0).mean()
            legs.append(safety_leg)

        if not legs:
            return pd.DataFrame()

        aligned = pd.concat(legs).groupby(level=0).mean()
        return aligned.reindex(columns=symbols)
