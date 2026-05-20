"""
事件驱动与公司行为因子（category=events）

本文件汇总与「可公告或可推断的公司行为」相关的截面/时序特征，目前包括：
- 股东户数变动：刻画筹码在散户与相对集中持有者之间的迁移，常与情绪与博弈相关。
- 滚动股息率：用过去约一年的现金分红与当前市值对比，衡量静态收益回报预期。

共性数据与使用注意：
- 事件类字段通常披露频率低、非每日连续，回测/训练时常需前向填充或按公告日对齐；
- 与市值、行业混在一起时，部分因子可能隐含规模或板块暴露，横截面建模时按需中性化；
- 具体口径（字段单位、复权、报告期）以各因子 detail 与 data_source 实现为准。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_v2.data._error import API_EXCEPTIONS

from .base import Factor, FactorRegistry
from .compute_fallback_factor import PHASE1_ANCHOR_CLOSE, ComputeFallbackFactor

__all__ = [
    "AuditOpinionScoreFactor",
    "DividendYieldTrailingFactor",
    "PerformanceSurpriseFactor",
    "PledgeRiskScoreFactor",
    "RepurchaseIntensityFactor",
    "RestrictedUnlockImpactFactor",
    "ShareholderCountChangeFactor",
]


@FactorRegistry.register(
    "shareholder_count_change", aliases=["shareholder_count_change", "股东人数变化"]
)
class ShareholderCountChangeFactor(Factor):
    """股东人数变化因子：人数减少通常被视为筹码趋于集中，利好价格。

    数据源: events cube (shareholder, events_num_shareholders_change)。
    """

    name = "shareholder_count_change"
    category = "events"
    description = "股东人数较上期变化比例（取负值，正值代表人数减少）"
    detail = (
        "数据来源：events cube (shareholder, events_num_shareholders_change)\n"
        "经济含义：户数减少常解读为筹码向较少股东集中，市场往往给予正向价格预期；人数增加则相反。"
        "符号处理：实现中对原变化率取负号，使「人数减少」对应因子值为正、「人数增加」为负，便于统一按"
        "「高因子值偏利好」的方向与其他因子组合。"
        "缺失：字段不存在或为空时返回 NaN。"
        "局限：披露低频、且可能滞后；不宜单独作为高频择时信号，宜配合流动性、市值与行业等因素使用。"
    )
    inputs = {"change": ("events", "events_num_shareholders_change", "shareholder")}

    def evaluate(self, ctx):
        return (-ctx["change"] / 100.0).astype(np.float32)


@FactorRegistry.register(
    "dividend_yield_trailing", aliases=["dividend_yield_trailing", "股息率"]
)
class DividendYieldTrailingFactor(ComputeFallbackFactor):
    """滚动股息率因子：过去12个月分红额 / 当前市值。

    BLOCKED_BY_DATA: 需要 events/dividend cube (events_cash_dividend) + valuation cube (market_cap) — 多源跨cube对齐暂走fallback。
    """

    name = "dividend_yield_trailing"
    category = "events"
    description = "过去12个月累计现金分红 / 当前市值"
    detail = (
        "构造：对 dividend 数据中的 cash_dividend 按自然日展铺为日频（非分红日填 0），"
        "对 365D 滚动窗口求和得到近似「过去十二个月累计每股（或每单位）现金分红」序列，再与 valuation "
        "中的 market_cap 按日期对齐（优先交集索引，否则将分红序列按市值交易日向前填充）后相除得到股息率。"
        "经济含义：数值越高表示静态现金回报相对市值越厚，偏价值/红利风格；极低或为零可能为成长或未稳定分红阶段。"
        "注意：分红与市值的时间对齐、除权除息处理依赖数据源；本实现未显式做税后或分红再投资假设。"
        "缺失：分红或市值任一缺失则链条薄弱，可能得到空或稀疏序列；end_date 会截断市值侧索引。"
        "局限：Trailing 窗口对一次性大额特别分红敏感；高股息可能伴随盈利下滑或陷阱，需结合盈利质量。"
    )
    inputs = PHASE1_ANCHOR_CLOSE

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        # 获取分红数据
        div_df = self.data_source.get_dividend(symbol)
        if div_df.empty or "cash_dividend" not in div_df.columns:
            return pd.Series(dtype=float)

        # 获取市值数据
        val_df = self.data_source.get_valuation(symbol, end_date=end_date)
        if val_df.empty or "market_cap" not in val_df.columns:
            return pd.Series(dtype=float)

        # 计算滚动分红额
        cash_div = div_df["cash_dividend"]
        # Forward-fill the dividend series to handle sparse data, then compute rolling
        cash_div_daily = cash_div.reindex(
            pd.date_range(cash_div.index.min(), cash_div.index.max(), freq="B")
        ).fillna(0)
        trailing_div = cash_div_daily.rolling(window="365D").sum()

        # 对齐市值日期
        common_idx = trailing_div.index.intersection(val_df.index)
        if len(common_idx) == 0:
            # 如果没有重合日期，尝试向前填充
            trailing_div = trailing_div.reindex(val_df.index, method="ffill")
        else:
            trailing_div = trailing_div.reindex(val_df.index, method="ffill")

        market_cap = val_df["market_cap"]
        dy = trailing_div / market_cap

        if end_date:
            dy = dy[dy.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count:
            dy = dy.tail(count)
        return dy


@FactorRegistry.register("pledge_risk_score", aliases=["PLEDGE_RISK"])
class PledgeRiskScoreFactor(Factor):
    """股权质押风险评分因子。

    数据源: events cube (pledge, events_total_pledge_ratio)。
    """

    name = "pledge_risk_score"
    category = "events"
    description = "股权质押风险评分"
    detail = (
        "基于总质押比例评估风险：\n"
        "  score = min(1.0, pledge_ratio / 0.5)  # 50%以上为高风险\n"
        "值越高，质押风险越大"
    )
    error_policy = "tolerant"
    inputs = {"pledge_ratio": ("events", "events_total_pledge_ratio", "pledge")}

    def evaluate(self, ctx):
        return np.minimum(1.0, ctx["pledge_ratio"] / 0.5).astype(np.float32)


@FactorRegistry.register("restricted_unlock_impact", aliases=["UNLOCK_IMPACT"])
class RestrictedUnlockImpactFactor(ComputeFallbackFactor):
    """限售解禁冲击度因子。

    BLOCKED_BY_DATA: 需要 events/restricted cube (events_release_market_value) + valuation cube (circulating_market_cap) — 多源跨cube对齐暂走fallback。
    """

    name = "restricted_unlock_impact"
    category = "events"
    description = "限售解禁冲击度: 解禁市值 / 流通市值"
    detail = "值越高，潜在减持压力越大"
    error_policy = "tolerant"
    inputs = PHASE1_ANCHOR_CLOSE

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            df = self.data_source.get_restricted_release(symbol)
            if df is None or df.empty or "symbol" not in df.columns:
                return pd.Series(dtype=float)
            df = df[df["symbol"] == symbol]
            if df.empty or "release_market_value" not in df.columns:
                return pd.Series(dtype=float)
            val = df.set_index("release_date")["release_market_value"]
            try:
                val_df = self.data_source.get_valuation(symbol, end_date=end_date)
                if (
                    val_df is not None
                    and not val_df.empty
                    and "circulating_market_cap" in val_df.columns
                ):
                    circ_cap = val_df["circulating_market_cap"].iloc[-1]
                    if circ_cap > 0:
                        val = val / circ_cap
            except API_EXCEPTIONS:
                pass
            return val.sort_index().astype(float)
        except API_EXCEPTIONS:
            return pd.Series(dtype=float)


@FactorRegistry.register("performance_surprise", aliases=["PERF_SURPRISE"])
class PerformanceSurpriseFactor(Factor):
    """业绩超预期因子。

    数据源: events cube (forecast, events_change_ratio_lower, events_change_ratio_upper)。
    """

    name = "performance_surprise"
    category = "events"
    description = "业绩超预期: (实际增速 - 预告上限) / 预告范围"
    detail = "正值=超预期，负值=不及预期"
    error_policy = "tolerant"
    inputs = {
        "ratio_lower": ("events", "events_change_ratio_lower", "forecast"),
        "ratio_upper": ("events", "events_change_ratio_upper", "forecast"),
    }

    def evaluate(self, ctx):
        return ((ctx["ratio_upper"] + ctx["ratio_lower"]) / 2.0).astype(np.float32)


@FactorRegistry.register("repurchase_intensity", aliases=["REPO_INTENSITY"])
class RepurchaseIntensityFactor(ComputeFallbackFactor):
    """回购力度因子。

    BLOCKED_BY_DATA: 需要 events/repurchase cube (events_repurchase_amount) + valuation cube (circulating_market_cap) — 多源跨cube对齐暂走fallback。
    """

    name = "repurchase_intensity"
    category = "events"
    description = "回购力度: 回购金额 / 流通市值"
    detail = "值越高，公司对自身信心越强"
    error_policy = "tolerant"
    inputs = PHASE1_ANCHOR_CLOSE

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            df = self.data_source.get_repurchase_data(symbol)
            if df is None or df.empty:
                return pd.Series(dtype=float)

            if "repurchase_amount" in df.columns:
                amount = df["repurchase_amount"]
                if "announce_date" in df.columns:
                    amount.index = pd.to_datetime(df["announce_date"])
                try:
                    val_df = self.data_source.get_valuation(symbol, end_date=end_date)
                    if (
                        val_df is not None
                        and not val_df.empty
                        and "circulating_market_cap" in val_df.columns
                    ):
                        circ_cap = val_df["circulating_market_cap"].iloc[-1]
                        if circ_cap > 0:
                            amount = amount / circ_cap
                except API_EXCEPTIONS:
                    pass
                return amount.sort_index().astype(float)
            return pd.Series(dtype=float)
        except API_EXCEPTIONS:
            return pd.Series(dtype=float)


@FactorRegistry.register("audit_opinion_score", aliases=["AUDIT_OPINION"])
class AuditOpinionScoreFactor(Factor):
    """审计意见评分因子。

    数据源: events cube (audit, events_opinion_type)。

    NOTE: events_opinion_type 为数值编码（1=标准无保留, 0=保留, -1=否定/无法表示），
    直接透传即可。
    """

    name = "audit_opinion_score"
    category = "events"
    description = "审计意见评分: 标准无保留=1, 保留=0, 否定/无法表示=-1"
    detail = "衡量财务报告质量"
    error_policy = "tolerant"
    inputs = {"opinion": ("events", "events_opinion_type", "audit")}

    def evaluate(self, ctx):
        return ctx["opinion"].astype(np.float32)
