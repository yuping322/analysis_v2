"""
进阶新闻因子集（进阶因子组合器）

从 news_sentiment_daily 提供的情感列派生，通过 PanelContext broadcast 机制加载。
所有因子实现 compute_batch 向量化版本。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry


class _NewsFactorBase(FactorBase):
    """新闻因子基类，提供默认 compute 实现"""

    category = "news_v2"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)


def _ctx_batch(factor, symbols, end_date, start_date, _ctx, **kw):
    """标准 compute_batch 模板：创建/复用 PanelContext，返回 vec_to_wide 结果。"""
    from ._vectorize import get_or_create_ctx, vec_to_wide

    ctx = get_or_create_ctx(
        _ctx,
        symbols,
        end_date,
        start_date,
        factor.data_source,
        factor.min_history,
        **kw,
    )
    return ctx, vec_to_wide


# ── 辅助 ──
_BASE_KW = {"include_broadcast": True}
_ANALYST_KW = {"include_broadcast": True, "include_analyst": True}


# =====================================================================
# 2.1 ★ 事件分类因子 — 从情感列派生事件代理
# =====================================================================
# 利用 sentiment_mean(正/负/翻转)、news_volume(量)、positive_ratio(积极面)、
# source_count(源数)、sentiment_std(分歧度) 作为事件的时序代理


@FactorRegistry.register("evt_earnings_signal", aliases=["EVT_EARN"])
class EvtEarningsSignal(_NewsFactorBase):
    """业绩消息代理: sentiment_zscore 的 5d 绝对变化量"""

    name = "evt_earnings_signal"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 10

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        z = ctx.bcast("news_sentiment_zscore").astype(float)
        from analysis_v2.indicators.kernels.group_rolling import shift as _rshift

        z5 = _rshift(z, ctx.gl, 5)
        r = np.abs(z - z5)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("evt_restructuring_signal", aliases=["EVT_RESTR"])
class EvtRestructuringSignal(_NewsFactorBase):
    """重组消息代理: news_volume 突增 (burst > 2) 且 sentiment_std 高"""

    name = "evt_restructuring_signal"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 25

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        v = ctx.bcast("news_volume").astype(float)
        std = ctx.bcast("news_sentiment_std").astype(float)
        v20 = _rm(v, ctx.gl, 20, 5)
        burst = np.where(v20 > 0, v / v20, 0.0)
        r = np.where((burst > 2.0) & (std > 0.5), burst * std, 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("evt_dividend_signal", aliases=["EVT_DIV"])
class EvtDividendSignal(_NewsFactorBase):
    """分红消息代理: 积极面提升 (positive_ratio 的 5d-20d 差分)"""

    name = "evt_dividend_signal"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 25

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        pr = ctx.bcast("news_positive_ratio").astype(float)
        m5 = _rm(pr, ctx.gl, 5, 2)
        m20 = _rm(pr, ctx.gl, 20, 5)
        r = np.where((m5 - m20) > 0.1, m5 - m20, 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("evt_contract_signal", aliases=["EVT_CONTRACT"])
class EvtContractSignal(_NewsFactorBase):
    """合同订单代理: sentiment_mean 突升 + volume 中等 (1.5-3x)"""

    name = "evt_contract_signal"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 25

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_mean as _rm,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            shift as _rshift,
        )

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        v = ctx.bcast("news_volume").astype(float)
        v20 = _rm(v, ctx.gl, 20, 5)
        sm5 = _rshift(sm, ctx.gl, 5)
        burst = np.where(v20 > 0, v / v20, 0.0)
        r = np.where((burst > 1.5) & (burst < 3.0) & (sm > sm5), sm - sm5, 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("evt_rating_signal", aliases=["EVT_RATING"])
class EvtRatingSignal(_NewsFactorBase):
    """研报评级代理: sentiment_zscore 和 positive_ratio 同步上升"""

    name = "evt_rating_signal"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 10

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import shift as _rshift

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        z = ctx.bcast("news_sentiment_zscore").astype(float)
        pr = ctx.bcast("news_positive_ratio").astype(float)
        z5 = _rshift(z, ctx.gl, 5)
        pr5 = _rshift(pr, ctx.gl, 5)
        r = np.where((z > z5) & (pr > pr5), (z - z5) + (pr - pr5), 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("evt_insider_signal", aliases=["EVT_INSIDER"])
class EvtInsiderSignal(_NewsFactorBase):
    """增减持代理: sentiment_mean 急降 + volume 大爆发"""

    name = "evt_insider_signal"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 25

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_mean as _rm,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            shift as _rshift,
        )

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        v = ctx.bcast("news_volume").astype(float)
        v20 = _rm(v, ctx.gl, 20, 5)
        sm5 = _rshift(sm, ctx.gl, 5)
        burst = np.where(v20 > 0, v / v20, 0.0)
        r = np.where((burst > 2.0) & (sm < sm5 - 0.5), (sm5 - sm) * burst, 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("evt_regulatory_signal", aliases=["EVT_REGU"])
class EvtRegulatorySignal(_NewsFactorBase):
    """监管处罚代理: positive_ratio 急降 + sentiment_zscore < -1"""

    name = "evt_regulatory_signal"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 10

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import shift as _rshift

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        pr = ctx.bcast("news_positive_ratio").astype(float)
        z = ctx.bcast("news_sentiment_zscore").astype(float)
        pr5 = _rshift(pr, ctx.gl, 5)
        r = np.where((pr < pr5 - 0.2) & (z < -1.0), np.abs(z) * (pr5 - pr), 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("evt_policy_signal", aliases=["EVT_POLICY"])
class EvtPolicySignal(_NewsFactorBase):
    """政策消息代理: 行业级 coverage 提升 + sentiment 改善"""

    name = "evt_policy_signal"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 25

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        pr = ctx.bcast("news_positive_ratio").astype(float)
        v = ctx.bcast("news_volume").astype(float)
        v20 = _rm(v, ctx.gl, 20, 5)
        pr20 = _rm(pr, ctx.gl, 20, 5)
        burst = np.where(v20 > 0, v / v20, 0.0)
        r = np.where((burst > 1.5) & (pr > pr20), burst * (pr - pr20), 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("evt_capital_raising_signal", aliases=["EVT_CAP"])
class EvtCapitalRaisingSignal(_NewsFactorBase):
    """资本运作代理: 高分歧(high std) + 高量"""

    name = "evt_capital_raising_signal"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 25

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        v = ctx.bcast("news_volume").astype(float)
        std = ctx.bcast("news_sentiment_std").astype(float)
        v20 = _rm(v, ctx.gl, 20, 5)
        burst = np.where(v20 > 0, v / v20, 0.0)
        r = np.where(
            (burst > 1.5) & (std > np.nanpercentile(std, 75)), burst * std, 0.0
        )
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("evt_negative_composite", aliases=["EVT_NEG"])
class EvtNegativeComposite(_NewsFactorBase):
    """负面事件综合: 监管+内幕+质押代理的加权"""

    name = "evt_negative_composite"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 25

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_mean as _rm,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            shift as _rshift,
        )

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        v = ctx.bcast("news_volume").astype(float)
        pr = ctx.bcast("news_positive_ratio").astype(float)
        z = ctx.bcast("news_sentiment_zscore").astype(float)
        v20 = _rm(v, ctx.gl, 20, 5)
        burst = np.where(v20 > 0, v / v20, 0.0)
        pr5 = _rshift(pr, ctx.gl, 5)
        r = (
            np.where((pr < pr5 - 0.2) & (z < -1.0), np.abs(z), 0.0) * 0.5
            + np.where((burst > 2.0) & (sm < 0), abs(sm), 0.0) * 0.3
            + np.where(z < -1.5, abs(z), 0.0) * 0.2
        )
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


# =====================================================================
# 2.5 ☆ 公告事件专题因子 — 利用情感列时序变化代替公告正负
# =====================================================================


@FactorRegistry.register("announce_pos_trend", aliases=["ANN_POS_TREND"])
class AnnouncePosTrend(_NewsFactorBase):
    """正面公告趋势: positive_ratio 的10d均值(久期代理)"""

    name = "announce_pos_trend"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 15

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        pr = ctx.bcast("news_positive_ratio").astype(float)
        return v2w(
            _rm(pr, ctx.gl, 10, 3), ctx, symbols, start_date, self.name, **kwargs
        )


@FactorRegistry.register("announce_neg_burst", aliases=["ANN_NEG_BURST"])
class AnnounceNegBurst(_NewsFactorBase):
    """负面公告爆发: (1-positive_ratio)的5dzscore"""

    name = "announce_neg_burst"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 10

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_mean as _rm,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_std as _rs,
        )

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        pr = ctx.bcast("news_positive_ratio").astype(float)
        neg = 1.0 - pr
        m5 = _rm(neg, ctx.gl, 5, 2)
        s5 = _rs(neg, ctx.gl, 5, 2)
        z = np.where(s5 > 1e-8, (neg - m5) / s5, 0.0)
        return v2w(z, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("announce_good_bad_ratio", aliases=["ANN_GB"])
class AnnounceGoodBadRatio(_NewsFactorBase):
    """好坏比: positive_ratio/(1-positive_ratio)"""

    name = "announce_good_bad_ratio"
    category = "news_v2"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        pr = ctx.bcast("news_positive_ratio").astype(float)
        r = np.where(pr > 0, pr / (1.0 - pr + 1e-6), 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


# =====================================================================
# 2.3 ○ 研报目标价因子 — 从 analyst cache 获得
# =====================================================================


@FactorRegistry.register("analyst_target_upside", aliases=["ANA_TGT_UP"])
class AnalystTargetUpside(_NewsFactorBase):
    """目标价上行空间: mean(target_price)/close-1"""

    name = "analyst_target_upside"
    category = "news_v2"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_ANALYST_KW)
        tp = ctx.analyst("target_price").astype(float)
        close = ctx.close
        r = np.where((tp > 0) & (close > 0), tp / close - 1.0, 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("analyst_target_disp", aliases=["ANA_TGT_DISP"])
class AnalystTargetDisp(_NewsFactorBase):
    """目标价分歧: std/mean 60d"""

    name = "analyst_target_disp"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 65

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_mean as _rm,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_std as _rs,
        )

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_ANALYST_KW)
        tp = ctx.analyst("target_price").astype(float)
        m = _rm(tp, ctx.gl, 60, 10)
        s = _rs(tp, ctx.gl, 60, 10)
        r = np.where(m > 0, s / (m + 1e-8), 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("analyst_target_rev", aliases=["ANA_TGT_REV"])
class AnalystTargetRev(_NewsFactorBase):
    """目标价修正: 30d/60d mean - 1"""

    name = "analyst_target_rev"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 65

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_ANALYST_KW)
        tp = ctx.analyst("target_price").astype(float)
        m30 = _rm(tp, ctx.gl, 30, 5)
        m60 = _rm(tp, ctx.gl, 60, 10)
        r = np.where(m60 > 0, m30 / (m60 + 1e-8) - 1.0, 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


# =====================================================================
# 2.2 + 2.11 政策传导 + 板块深化因子 — 从 broadcast 的 industry 列派生
# =====================================================================


@FactorRegistry.register("policy_ind_benefit", aliases=["POL_IND_BEN"])
class PolicyIndBenefit(_NewsFactorBase):
    """政策受益分: 行业 coverage * sentiment (用 volume 和 pr 代理 coverage)"""

    name = "policy_ind_benefit"
    category = "news_v2"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        v = ctx.bcast("news_volume").astype(float)
        pr = ctx.bcast("news_positive_ratio").astype(float)
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        cov = np.where(v > 0, np.log1p(v) * pr, 0.0)
        r = np.where((cov > 0) & (sm != 0), cov * sm, 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("policy_ind_momentum", aliases=["POL_IND_MOM"])
class PolicyIndMomentum(_NewsFactorBase):
    """行业动量: sentiment_mean 20d-20d lag"""

    name = "policy_ind_momentum"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 40

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_mean as _rm,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            shift as _rshift,
        )

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        m20 = _rm(sm, ctx.gl, 20, 5)
        m20_prev = _rshift(m20, ctx.gl, 10)
        return v2w(m20 - m20_prev, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("policy_first_mention", aliases=["POL_FIRST"])
class PolicyFirstMention(_NewsFactorBase):
    """行业首次启动: sentiment_zscore 从 ≤0 转正"""

    name = "policy_first_mention"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 15

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import shift as _rshift

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        z = ctx.bcast("news_sentiment_zscore").astype(float)
        z10 = _rshift(z, ctx.gl, 10)
        r = np.where((z > 0.5) & (z10 <= 0.05), z, 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("ind_leading", aliases=["IND_LEAD"])
class IndLeading(_NewsFactorBase):
    """板块领先: zscore * pr"""

    name = "ind_leading"
    category = "news_v2"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        z = ctx.bcast("news_sentiment_zscore").astype(float)
        pr = ctx.bcast("news_positive_ratio").astype(float)
        r = np.where((pr > 0) & (z != 0), z * pr, 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("ind_heat_rank_change", aliases=["IND_HEAT_CHG"])
class IndHeatRankChange(_NewsFactorBase):
    """板块热度变化: volume 5d-20d"""

    name = "ind_heat_rank_change"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 25

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        v = ctx.bcast("news_volume").astype(float)
        m5 = _rm(v, ctx.gl, 5, 2)
        m20 = _rm(v, ctx.gl, 20, 5)
        return v2w(m5 - m20, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("ind_concept_cross", aliases=["IND_CONC"])
class IndConceptCross(_NewsFactorBase):
    """行业概念交叉: log1p(v) * pr"""

    name = "ind_concept_cross"
    category = "news_v2"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        v = ctx.bcast("news_volume").astype(float)
        pr = ctx.bcast("news_positive_ratio").astype(float)
        r = np.where((v > 0) & (pr > 0), np.log1p(v) * pr, 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("ind_pos_heat", aliases=["IND_POS_HEAT"])
class IndPosHeat(_NewsFactorBase):
    """板块积极热度: pr * log1p(v)"""

    name = "ind_pos_heat"
    category = "news_v2"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        pr = ctx.bcast("news_positive_ratio").astype(float)
        v = ctx.bcast("news_volume").astype(float)
        r = np.where((pr > 0) & (v > 0), pr * np.log1p(v), 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


# =====================================================================
# 2.7 ♥ 情感深化因子
# =====================================================================


@FactorRegistry.register("news_dispersion", aliases=["DISP"])
class NewsDispersion(_NewsFactorBase):
    """情感分歧: std / (abs(mean) + 1)"""

    name = "news_dispersion"
    category = "news_v2"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        std = ctx.bcast("news_sentiment_std").astype(float)
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        r = np.where(std > 0, std / (np.abs(sm) + 1.0), 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_consensus", aliases=["CONS"])
class NewsConsensus(_NewsFactorBase):
    """情感共识: abs(mean)/(std+1e-6)"""

    name = "news_consensus"
    category = "news_v2"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        std = ctx.bcast("news_sentiment_std").astype(float)
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        r = np.where(std > 1e-8, np.abs(sm) / (std + 1e-6), 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_acceleration", aliases=["ACCEL"])
class NewsAcceleration(_NewsFactorBase):
    """情感加速度: 5d-10d mean"""

    name = "news_acceleration"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 15

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        return v2w(
            _rm(sm, ctx.gl, 5, 2) - _rm(sm, ctx.gl, 10, 3),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("news_reversal_5d", aliases=["REV5D"])
class NewsReversal5d(_NewsFactorBase):
    """5d 反转幅度"""

    name = "news_reversal_5d"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 15

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import shift as _rshift

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        s5 = _rshift(sm, ctx.gl, 5)
        s10 = _rshift(sm, ctx.gl, 10)
        return v2w(
            (sm - s5) - (s5 - s10), ctx, symbols, start_date, self.name, **kwargs
        )


@FactorRegistry.register("news_extreme", aliases=["EXTREME"])
class NewsExtreme(_NewsFactorBase):
    """极端情感: abs(zscore) > 2"""

    name = "news_extreme"
    category = "news_v2"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        z = ctx.bcast("news_sentiment_zscore").astype(float)
        r = np.where(np.abs(z) > 2.0, z, 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_vol_decay", aliases=["VOL_DECAY"])
class NewsVolDecay(_NewsFactorBase):
    """量衰减: 今日/5d均值"""

    name = "news_vol_decay"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 10

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        v = ctx.bcast("news_volume").astype(float)
        m5 = _rm(v, ctx.gl, 5, 2)
        r = np.where(m5 > 0, v / m5, 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_vol_accel", aliases=["VOL_ACCEL"])
class NewsVolAccel(_NewsFactorBase):
    """量加速: 5d 均值 2 阶差分"""

    name = "news_vol_accel"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 15

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_mean as _rm,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            shift as _rshift,
        )

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        v = ctx.bcast("news_volume").astype(float)
        m5 = _rm(v, ctx.gl, 5, 2)
        d1 = m5 - _rshift(m5, ctx.gl, 5)
        return v2w(
            d1 - _rshift(d1, ctx.gl, 5), ctx, symbols, start_date, self.name, **kwargs
        )


@FactorRegistry.register("news_src_cnt_trend", aliases=["SRC_CNT"])
class NewsSrcCntTrend(_NewsFactorBase):
    """源数趋势: source_count 5d-20d"""

    name = "news_src_cnt_trend"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 25

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        sc = ctx.bcast("news_source_count").astype(float)
        return v2w(
            _rm(sc, ctx.gl, 5, 2) - _rm(sc, ctx.gl, 20, 5),
            ctx,
            symbols,
            start_date,
            self.name,
            **kwargs,
        )


@FactorRegistry.register("news_skew_proxy", aliases=["SKEW"])
class NewsSkewProxy(_NewsFactorBase):
    """情感偏度代理: mean/(std+1e-6)"""

    name = "news_skew_proxy"
    category = "news_v2"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        std = ctx.bcast("news_sentiment_std").astype(float)
        r = np.where(std > 1e-8, sm / (std + 1e-6), 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


# =====================================================================
# 2.8 ♠ 新闻 vs 价格背离因子（核心 alpha）
# =====================================================================


@FactorRegistry.register("np_sent_divergence", aliases=["NP_SENT"])
class NPSentDivergence(_NewsFactorBase):
    """情感vs价格: zscore>1 但5d涨<2%"""

    name = "np_sent_divergence"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 10

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import shift as _rshift

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        z = ctx.bcast("news_sentiment_zscore").astype(float)
        c = ctx.close
        c5 = _rshift(c, ctx.gl, 5)
        r5 = np.where(c5 > 0, c / c5 - 1.0, 0.0)
        r = np.where((z > 1.0) & (r5 < 0.02), r5, 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("np_vol_mismatch", aliases=["NP_VOL"])
class NPVolMismatch(_NewsFactorBase):
    """新闻量vs价格: 爆发>2x 但 3d涨<3%"""

    name = "np_vol_mismatch"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 25

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_mean as _rm,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            shift as _rshift,
        )

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        v = ctx.bcast("news_volume").astype(float)
        c = ctx.close
        v20 = _rm(v, ctx.gl, 20, 5)
        c3 = _rshift(c, ctx.gl, 3)
        r3 = np.where(c3 > 0, c / c3 - 1.0, 0.0)
        burst = np.where(v20 > 0, v / v20, 1.0)
        r = np.where((burst > 2.0) & (r3 < 0.03), r3, 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("np_heat_mismatch", aliases=["NP_HEAT"])
class NPHeatMismatch(_NewsFactorBase):
    """热度vs价格: vol趋势升但5d跌"""

    name = "np_heat_mismatch"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 25

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_mean as _rm,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            shift as _rshift,
        )

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        v = ctx.bcast("news_volume").astype(float)
        c = ctx.close
        v5 = _rm(v, ctx.gl, 5, 2)
        v20 = _rm(v, ctx.gl, 20, 5)
        c5 = _rshift(c, ctx.gl, 5)
        r5 = np.where(c5 > 0, c / c5 - 1.0, 0.0)
        r = np.where((v5 > v20) & (r5 < -0.02), r5, 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("np_good_priced", aliases=["NP_GOOD"])
class NPGPriced(_NewsFactorBase):
    """利好出尽: 30d pr>0.3 但5d|<1%"""

    name = "np_good_priced"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 35

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_mean as _rm,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            shift as _rshift,
        )

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        pr = ctx.bcast("news_positive_ratio").astype(float)
        c = ctx.close
        m30 = _rm(pr, ctx.gl, 30, 5)
        c5 = _rshift(c, ctx.gl, 5)
        r5 = np.where(c5 > 0, c / c5 - 1.0, 0.0)
        r = np.where((m30 > 0.3) & (np.abs(r5) < 0.01), -1.0, 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("np_bad_priced", aliases=["NP_BAD"])
class NPBadPriced(_NewsFactorBase):
    """利空出尽: 30d neg>0.3 但5d>-1%"""

    name = "np_bad_priced"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 35

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_mean as _rm,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            shift as _rshift,
        )

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        pr = ctx.bcast("news_positive_ratio").astype(float)
        c = ctx.close
        n30 = 1.0 - _rm(pr, ctx.gl, 30, 5)
        c5 = _rshift(c, ctx.gl, 5)
        r5 = np.where(c5 > 0, c / c5 - 1.0, 0.0)
        r = np.where((n30 > 0.3) & (r5 > -0.01), 1.0, 0.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


# =====================================================================
# 2.9 ♦ 时间衰减与漂移因子
# =====================================================================


@FactorRegistry.register("evt_drift_5d", aliases=["DRIFT5"])
class EvtDrift5d(_NewsFactorBase):
    """事件后 5d 漂移: 情感事件后收益"""

    name = "evt_drift_5d"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 10

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import shift as _rshift

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        c = ctx.close
        sm5 = _rshift(sm, ctx.gl, 5)
        c5 = _rshift(c, ctx.gl, 5)
        r5 = np.where(c5 > 0, c / c5 - 1.0, 0.0)
        pos = sm5 > 0.5
        neg = sm5 < -0.5
        r = np.where(pos, r5, 0.0)
        r = np.where(neg, -r5, r)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("evt_drift_20d", aliases=["DRIFT20"])
class EvtDrift20d(_NewsFactorBase):
    """事件后 20d 漂移"""

    name = "evt_drift_20d"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 25

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import shift as _rshift

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        c = ctx.close
        sm20 = _rshift(sm, ctx.gl, 20)
        c20 = _rshift(c, ctx.gl, 20)
        r20 = np.where(c20 > 0, c / c20 - 1.0, 0.0)
        pos = sm20 > 0.5
        neg = sm20 < -0.5
        r = np.where(pos, r20, 0.0)
        r = np.where(neg, -r20, r)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("evt_decay", aliases=["EDECAY"])
class EvtDecay(_NewsFactorBase):
    """事件衰减: 5d/20d sentiment_std 比"""

    name = "evt_decay"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 25

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import rolling_std as _rs

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        s5 = _rs(sm, ctx.gl, 5, 2)
        s20 = _rs(sm, ctx.gl, 20, 5)
        r = np.where(s20 > 1e-8, s5 / s20, 1.0)
        return v2w(r, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("trail_evt_30d", aliases=["TRAIL30"])
class TrailEvt30d(_NewsFactorBase):
    """30d 事件综合: sm * log1p(v) * (1+pr)的30d 均"""

    name = "trail_evt_30d"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 35

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        v = ctx.bcast("news_volume").astype(float)
        pr = ctx.bcast("news_positive_ratio").astype(float)
        raw = sm * np.log1p(np.where(v >= 0, v, 0.0)) * (1.0 + pr)
        return v2w(
            _rm(raw, ctx.gl, 30, 5), ctx, symbols, start_date, self.name, **kwargs
        )


@FactorRegistry.register("trail_evt_60d", aliases=["TRAIL60"])
class TrailEvt60d(_NewsFactorBase):
    """60d 事件综合"""

    name = "trail_evt_60d"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 65

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        v = ctx.bcast("news_volume").astype(float)
        pr = ctx.bcast("news_positive_ratio").astype(float)
        raw = sm * np.log1p(np.where(v >= 0, v, 0.0)) * (1.0 + pr)
        return v2w(
            _rm(raw, ctx.gl, 60, 10), ctx, symbols, start_date, self.name, **kwargs
        )


# =====================================================================
# 2.10 ♣ 多维复合因子 + 候选池评分
# =====================================================================


@FactorRegistry.register("mcomposite_score", aliases=["MCOMP"])
class MCompositeScore(_NewsFactorBase):
    """多事件加权: z(0.3) + burst(0.25) + fresh(0.15) + pr(0.15) + src(0.15)"""

    name = "mcomposite_score"
    category = "news_v2"
    error_policy = "tolerant"
    min_history = 25

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_mean as _rm,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_std as _rs,
        )

        ctx, v2w = _ctx_batch(self, symbols, end_date, start_date, _ctx, **_BASE_KW)
        z = ctx.bcast("news_sentiment_zscore").astype(float)
        v = ctx.bcast("news_volume").astype(float)
        pr = ctx.bcast("news_positive_ratio").astype(float)
        sc = ctx.bcast("news_source_count").astype(float)
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        v20 = _rm(v, ctx.gl, 20, 5)
        burst = np.where(v20 > 0, v / v20, 0.0)
        sm_std = _rs(sm, ctx.gl, 20, 5)
        fresh = np.where(sm_std > 1e-8, 1.0 / (sm_std + 1e-8), 0.0)
        score = (
            np.clip(z, -3, 3) * 0.3
            + np.clip(burst / 5.0, 0, 1) * 0.25
            + np.clip(fresh / 2.0, 0, 1) * 0.15
            + pr * 0.15
            + np.clip(np.log1p(sc) / 2.0, 0, 1) * 0.15
        )
        return v2w(score, ctx, symbols, start_date, self.name, **kwargs)


__all__ = [
    k
    for k, v in list(locals().items())
    if isinstance(v, type) and issubclass(v, FactorBase) and v is not FactorBase
]
