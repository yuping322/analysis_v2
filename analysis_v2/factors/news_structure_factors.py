"""
政策传导 + 研报目标价 + 板块深化因子 (category=news_v2)
"""

from __future__ import annotations

import numpy as np

from .base import FactorRegistry, VectorizedFactorBase

# ============================================================
# 2.2.1-6 政策传导链因子
# ============================================================


@FactorRegistry.register("policy_industry_beneficiary", aliases=["POLICY_IND_BENEFIT"])
class PolicyIndustryBeneficiary(VectorizedFactorBase):
    name = "policy_industry_beneficiary"
    category = "news_v2"
    description = (
        "政策受益行业: 个股所属行业的 industry_news_coverage * sentiment_zscore_mean"
    )
    detail = "行业被政策新闻覆盖多 + 情感强 → 政策受益标的"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from ._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        cov = ctx.bcast("industry_coverage_ratio").astype(float)
        zsm = ctx.bcast("industry_sentiment_mean").astype(float)
        result = np.where((cov > 0) & (zsm != 0), cov * zsm, 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("policy_industry_momentum", aliases=["POLICY_IND_MOM"])
class PolicyIndustryMomentum(VectorizedFactorBase):
    name = "policy_industry_momentum"
    category = "news_v2"
    description = "政策行业动量: 行业的 sentiment_zscore_mean 时间差分 (20日滚动)"
    detail = "政策行业动量"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_mean as _rm,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            shift as _rshift,
        )

        from ._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        zsm = ctx.bcast("industry_sentiment_mean").astype(float)
        m20 = _rm(zsm, ctx.gl, 20, 5).to_numpy(dtype=float)
        m20_prev = _rshift(m20, ctx.gl, 5).to_numpy(dtype=float)
        result = m20 - m20_prev
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "policy_industry_first_mention", aliases=["POLICY_FIRST_MENTION"]
)
class PolicyIndustryFirstMention(VectorizedFactorBase):
    name = "policy_industry_first_mention"
    category = "news_v2"
    description = "行业首次启动: 行业 sentiment 从 0 或负转正 且 coverage < 0.3"
    detail = "政策刚刚开始覆盖的行业"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import (
            shift as _rshift,
        )

        from ._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        zsm = ctx.bcast("industry_sentiment_mean").astype(float)
        cov = ctx.bcast("industry_coverage_ratio").astype(float)
        # 看过去 10 天是否情感从低到高
        zsm_10 = _rshift(zsm, ctx.gl, 10).to_numpy(dtype=float)
        result = np.where((zsm > 0) & (zsm_10 <= 0.05) & (cov < 0.3), zsm, 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("policy_ind_breadth_momentum", aliases=["POLICY_IND_BREADTH"])
class PolicyIndBreadthMomentum(VectorizedFactorBase):
    name = "policy_ind_breadth_momentum"
    category = "news_v2"
    description = "行业广度动量: industry_positive_ratio 的 5d-20d 差分"
    detail = "行业积极面提升"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        from ._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        pr = ctx.bcast("industry_positive_ratio").astype(float)
        m5 = _rm(pr, ctx.gl, 5, 2).to_numpy(dtype=float)
        m20 = _rm(pr, ctx.gl, 20, 5).to_numpy(dtype=float)
        return vec_to_wide(m5 - m20, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("concept_heat_trend", aliases=["CONCEPT_HEAT_TREND"])
class ConceptHeatTrend(VectorizedFactorBase):
    name = "concept_heat_trend"
    category = "news_v2"
    description = "概念热度趋势: concept_heat 的 5d - 20d 差分"
    detail = "新概念萌芽早期信号"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        from ._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        ch = (
            ctx.bcast("concept_heat").astype(float)
            if hasattr(ctx.bcast, "__call__")
            else np.array([0.0])
        )
        try:
            ch = ctx.bcast("concept_heat").astype(float)
        except Exception:
            return vec_to_wide(
                np.zeros((1, len(symbols))),
                ctx,
                symbols,
                start_date,
                self.name,
                **kwargs,
            )
        m5 = _rm(ch, ctx.gl, 5, 2).to_numpy(dtype=float)
        m20 = _rm(ch, ctx.gl, 20, 5).to_numpy(dtype=float)
        return vec_to_wide(m5 - m20, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("concept_sentiment_trend", aliases=["CONCEPT_SENT_TREND"])
class ConceptSentimentTrend(VectorizedFactorBase):
    name = "concept_sentiment_trend"
    category = "news_v2"
    description = "概念情感趋势: concept_sentiment 的 5d - 20d 差分"
    detail = "概念情感走向"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        from ._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        try:
            cs = ctx.bcast("concept_sentiment").astype(float)
        except Exception:
            return vec_to_wide(
                np.zeros((1, len(symbols))),
                ctx,
                symbols,
                start_date,
                self.name,
                **kwargs,
            )
        m5 = _rm(cs, ctx.gl, 5, 2).to_numpy(dtype=float)
        m20 = _rm(cs, ctx.gl, 20, 5).to_numpy(dtype=float)
        return vec_to_wide(m5 - m20, ctx, symbols, start_date, self.name, **kwargs)


# ============================================================
# 2.3.1-3 研报目标价空间因子
# ============================================================


@FactorRegistry.register("analyst_target_upside", aliases=["ANALYST_TARGET_UP"])
class AnalystTargetUpside(VectorizedFactorBase):
    name = "analyst_target_upside"
    category = "news_v2"
    description = "研报目标价上升空间: mean(target_price) / close - 1"
    detail = "机构一致目标价的预期涨幅"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from ._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_analyst=True,
            **kwargs,
        )
        tp = ctx.analyst("target_price").astype(float)
        close = ctx.daily_sorted("close").to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where((tp > 0) & (close > 0), tp / close - 1.0, 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("analyst_target_dispersion", aliases=["ANALYST_TARGET_DISP"])
class AnalystTargetDispersion(VectorizedFactorBase):
    name = "analyst_target_dispersion"
    category = "news_v2"
    description = "目标价分歧度: target_price 的 CV (std/mean)"
    detail = "机构分歧越大 → 不确定性越高"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_mean as _rm,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_std as _rs,
        )

        from ._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_analyst=True,
            **kwargs,
        )
        tp = ctx.analyst("target_price").astype(float)
        tp_m = _rm(tp, ctx.gl, 60, 5).to_numpy(dtype=float)
        tp_s = _rs(tp, ctx.gl, 60, 5).to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(tp_m > 0, tp_s / (tp_m + 1e-8), 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("analyst_target_revision", aliases=["ANALYST_TARGET_REV"])
class AnalystTargetRevision(VectorizedFactorBase):
    name = "analyst_target_revision"
    category = "news_v2"
    description = "目标价修正: 30d mean(target_price) / 60d mean(target_price) - 1"
    detail = "机构近期调高/调低目标价方向"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        from ._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            include_analyst=True,
            **kwargs,
        )
        tp = ctx.analyst("target_price").astype(float)
        m30 = _rm(tp, ctx.gl, 30, 5).to_numpy(dtype=float)
        m60 = _rm(tp, ctx.gl, 60, 5).to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(m60 > 0, m30 / (m60 + 1e-8) - 1.0, 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ============================================================
# 2.5.1-3 公告事件因子 (正负面区分)
# ============================================================


@FactorRegistry.register("announcement_positive_ratio", aliases=["ANNOUNCE_POS"])
class AnnouncementPositiveRatio(VectorizedFactorBase):
    name = "announcement_positive_ratio"
    category = "news_v2"
    description = "正面公告占比: 正面公告数 / 30d 总公告数"
    detail = "以 positive_ratio 为代理"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from ._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        pr = ctx.bcast("news_positive_ratio").astype(float)
        return vec_to_wide(pr, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("announcement_good_bad_ratio", aliases=["ANNOUNCE_GB_RATIO"])
class AnnouncementGoodBadRatio(VectorizedFactorBase):
    name = "announcement_good_bad_ratio"
    category = "news_v2"
    description = "公告好坏比: positive_ratio / (1 - positive_ratio + 1e-6)"
    detail = "> 1 表示正面多于负面"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from ._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        pr = ctx.bcast("news_positive_ratio").astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(pr > 0, pr / (1.0 - pr + 1e-6), 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("announcement_negative_burst", aliases=["ANNOUNCE_NEG_BURST"])
class AnnouncementNegativeBurst(VectorizedFactorBase):
    name = "announcement_negative_burst"
    category = "news_v2"
    description = "负面公告爆发: (1 - positive_ratio) 的 5d 滚动 zscore"
    detail = "负面公告异常增加"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_mean as _rm,
        )
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_std as _rs,
        )

        from ._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        pr = ctx.bcast("news_positive_ratio").astype(float)
        neg = 1.0 - pr
        m5 = _rm(neg, ctx.gl, 5, 2).to_numpy(dtype=float)
        s5 = _rs(neg, ctx.gl, 5, 2).to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(s5 > 1e-8, (neg - m5) / (s5 + 1e-8), 0.0)
        return vec_to_wide(z, ctx, symbols, start_date, self.name, **kwargs)


# ============================================================
# 2.11.1-8 板块深化因子
# ============================================================


@FactorRegistry.register("industry_event_density", aliases=["IND_EVENT_DENSITY"])
class IndustryEventDensity(VectorizedFactorBase):
    name = "industry_event_density"
    category = "news_v2"
    description = "板块事件密度: 行业 stock_count / 行业覆盖度"
    detail = "行业事件密度"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from ._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        cov = ctx.bcast("industry_coverage_ratio").astype(float)
        sm = ctx.bcast("industry_sentiment_mean").astype(float)
        result = np.where(cov > 0, sm * cov, 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("industry_leading_signal", aliases=["IND_LEADING"])
class IndustryLeadingSignal(VectorizedFactorBase):
    name = "industry_leading_signal"
    category = "news_v2"
    description = "板块领先信号: 综合 sentiment_zscore_mean * coverage_ratio"
    detail = "综合领先信号"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from ._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        cov = ctx.bcast("industry_coverage_ratio").astype(float)
        zsm = ctx.bcast("industry_sentiment_mean").astype(float)
        result = np.where((cov > 0) & (zsm != 0), zsm * cov, 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("industry_heat_rank_change", aliases=["IND_HEAT_RANK_CHG"])
class IndustryHeatRankChange(VectorizedFactorBase):
    name = "industry_heat_rank_change"
    category = "news_v2"
    description = "行业热度排名变化: coverage_ratio 排名变化"
    detail = "行业热度相对提升"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import shift as _rshift

        from ._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        cov = ctx.bcast("industry_coverage_ratio").astype(float)
        cov_prev = _rshift(cov, ctx.gl, 5).to_numpy(dtype=float)
        result = cov - cov_prev
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("industry_concept_cross", aliases=["IND_CONCEPT_CROSS"])
class IndustryConceptCross(VectorizedFactorBase):
    name = "industry_concept_cross"
    category = "news_v2"
    description = "行业+概念交叉热度: 行业覆盖度 * 概念热度"
    detail = "同时受益于行业新闻覆盖和概念热度的个股"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from ._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        cov = ctx.bcast("industry_coverage_ratio").astype(float)
        try:
            ch = ctx.bcast("concept_heat").astype(float)
        except Exception:
            ch = np.zeros_like(cov)
        result = np.where((cov > 0) & (ch > 0), cov * np.log1p(ch), 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("industry_positive_heat", aliases=["IND_POS_HEAT"])
class IndustryPositiveHeat(VectorizedFactorBase):
    name = "industry_positive_heat"
    category = "news_v2"
    description = "板块积极热度: industry_positive_ratio * industry_coverage_ratio"
    detail = "行业积极情绪+覆盖度综合"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from ._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        pr = ctx.bcast("industry_positive_ratio").astype(float)
        cov = ctx.bcast("industry_coverage_ratio").astype(float)
        result = np.where((pr > 0) & (cov > 0), pr * cov, 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


__all__ = [
    "AnalystTargetDispersion",
    "AnalystTargetRevision",
    "AnalystTargetUpside",
    "AnnouncementGoodBadRatio",
    "AnnouncementNegativeBurst",
    "AnnouncementPositiveRatio",
    "ConceptHeatTrend",
    "ConceptSentimentTrend",
    "IndustryConceptCross",
    "IndustryEventDensity",
    "IndustryHeatRankChange",
    "IndustryLeadingSignal",
    "IndustryPositiveHeat",
    "PolicyIndBreadthMomentum",
    "PolicyIndustryBeneficiary",
    "PolicyIndustryFirstMention",
    "PolicyIndustryMomentum",
]
