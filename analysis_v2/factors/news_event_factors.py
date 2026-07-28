"""
分层新闻事件因子 (category=news_v2)

基于 news_sentiment_daily / industry_news_sentiment / concept_sentiment 派生，
不依赖原始新闻文本（因为 stock_news / news_flash 未缓存）。

核心思路：
  1. 从已有的 5 列（sentiment_mean, sentiment_std, news_volume,
     positive_ratio, source_count, sentiment_zscore）提炼更多信号
  2. 在 compute_batch 中用向量化面板计算
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import FactorRegistry, VectorizedFactorBase

# ============================================================
# 辅助: 从已有因子加载面板数据
# ============================================================

_FACTOR_SOURCE_MAP = {
    "news_sentiment_mean": "_news_sentiment_mean",
    "news_sentiment_std": "_news_sentiment_std",
    "news_volume": "_news_volume",
    "news_positive_ratio": "_news_positive_ratio",
    "news_source_count": "_news_source_count",
    "news_sentiment_zscore": "_news_sentiment_zscore",
    "stock_hot_rank": "_stock_hot_rank",
    "industry_sentiment_mean": "_industry_sentiment_mean",
    "industry_coverage_ratio": "_industry_coverage_ratio",
    "industry_positive_ratio": "_industry_positive_ratio",
    "concept_heat": "_concept_heat",
    "concept_sentiment": "_concept_sentiment",
}


def _get_trading_dates_300(end_date, start_date):
    """获取 300 个交易日左右的日期序列"""

    if end_date is None:
        end_date = pd.Timestamp.today().strftime("%Y-%m-%d")
    if start_date is None:
        start_date = (pd.Timestamp(end_date) - pd.DateOffset(days=600)).strftime(
            "%Y-%m-%d"
        )
    return pd.bdate_range(start_date, end_date)


# ============================================================
# 2.1.1 事件计数因子 — 从 news_sentiment_daily 派生
# ============================================================


@FactorRegistry.register("news_alert_count", aliases=["NEWS_ALERT_CNT"])
class NewsAlertCount(VectorizedFactorBase):
    name = "news_alert_count"
    category = "news_v2"
    description = "新闻关注度: news_volume 排名 (横截面横分位数)"
    detail = "越高 = 当日越受新闻关注"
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
        vol = ctx.bcast("news_volume")
        result = np.where(vol >= 0, np.log1p(vol), 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_positive_strength", aliases=["NEWS_POS_STR"])
class NewsPositiveStrength(VectorizedFactorBase):
    name = "news_positive_strength"
    category = "news_v2"
    description = "正面强度: sentiment_mean * positive_ratio"
    detail = "同时考虑情感强度和积极面比例"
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
        sm = ctx.bcast("news_sentiment_mean")
        pr = ctx.bcast("news_positive_ratio")
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where((sm != 0) & (pr >= 0), sm * pr, 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_negative_strength", aliases=["NEWS_NEG_STR"])
class NewsNegativeStrength(VectorizedFactorBase):
    name = "news_negative_strength"
    category = "news_v2"
    description = "负面强度: sentiment_mean * (1 - positive_ratio)"
    detail = "负面情感 x 负面占比"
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
        sm = ctx.bcast("news_sentiment_mean")
        pr = ctx.bcast("news_positive_ratio")
        with np.errstate(divide="ignore", invalid="ignore"):
            neg_ratio = 1.0 - pr
            result = np.where((sm < 0) & (neg_ratio >= 0), abs(sm) * neg_ratio, 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register(
    "news_sentiment_volatility_extreme", aliases=["NEWS_VOL_EXTREME"]
)
class NewsSentimentVolExtreme(VectorizedFactorBase):
    name = "news_sentiment_volatility_extreme"
    category = "news_v2"
    description = "情感极端波动: sentiment_std 3d 滚动 zscore"
    detail = "情感分歧度突然放大 → 重大信息博弈"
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
        std = ctx.bcast("news_sentiment_std")
        m3 = _rm(std, ctx.gl, 3, 1).to_numpy(dtype=float)
        s3 = _rs(std, ctx.gl, 3, 1).to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(s3 > 1e-8, (std - m3) / s3, 0.0)
        return vec_to_wide(z, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_volume_anomaly", aliases=["NEWS_VOL_ANOM"])
class NewsVolumeAnomaly(VectorizedFactorBase):
    name = "news_volume_anomaly"
    category = "news_v2"
    description = "新闻量异常: news_volume 的 20d zscore"
    detail = "新闻关注度的横截面异常信号"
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
        vol = ctx.bcast("news_volume").astype(float)
        m20 = _rm(vol, ctx.gl, 20, 5).to_numpy(dtype=float)
        s20 = _rs(vol, ctx.gl, 20, 5).to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(s20 > 1e-8, (vol - m20) / (s20 + 1e-8), 0.0)
        return vec_to_wide(z, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_source_diversity", aliases=["NEWS_SRC_DIV"])
class NewsSourceDiversity(VectorizedFactorBase):
    name = "news_source_diversity"
    category = "news_v2"
    description = "新闻源多样性: source_count / log1p(news_volume)"
    detail = "同样新闻量下源越多 → 共识度越高"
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
        sc = ctx.bcast("news_source_count").astype(float)
        nv = ctx.bcast("news_volume").astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(nv > 0, sc / np.log1p(nv), 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_consensus_break", aliases=["NEWS_CONSENSUS_BREAK"])
class NewsConsensusBreak(VectorizedFactorBase):
    name = "news_consensus_break"
    category = "news_v2"
    description = "共识破裂: sentiment_std 突增且 sentiment_mean 下跌"
    detail = "分歧加大且方向变坏 → 风险信号"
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
        std = ctx.bcast("news_sentiment_std").astype(float)
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        std_ma5 = _rm(std, ctx.gl, 5, 2).to_numpy(dtype=float)
        sm_ma5 = _rm(sm, ctx.gl, 5, 2).to_numpy(dtype=float)
        std_diff = std - std_ma5
        sm_diff = sm - sm_ma5
        # 同时满足：std 上升 + sentiment 下降
        result = np.where(
            (std_diff > 0) & (sm_diff < 0), abs(std_diff) * abs(sm_diff), 0.0
        )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_regulatory_warning", aliases=["NEWS_REG_WARN"])
class NewsRegulatoryWarning(VectorizedFactorBase):
    name = "news_regulatory_warning"
    category = "news_v2"
    description = "监管预警: sentiment_zscore < -1.5 且 source_count <= 1"
    detail = "负面情感仅来自单一源 → 可能是单一消息冲击"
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
        zs = ctx.bcast("news_sentiment_zscore").astype(float)
        sc = ctx.bcast("news_source_count").astype(float)
        result = np.where((zs < -1.5) & (sc <= 1), -1.0 * abs(zs), 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_positive_ratio_trend", aliases=["NEWS_POS_RATIO_TREND"])
class NewsPositiveRatioTrend(VectorizedFactorBase):
    name = "news_positive_ratio_trend"
    category = "news_v2"
    description = "积极面趋势: positive_ratio 的 10d - 30d 均值差"
    detail = "积极面比例的趋势动量"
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
        pr = ctx.bcast("news_positive_ratio").astype(float)
        m10 = _rm(pr, ctx.gl, 10, 3).to_numpy(dtype=float)
        m30 = _rm(pr, ctx.gl, 30, 5).to_numpy(dtype=float)
        return vec_to_wide(m10 - m30, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_volume_momentum", aliases=["NEWS_VOL_MOM"])
class NewsVolumeMomentum(VectorizedFactorBase):
    name = "news_volume_momentum"
    category = "news_v2"
    description = "新闻量动量: news_volume 的 5d - 20d 均值差"
    detail = "新闻量的加速度"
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
        vol = ctx.bcast("news_volume").astype(float)
        m5 = _rm(vol, ctx.gl, 5, 2).to_numpy(dtype=float)
        m20 = _rm(vol, ctx.gl, 20, 5).to_numpy(dtype=float)
        return vec_to_wide(m5 - m20, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_sentiment_reversal", aliases=["NEWS_SENT_REV"])
class NewsSentimentReversal(VectorizedFactorBase):
    name = "news_sentiment_reversal"
    category = "news_v2"
    description = "情感突变: 3d 内从正到负或从负到正的翻转"
    detail = "极端翻转信号"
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
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        s1 = _rshift(sm, ctx.gl, 1).to_numpy(dtype=float)
        s2 = _rshift(sm, ctx.gl, 2).to_numpy(dtype=float)
        s3 = _rshift(sm, ctx.gl, 3).to_numpy(dtype=float)
        positive_any = (s1 > 0) | (s2 > 0) | (s3 > 0)
        negative_any = (s1 < 0) | (s2 < 0) | (s3 < 0)
        current_positive = sm > 0
        current_negative = sm < 0
        result = np.where(
            (negative_any & current_positive) | (positive_any & current_negative),
            abs(sm),
            0.0,
        )
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_composite_attention", aliases=["NEWS_COMP_ATTN"])
class NewsCompositeAttention(VectorizedFactorBase):
    name = "news_composite_attention"
    category = "news_v2"
    description = (
        "综合关注度: log1p(volume) * (1 + source_count) * (1 + abs(sentiment_mean))"
    )
    detail = "高关注 + 高情感强度"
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
        nv = ctx.bcast("news_volume").astype(float)
        sc = ctx.bcast("news_source_count").astype(float)
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        result = np.log1p(nv) * (1.0 + sc) * (1.0 + np.abs(sm))
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_sentiment_decay_accel", aliases=["NEWS_DECAY_ACCEL"])
class NewsSentimentDecayAccel(VectorizedFactorBase):
    name = "news_sentiment_decay_accel"
    category = "news_v2"
    description = "情感衰减加速度: 5d sentiment_mean 的 2 阶差分"
    detail = "情感变化的加速度（正=加速好转, 负=加速恶化）"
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
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        m5 = _rm(sm, ctx.gl, 5, 2).to_numpy(dtype=float)
        m5_1 = _rshift(m5, ctx.gl, 5).to_numpy(dtype=float)
        m5_2 = _rshift(m5, ctx.gl, 10).to_numpy(dtype=float)
        d1 = m5 - m5_1
        d2 = m5_1 - m5_2
        result = d1 - d2
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


__all__ = [
    "NewsAlertCount",
    "NewsCompositeAttention",
    "NewsConsensusBreak",
    "NewsNegativeStrength",
    "NewsPositiveRatioTrend",
    "NewsPositiveStrength",
    "NewsRegulatoryWarning",
    "NewsSentimentDecayAccel",
    "NewsSentimentReversal",
    "NewsSentimentVolExtreme",
    "NewsSourceDiversity",
    "NewsVolumeAnomaly",
    "NewsVolumeMomentum",
]
