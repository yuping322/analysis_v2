"""
新闻情感深化 + 新闻vs价格背离 + 漂移 + 复合因子 (category=news_v2)

所有因子通过 compute_batch 使用向量化面板计算。
"""

from __future__ import annotations

import numpy as np

from .base import FactorRegistry, VectorizedFactorBase

# ============================================================
# 2.7.x 情感深化因子 (9 个)
# ============================================================


@FactorRegistry.register("news_sentiment_dispersion", aliases=["NEWS_SENT_DISP"])
class NewsSentimentDispersion(VectorizedFactorBase):
    name = "news_sentiment_dispersion"
    category = "news_v2"
    description = "情感分歧度: sentiment_std / (abs(sentiment_mean) + 1)"
    detail = "高分歧 + 低绝对情感 → 市场未形成共识"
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
        std = ctx.bcast("news_sentiment_std").astype(float)
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(std > 0, std / (np.abs(sm) + 1.0), 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_sentiment_consensus", aliases=["NEWS_SENT_CONSENSUS"])
class NewsSentimentConsensus(VectorizedFactorBase):
    name = "news_sentiment_consensus"
    category = "news_v2"
    description = "情感共识度: abs(sentiment_mean) / (sentiment_std + 1e-6)"
    detail = "高共识 → 信号可靠性高"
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
        std = ctx.bcast("news_sentiment_std").astype(float)
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(std > 0, np.abs(sm) / (std + 1e-6), 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_sentiment_acceleration_10d", aliases=["NEWS_SENT_ACCEL"])
class NewsSentimentAcceleration(VectorizedFactorBase):
    name = "news_sentiment_acceleration_10d"
    category = "news_v2"
    description = "情感加速度: 5d均值 - 10d均值 (二阶导代理)"
    detail = "情感加速好转 (正) 或加速恶化 (负)"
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
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        m5 = _rm(sm, ctx.gl, 5, 2).to_numpy(dtype=float)
        m10 = _rm(sm, ctx.gl, 10, 3).to_numpy(dtype=float)
        return vec_to_wide(m5 - m10, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_sentiment_reversal_5d", aliases=["NEWS_SENT_REV_5D"])
class NewsSentimentReversal5d(VectorizedFactorBase):
    name = "news_sentiment_reversal_5d"
    category = "news_v2"
    description = "5d 情感反转幅度: 5d 前到现在的最大正变负"
    detail = "情感完全翻转的幅度"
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
        sm_5 = _rshift(sm, ctx.gl, 5).to_numpy(dtype=float)
        sm_10 = _rshift(sm, ctx.gl, 10).to_numpy(dtype=float)
        result = (sm - sm_5) - (sm_5 - sm_10)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_sentiment_extreme", aliases=["NEWS_SENT_EXTREME"])
class NewsSentimentExtreme(VectorizedFactorBase):
    name = "news_sentiment_extreme"
    category = "news_v2"
    description = "情感极端警告: abs(sentiment_zscore) > 2 时的值"
    detail = "显著情绪偏离"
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
        z = ctx.bcast("news_sentiment_zscore").astype(float)
        result = np.where(np.abs(z) > 2.0, z, 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_volume_decay", aliases=["NEWS_VOL_DECAY"])
class NewsVolumeDecay(VectorizedFactorBase):
    name = "news_volume_decay"
    category = "news_v2"
    description = "新闻量衰减率: 今日量 / 5日均量"
    detail = "爆发后快速衰减=事件影响短期; 持续高位=重大事件"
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
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(m5 > 0, vol / (m5 + 1e-6), 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_volume_acceleration", aliases=["NEWS_VOL_ACCEL"])
class NewsVolumeAcceleration(VectorizedFactorBase):
    name = "news_volume_acceleration"
    category = "news_v2"
    description = "新闻量加速度: 5d均值差分 (二阶导)"
    detail = "新闻量加速放大"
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
        vol = ctx.bcast("news_volume").astype(float)
        m5 = _rm(vol, ctx.gl, 5, 2).to_numpy(dtype=float)
        m5_5 = _rshift(m5, ctx.gl, 5).to_numpy(dtype=float)
        d1 = m5 - m5_5
        d1_5 = _rshift(d1, ctx.gl, 5).to_numpy(dtype=float)
        result = d1 - d1_5
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_source_count_trend", aliases=["NEWS_SRC_CNT_TREND"])
class NewsSourceCountTrend(VectorizedFactorBase):
    name = "news_source_count_trend"
    category = "news_v2"
    description = "新闻源数趋势: source_count 的 5d - 20d 均值差"
    detail = "源数增加=多方报道"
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
        sc = ctx.bcast("news_source_count").astype(float)
        m5 = _rm(sc, ctx.gl, 5, 2).to_numpy(dtype=float)
        m20 = _rm(sc, ctx.gl, 20, 5).to_numpy(dtype=float)
        return vec_to_wide(m5 - m20, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_sentiment_skew_proxy", aliases=["NEWS_SENT_SKEW"])
class NewsSentimentSkew(VectorizedFactorBase):
    name = "news_sentiment_skew_proxy"
    category = "news_v2"
    description = "情感偏度代理: sentiment_mean / (sentiment_std + 1e-6)"
    detail = "衡量单只股票所有新闻情感分布的偏度"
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
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        std = ctx.bcast("news_sentiment_std").astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(std > 1e-8, sm / (std + 1e-6), 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ============================================================
# 2.8.x 新闻 vs 价格背离因子 (6 个)
# ============================================================


@FactorRegistry.register("news_price_sent_divergence", aliases=["NP_SENT_DIV"])
class NewsPriceSentimentDivergence(VectorizedFactorBase):
    name = "news_price_sent_divergence"
    category = "news_v2"
    description = "新闻vs价格背离: 情感高但 5d 涨幅低 → 未充分定价"
    detail = "(核心 alpha) sentiment_zscore 高但股价 5d 涨幅低于中位数"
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
        z = ctx.bcast("news_sentiment_zscore").astype(float)
        close = ctx.daily_sorted("close").to_numpy(dtype=float)
        close_5 = _rshift(close, ctx.gl, 5).to_numpy(dtype=float)
        ret_5d = np.where(close_5 > 0, close / close_5 - 1.0, 0.0)
        # 情感高但股价不涨 = divergence
        high_sent = z > 1.0
        low_ret = ret_5d < 0.02
        result = np.where(high_sent & low_ret, ret_5d, 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_price_vol_mismatch", aliases=["NP_VOL_MISMATCH"])
class NewsPriceVolumeMismatch(VectorizedFactorBase):
    name = "news_price_vol_mismatch"
    category = "news_v2"
    description = "新闻量vs价格锚定: 新闻爆发但 3d 涨幅超 5% → 已定价"
    detail = "新闻刚爆发 + 股价未大涨 → 反应不充分"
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
        vol = ctx.bcast("news_volume").astype(float)
        close = ctx.daily_sorted("close").to_numpy(dtype=float)
        close_3 = _rshift(close, ctx.gl, 3).to_numpy(dtype=float)
        ret_3d = np.where(close_3 > 0, close / close_3 - 1.0, 0.0)
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        vol_ma20 = _rm(vol, ctx.gl, 20, 5).to_numpy(dtype=float)
        burst = np.where(vol_ma20 > 0, vol / (vol_ma20 + 1e-6), 1.0)
        mismatch = np.where((burst > 2.0) & (ret_3d < 0.03), ret_3d, 0.0)
        return vec_to_wide(mismatch, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_price_heat_mismatch", aliases=["NP_HEAT_MISMATCH"])
class NewsPriceHeatMismatch(VectorizedFactorBase):
    name = "news_price_heat_mismatch"
    category = "news_v2"
    description = "热度vs价格: 热度提升但股价下跌"
    detail = "高关注但价格不涨/反跌 → 散户接盘风险"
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
        vol = ctx.bcast("news_volume").astype(float)
        close = ctx.daily_sorted("close").to_numpy(dtype=float)
        vol_ma5 = _rm(vol, ctx.gl, 5, 2).to_numpy(dtype=float)
        vol_ma20 = _rm(vol, ctx.gl, 20, 5).to_numpy(dtype=float)
        close_5 = _rshift(close, ctx.gl, 5).to_numpy(dtype=float)
        ret_5d = np.where(close_5 > 0, close / close_5 - 1.0, 0.0)
        heat_up = vol_ma5 > vol_ma20
        price_down = ret_5d < -0.02
        result = np.where(heat_up & price_down, ret_5d, 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_analyst_up_lag", aliases=["NP_ANALYST_LAG"])
class NewsAnalystUpgradeLag(VectorizedFactorBase):
    name = "news_analyst_up_lag"
    category = "news_v2"
    description = "研报上调滞后: 评级上升但股价没跟"
    detail = "机构看多但市场未反应"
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
            include_analyst=True,
            **kwargs,
        )
        rat = ctx.analyst("rating_score").astype(float)
        close = ctx.daily_sorted("close").to_numpy(dtype=float)
        rat_prev = _rshift(rat, ctx.gl, 5).to_numpy(dtype=float)
        close_5 = _rshift(close, ctx.gl, 5).to_numpy(dtype=float)
        ret_5d = np.where(close_5 > 0, close / close_5 - 1.0, 0.0)
        upgrade = rat > rat_prev
        lag = np.where(upgrade & (ret_5d < 0.02), ret_5d, 0.0)
        return vec_to_wide(lag, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_good_news_priced", aliases=["NP_GOOD_PRICED"])
class NewsGoodNewsPriced(VectorizedFactorBase):
    name = "news_good_news_priced"
    category = "news_v2"
    description = "利好出尽警告: 持续利好+股价走平"
    detail = "30d positive_ratio 高但 5d 回报接近 0"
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
        pr = ctx.bcast("news_positive_ratio").astype(float)
        close = ctx.daily_sorted("close").to_numpy(dtype=float)
        pr_ma30 = _rm(pr, ctx.gl, 30, 5).to_numpy(dtype=float)
        close_5 = _rshift(close, ctx.gl, 5).to_numpy(dtype=float)
        ret_5d = np.where(close_5 > 0, close / close_5 - 1.0, 1.0)
        warning = np.where((pr_ma30 > 0.3) & (np.abs(ret_5d) < 0.01), -1.0, 0.0)
        return vec_to_wide(warning, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_bad_news_priced", aliases=["NP_BAD_PRICED"])
class NewsBadNewsPriced(VectorizedFactorBase):
    name = "news_bad_news_priced"
    category = "news_v2"
    description = "利空出尽信号: 持续利空+股价不再跌"
    detail = "负面新闻多但股价已不再跌"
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
        pr = ctx.bcast("news_positive_ratio").astype(float)
        close = ctx.daily_sorted("close").to_numpy(dtype=float)
        pr_ma30 = _rm(pr, ctx.gl, 30, 5).to_numpy(dtype=float)
        close_5 = _rshift(close, ctx.gl, 5).to_numpy(dtype=float)
        ret_5d = np.where(close_5 > 0, close / close_5 - 1.0, -1.0)
        pos_ratio = 1.0 - pr_ma30
        signal = np.where((pos_ratio > 0.3) & (np.abs(ret_5d) < 0.01), 1.0, 0.0)
        return vec_to_wide(signal, ctx, symbols, start_date, self.name, **kwargs)


# ============================================================
# 2.9.x 时间衰减与漂移因子 (6 个)
# ============================================================


@FactorRegistry.register("event_drift_5d", aliases=["EVT_DRIFT_5D"])
class EventDrift5d(VectorizedFactorBase):
    name = "event_drift_5d"
    category = "news_v2"
    description = "事件后 5d 漂移动量: sentiment_mean 滞后与当前收益的相关"
    detail = "新闻情感事件后 5d 的表现"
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
        close = ctx.daily_sorted("close").to_numpy(dtype=float)
        close_5 = _rshift(close, ctx.gl, 5).to_numpy(dtype=float)
        ret_5d = np.where(close_5 > 0, close / close_5 - 1.0, 0.0)
        sm_5 = _rshift(sm, ctx.gl, 5).to_numpy(dtype=float)
        # 事件后漂移: 如果 5d 前情感为正且 5d 收益 > 0 = 正向漂移
        positive_event = sm_5 > 0.5
        negative_event = sm_5 < -0.5
        drift = np.where(positive_event, ret_5d, 0.0)
        drift = np.where(negative_event, -ret_5d, drift)
        drift = np.where((sm_5 > 0.5) | (sm_5 < -0.5), drift, 0.0)
        return vec_to_wide(drift, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("event_drift_20d", aliases=["EVT_DRIFT_20D"])
class EventDrift20d(VectorizedFactorBase):
    name = "event_drift_20d"
    category = "news_v2"
    description = "事件后 20d 漂移动量"
    detail = "事件漂移更长时间维度"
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
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        close = ctx.daily_sorted("close").to_numpy(dtype=float)
        close_20 = _rshift(close, ctx.gl, 20).to_numpy(dtype=float)
        sm_20 = _rshift(sm, ctx.gl, 20).to_numpy(dtype=float)
        ret_20d = np.where(close_20 > 0, close / close_20 - 1.0, 0.0)
        positive_event = sm_20 > 0.5
        negative_event = sm_20 < -0.5
        drift = np.where(positive_event, ret_20d, 0.0)
        drift = np.where(negative_event, -ret_20d, drift)
        drift = np.where((sm_20 > 0.5) | (sm_20 < -0.5), drift, 0.0)
        return vec_to_wide(drift, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("event_decay_factor", aliases=["EVT_DECAY"])
class EventDecay(VectorizedFactorBase):
    name = "event_decay_factor"
    category = "news_v2"
    description = "事件半衰期: 新闻爆发至均值回复的天数代理"
    detail = "5d sentiment_std / 20d sentiment_std (低=快速衰减)"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import rolling_std as _rs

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
        s5 = _rs(sm, ctx.gl, 5, 2).to_numpy(dtype=float)
        s20 = _rs(sm, ctx.gl, 20, 5).to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(s20 > 1e-8, s5 / (s20 + 1e-8), 1.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("trailing_event_composite_30d", aliases=["TRAIL_EVT_30D"])
class TrailingEventComposite30d(VectorizedFactorBase):
    name = "trailing_event_composite_30d"
    category = "news_v2"
    description = "30d 滚动加权综合: 均值衰减的 weighted sentiment + volume 分"
    detail = "每新闻量贡献 sent*vol 且指数衰减"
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
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        vol = ctx.bcast("news_volume").astype(float)
        pr = ctx.bcast("news_positive_ratio").astype(float)
        raw = sm * np.log1p(vol) * (1.0 + pr)
        # 30d 等权 mean (简单代理指数衰减)
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        result = _rm(raw, ctx.gl, 30, 5).to_numpy(dtype=float)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("trailing_event_composite_60d", aliases=["TRAIL_EVT_60D"])
class TrailingEventComposite60d(VectorizedFactorBase):
    name = "trailing_event_composite_60d"
    category = "news_v2"
    description = "60d 滚动加权综合"
    detail = "更长周期"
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
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        vol = ctx.bcast("news_volume").astype(float)
        pr = ctx.bcast("news_positive_ratio").astype(float)
        raw = sm * np.log1p(vol) * (1.0 + pr)
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        result = _rm(raw, ctx.gl, 60, 10).to_numpy(dtype=float)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("event_freshness_50d", aliases=["EVT_FRESH"])
class EventFreshness(VectorizedFactorBase):
    name = "event_freshness_50d"
    category = "news_v2"
    description = "事件新鲜度: 50d 指数衰减的情感分"
    detail = "越新的事件权重越大"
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
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        vol = ctx.bcast("news_volume").astype(float)
        raw = sm * np.log1p(vol)
        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        close = ctx.daily_sorted("close").to_numpy(dtype=float)
        result = _rm(raw, ctx.gl, 50, 10).to_numpy(dtype=float)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ============================================================
# 2.10.x 多维复合因子 (6 个)
# ============================================================


@FactorRegistry.register("multi_event_signal_density", aliases=["MULTI_EVT_DENSITY"])
class MultiEventSignalDensity(VectorizedFactorBase):
    name = "multi_event_signal_density"
    category = "news_v2"
    description = "多事件信号密度: 5d 内正情感>0.5 + 爆发>2 + 评级上调 同频"
    detail = "多重打击 = 越密集信号越可靠"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import (
            rolling_mean as _rm,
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
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        vol = ctx.bcast("news_volume").astype(float)
        try:
            rat = ctx.analyst("rating_score").astype(float)
        except Exception:
            rat = np.zeros_like(sm)
        vol_ma20 = _rm(vol, ctx.gl, 20, 5).to_numpy(dtype=float)
        burst = np.where(vol_ma20 > 0, vol / (vol_ma20 + 1e-6), 0.0)
        pos_sent = (sm > 0.5).astype(float)
        burst_high = (burst > 2.0).astype(float)
        rat_up = (rat > 0.3).astype(float)
        density = pos_sent + burst_high + rat_up
        return vec_to_wide(density, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("multi_event_composite", aliases=["MULTI_EVT_COMP"])
class MultiEventComposite(VectorizedFactorBase):
    name = "multi_event_composite"
    category = "news_v2"
    description = "多事件加权综合: 情感*0.4 + 爆发*0.3 + 评级*0.3 的滚动窗口"
    detail = "多维度加权合"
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
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        vol = ctx.bcast("news_volume").astype(float)
        pr = ctx.bcast("news_positive_ratio").astype(float)
        try:
            rat = ctx.analyst("rating_score").astype(float)
        except Exception:
            rat = np.zeros_like(sm)
        sm_norm = np.where(sm > 0, sm * pr, sm * (1.0 - pr))
        vol_ma20 = _rm(vol, ctx.gl, 20, 5).to_numpy(dtype=float)
        burst = np.where(vol_ma20 > 0, vol / (vol_ma20 + 1e-6), 0.0)
        burst_norm = np.clip(burst / 5.0, 0.0, 1.0)
        rat_norm = np.clip(rat + 1.0, 0.0, 2.0) / 2.0
        comp = sm_norm * 0.4 + burst_norm * 0.3 + rat_norm * 0.3
        return vec_to_wide(comp, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_breakout_signal", aliases=["NEWS_BREAKOUT"])
class NewsBreakoutSignal(VectorizedFactorBase):
    name = "news_breakout_signal"
    category = "news_v2"
    description = "突破三件套: 爆发+情感翻转+评级上调"
    detail = "三条同时满足"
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
            include_analyst=True,
            **kwargs,
        )
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        vol = ctx.bcast("news_volume").astype(float)
        try:
            rat = ctx.analyst("rating_score").astype(float)
        except Exception:
            rat = np.zeros_like(sm)
        vol_ma20 = _rm(vol, ctx.gl, 20, 5).to_numpy(dtype=float)
        burst = np.where(vol_ma20 > 0, vol / (vol_ma20 + 1e-6), 0.0)
        sm_5 = _rshift(sm, ctx.gl, 5).to_numpy(dtype=float)
        flip = sm > 0.5
        no_flip_before = sm_5 <= 0.0
        rat_pos = rat > 0.3
        signal = np.where((burst > 2.0) & flip & no_flip_before & rat_pos, 1.0, 0.0)
        return vec_to_wide(signal, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_opportunity_score", aliases=["NEWS_OPP_SCORE"])
class NewsOpportunityScore(VectorizedFactorBase):
    name = "news_opportunity_score"
    category = "news_v2"
    description = "候选机会综合分: 情感*爆发*共识*新鲜度的加权"
    detail = "用于候选池排序"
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
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        vol = ctx.bcast("news_volume").astype(float)
        std = ctx.bcast("news_sentiment_std").astype(float)
        pr = ctx.bcast("news_positive_ratio").astype(float)
        z = ctx.bcast("news_sentiment_zscore").astype(float)
        sc = ctx.bcast("news_source_count").astype(float)
        vol_ma20 = _rm(vol, ctx.gl, 20, 5).to_numpy(dtype=float)
        burst = np.where(vol_ma20 > 0, vol / (vol_ma20 + 1e-6), 0.0)
        sm_std = _rs(sm, ctx.gl, 20, 5).to_numpy(dtype=float)
        freshness = np.where(sm_std > 1e-8, 1.0 / (sm_std + 1e-8), 0.0)
        score = (
            np.clip(z, -3, 3) * 0.3
            + np.clip(burst / 5.0, 0, 1) * 0.25
            + np.clip(freshness / 2.0, 0, 1) * 0.15
            + pr * 0.15
            + np.clip(np.log1p(sc) / 2.0, 0, 1) * 0.15
        )
        return vec_to_wide(score, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_risk_score", aliases=["NEWS_RISK"])
class NewsRiskScore(VectorizedFactorBase):
    name = "news_risk_score"
    category = "news_v2"
    description = "新闻风险综合分: 负面情感+分歧+低共识"
    detail = "风险信号综合"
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
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        std = ctx.bcast("news_sentiment_std").astype(float)
        pr = ctx.bcast("news_positive_ratio").astype(float)
        z = ctx.bcast("news_sentiment_zscore").astype(float)
        neg_strength = np.where(sm < 0, abs(sm) * (1.0 - pr), 0.0)
        extreme_neg = np.where(z < -1.5, abs(z), 0.0)
        risk = neg_strength * 0.4 + extreme_neg * 0.3 + std * 0.3
        return vec_to_wide(risk, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_quality_score", aliases=["NEWS_QUALITY"])
class NewsQualityScore(VectorizedFactorBase):
    name = "news_quality_score"
    category = "news_v2"
    description = "新闻质量综合分: source_count + consensus + freshness"
    detail = "高质量新闻源信号"
    error_policy = "tolerant"

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ):
        from analysis_v2.indicators.kernels.group_rolling import rolling_std as _rs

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
        sm = ctx.bcast("news_sentiment_mean").astype(float)
        std = ctx.bcast("news_sentiment_std").astype(float)
        vol = ctx.bcast("news_volume").astype(float)
        sm_std = _rs(sm, ctx.gl, 20, 5).to_numpy(dtype=float)
        src_div = np.where(vol > 0, sc / np.log1p(vol), 0.0)
        consensus = np.where(std > 1e-8, np.abs(sm) / (std + 1e-8), 0.0)
        freshness = np.where(sm_std > 1e-8, 1.0 / (sm_std + 1e-8), 0.0)
        quality = (
            np.clip(src_div, 0, 3) * 0.4
            + np.clip(consensus, 0, 5) * 0.35
            + np.clip(freshness, 0, 3) * 0.25
        )
        return vec_to_wide(quality, ctx, symbols, start_date, self.name, **kwargs)


__all__ = [
    # 2.7 情感深化
    "NewsSentimentDispersion",
    "NewsSentimentConsensus",
    "NewsSentimentAcceleration",
    "NewsSentimentReversal5d",
    "NewsSentimentExtreme",
    "NewsVolumeDecay",
    "NewsVolumeAcceleration",
    "NewsSourceCountTrend",
    "NewsSentimentSkew",
    # 2.8 新闻 vs 价格背离
    "NewsPriceSentimentDivergence",
    "NewsPriceVolumeMismatch",
    "NewsPriceHeatMismatch",
    "NewsAnalystUpgradeLag",
    "NewsGoodNewsPriced",
    "NewsBadNewsPriced",
    # 2.9 漂移
    "EventDrift5d",
    "EventDrift20d",
    "EventDecay",
    "TrailingEventComposite30d",
    "TrailingEventComposite60d",
    "EventFreshness",
    # 2.10 多维复合
    "MultiEventSignalDensity",
    "MultiEventComposite",
    "NewsBreakoutSignal",
    "NewsOpportunityScore",
    "NewsRiskScore",
    "NewsQualityScore",
]
