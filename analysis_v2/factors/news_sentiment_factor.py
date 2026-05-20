"""
新闻情感因子模块 - 基于新闻文本分析的选股因子

包含以下因子：
    - news_sentiment_score: 新闻情感得分（20日滚动z-score标准化，数据源: news cube）
    - news_sentiment_raw: 新闻情感原始得分（未经标准化，数据源: news cube）

数据源: news cube (news_sentiment_mean) — 预计算的每日新闻情感均值。

用法：
    from analysis_v2.factors import compute_factor
    score = compute_factor("news_sentiment_score", "000001.XSHE")
"""

from __future__ import annotations

import numpy as np

from ..factor_batch._group_rolling import rolling_mean, rolling_std
from .base import Factor, FactorRegistry


@FactorRegistry.register("news_sentiment_score", aliases=["NEWS_SENTIMENT"])
class NewsSentimentFactor(Factor):
    name = "news_sentiment_score"
    category = "sentiment"
    description = "新闻情感得分（20日滚动z-score标准化）"
    detail = (
        "数据来源：news cube (news_sentiment_mean) — 预计算的每日新闻情感均值\n"
        "构造/计算方法：\n"
        "1. 原始情绪：每日所有新闻情绪的简单平均（由 news cube 预计算）\n"
        "2. 标准化：z-score = (x - mean) / std，20日滚动窗口\n"
        "公式：Z_score_d = (Raw_d - μ_20) / σ_20\n"
        "其中 μ_20 = mean(Raw_{d-19}, ..., Raw_d)，σ_20 = std(Raw_{d-19}, ..., Raw_d)\n"
        "注：横截面不可比，仅适合时序分析\n"
        "经济含义：新闻情感的标准分，反映市场舆论对个股的短期情绪偏离\n"
        "符号处理/解读：正值=近期新闻偏正面，负值=偏负面；绝对值>2为显著情绪偏离\n"
        "缺失处理：无新闻数据时返回 NaN；z-score最小窗口5日，不满足填充0\n"
        "使用场景/局限：依赖新闻源覆盖范围，可能遗漏重要新闻；情感模型准确度影响因子质量"
    )
    inputs = {"sentiment": ("news", "news_sentiment_mean", "daily")}
    params = {"window": 20, "min_periods": 5}

    def evaluate(self, ctx):
        s = ctx["sentiment"]
        gl = ctx.group_labels
        m = rolling_mean(s, gl, 20, min_periods=5).values
        std = rolling_std(s, gl, 20, min_periods=5).values
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (s - m) / std
        return np.where(np.isfinite(z), z, 0.0).astype(np.float32)


@FactorRegistry.register("news_sentiment_raw", aliases=["NEWS_SENTIMENT_RAW"])
class NewsSentimentRawFactor(Factor):
    name = "news_sentiment_raw"
    category = "sentiment"
    description = "新闻情感原始得分（未经标准化）"
    detail = (
        "数据来源：news cube (news_sentiment_mean) — 预计算的每日新闻情感均值\n"
        "构造/计算方法：直接取每日新闻情感均值，不做标准化\n"
        "注：横截面不可比，仅适合时序分析\n"
        "经济含义：每日新闻情感原始得分，反映当日舆论基调\n"
        "符号处理/解读：正值=当日新闻偏向正面，负值=偏向负面；取值范围依赖情感模型\n"
        "缺失处理：无新闻数据时返回 NaN\n"
        "使用场景/局限：原始分跨股票不可直接比较(情感评分分布因股而异)；适合与标准化版本结合分析"
    )
    inputs = {"sentiment": ("news", "news_sentiment_mean", "daily")}

    def evaluate(self, ctx):
        return ctx["sentiment"].astype(np.float32)
