"""
新闻情感因子模块 - 基于新闻文本分析的选股因子

包含以下因子：
    - news_sentiment_score: 新闻情感得分（实体链接+情感分析，20日滚动z-score标准化）
    - news_sentiment_raw: 新闻情感原始得分（未经标准化）

通过实体链接 + 情感评分 pipeline 计算每日新闻情感得分，
作为因子输入选股模型。

用法：
    from analysis_v2.factors import compute_factor
    score = compute_factor("news_sentiment_score", "000001.XSHE")
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.news.entity_linking import stock_name_to_code
from ..data.news.sentiment_scorer import score_sentiment
from .base import FactorRegistry
from .compute_fallback_factor import ComputeFallbackFactor, PHASE1_ANCHOR_CLOSE


@FactorRegistry.register("news_sentiment_score", aliases=["NEWS_SENTIMENT"])
class NewsSentimentFactor(ComputeFallbackFactor):
    name = "news_sentiment_score"
    category = "sentiment"
    description = "新闻情感得分（实体链接+情感分析）"
    detail = (
        "数据来源：wallstreetcn-quick 快讯新闻，实体链接匹配股票名称→代码\n"
        "构造/计算方法：\n"
        "1. 原始情绪：每日所有新闻情绪的简单平均\n"
        "公式：Raw_sentiment_d = mean(Sentiment(news_1), Sentiment(news_2), ..., Sentiment(news_k))\n"
        "2. 标准化：z-score = (x - mean) / std，20日滚动窗口\n"
        "公式：Z_score_d = (Raw_d - μ_20) / σ_20\n"
        "其中 μ_20 = mean(Raw_{d-19}, ..., Raw_d)，σ_20 = std(Raw_{d-19}, ..., Raw_d)\n"
        "注：横截面不可比，仅适合时序分析\n"
        "经济含义：新闻情感的标准分，反映市场舆论对个股的短期情绪偏离\n"
        "符号处理/解读：正值=近期新闻偏正面，负值=偏负面；绝对值>2为显著情绪偏离\n"
        "缺失处理：无新闻数据或实体链接失败时返回空 Series；z-score最小窗口5日，不满足填充0\n"
        "使用场景/局限：依赖新闻源覆盖范围，可能遗漏重要新闻；情感模型准确度影响因子质量"
    )
    inputs = PHASE1_ANCHOR_CLOSE
    # BLOCKED_BY_DATA: news cube not yet built

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        """计算单一股票的新闻情感因子时序。

        通过 data_source.get_news_data() 获取新闻，
        实体链接匹配股票 → 情感打分 → 日频聚合 → 滚动窗口标准化。

        Args:
            symbol: 股票代码
            end_date: 结束日期
            **kwargs: 其他参数

        Returns:
            日频情感分数 Series，索引为日期
        """
        try:
            news_data = self.data_source.get_news_data("wallstreetcn-quick", limit=100)
        except Exception:
            news_data = pd.DataFrame()

        if news_data is None or news_data.empty:
            return pd.Series(dtype=float)

        df = news_data.copy()
        if "title" not in df.columns or "pub_date" not in df.columns:
            return pd.Series(dtype=float)

        # 实体链接
        df["matched_symbols"] = df["title"].apply(stock_name_to_code)

        # 过滤出包含目标股票的新闻
        def _matches_symbol(row, target: str) -> bool:
            symbols = row.get("matched_symbols") or []
            return target in symbols

        mask = df.apply(_matches_symbol, axis=1, target=symbol)
        symbol_news = df[mask].copy()

        if symbol_news.empty:
            return pd.Series(dtype=float)

        # 情感评分
        symbol_news["sentiment_score"] = symbol_news["title"].apply(score_sentiment)

        # 日频聚合
        dates = pd.to_datetime(symbol_news["pub_date"]).dt.normalize()
        daily = symbol_news.groupby(dates)["sentiment_score"].mean()
        daily = daily.sort_index()

        if daily.empty:
            return pd.Series(dtype=float)

        # 滚动窗口标准化（20日 z-score）
        roll_mean = daily.rolling(window=20, min_periods=5).mean()
        roll_std = daily.rolling(window=20, min_periods=5).std().replace(0, np.nan)
        zscore = (daily - roll_mean) / roll_std
        zscore = zscore.fillna(0.0)

        return zscore


@FactorRegistry.register("news_sentiment_raw", aliases=["NEWS_SENTIMENT_RAW"])
class NewsSentimentRawFactor(ComputeFallbackFactor):
    name = "news_sentiment_raw"
    category = "sentiment"
    description = "新闻情感原始得分（未经标准化）"
    detail = (
        "数据来源：wallstreetcn-quick 快讯新闻，实体链接匹配股票名称→代码\n"
        "构造/计算方法：\n"
        "1. 原始情绪：每日所有新闻情绪的简单平均\n"
        "公式：Raw_sentiment_d = mean(Sentiment(news_1), Sentiment(news_2), ..., Sentiment(news_k))\n"
        "注：横截面不可比，仅适合时序分析\n"
        "经济含义：每日新闻情感原始得分，反映当日舆论基调\n"
        "符号处理/解读：正值=当日新闻偏向正面，负值=偏向负面；取值范围依赖情感模型\n"
        "缺失处理：无新闻数据或实体链接失败时返回空 Series\n"
        "使用场景/局限：原始分跨股票不可直接比较(情感评分分布因股而异)；适合与标准化版本结合分析"
    )
    inputs = PHASE1_ANCHOR_CLOSE
    # BLOCKED_BY_DATA: news cube not yet built

    def compute(
        self,
        symbol: str,
        end_date: str | None = None,
        **kwargs,
    ) -> pd.Series:
        """计算未标准化的新闻情感日频均值。

        Args:
            symbol: 股票代码
            end_date: 结束日期
            **kwargs: 其他参数

        Returns:
            原始日频情感分数 Series
        """
        try:
            news_data = self.data_source.get_news_data("wallstreetcn-quick", limit=100)
        except Exception:
            news_data = pd.DataFrame()

        if news_data is None or news_data.empty:
            return pd.Series(dtype=float)

        df = news_data.copy()
        if "title" not in df.columns or "pub_date" not in df.columns:
            return pd.Series(dtype=float)

        from ..data.news.entity_linking import stock_name_to_code as _link

        df["matched_symbols"] = df["title"].apply(_link)

        def _matches_symbol(row, target: str) -> bool:
            symbols = row.get("matched_symbols") or []
            return target in symbols

        mask = df.apply(_matches_symbol, axis=1, target=symbol)
        symbol_news = df[mask].copy()

        if symbol_news.empty:
            return pd.Series(dtype=float)

        from ..data.news.sentiment_scorer import score_sentiment as _score

        symbol_news["sentiment_score"] = symbol_news["title"].apply(_score)
        dates = pd.to_datetime(symbol_news["pub_date"]).dt.normalize()
        daily = symbol_news.groupby(dates)["sentiment_score"].mean()
        daily = daily.sort_index()
        return daily
