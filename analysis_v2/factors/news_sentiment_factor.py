"""
新闻情感因子 - 基于新闻文本分析的选股因子

通过实体链接 + 情感评分 pipeline 计算每日新闻情感得分，
作为因子输入选股模型。
"""
from __future__ import annotations


from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..data.news.entity_linking import stock_name_to_code
from ..data.news.sentiment_scorer import score_sentiment


@FactorRegistry.register("news_sentiment_score", aliases=["NEWS_SENTIMENT"])
class NewsSentimentFactor(FactorBase):
    name = "news_sentiment_score"
    category = "sentiment"
    description = "新闻情感得分（实体链接+情感分析）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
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
class NewsSentimentRawFactor(FactorBase):
    name = "news_sentiment_raw"
    category = "sentiment"
    description = "新闻情感原始得分（未经标准化）"

    def compute(
        self,
        symbol: str,
        end_date: Optional[str] = None,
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
