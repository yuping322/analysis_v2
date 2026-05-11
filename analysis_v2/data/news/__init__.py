"""
News 新闻数据模块

提供新闻获取、实体链接（新闻→股票）、情感评分、以及完整 Pipeline。

模块组成:
    entity_linking         — 从新闻标题中识别 A 股股票名称，映射到股票代码
    sentiment_scorer       — 基于词典的中文金融新闻情感评分
    news_sentiment_pipeline — 完整 Pipeline: 拉取 → 实体链接 → 情感评分 → 聚合 → 标准化
"""

from __future__ import annotations

from .entity_linking import link_news_to_stocks, name_to_code_direct, stock_name_to_code
from .news_sentiment_pipeline import NewsSentimentPipeline, get_daily_news_sentiment
from .sentiment_scorer import aggregate_daily_sentiment, batch_score, score_sentiment

__all__ = [
    "NewsSentimentPipeline",
    "aggregate_daily_sentiment",
    "batch_score",
    "get_daily_news_sentiment",
    "link_news_to_stocks",
    "name_to_code_direct",
    "score_sentiment",
    "stock_name_to_code",
]
