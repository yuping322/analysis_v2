"""
News 新闻数据模块

提供新闻获取、实体链接（新闻→股票）、情感评分、以及完整 Pipeline。

模块组成:
    entity_linking         — 从新闻标题中识别 A 股股票名称，映射到股票代码
    sentiment_scorer       — 基于词典的中文金融新闻情感评分
    news_sentiment_pipeline — 完整 Pipeline: 拉取 → 实体链接 → 情感评分 → 聚合 → 标准化
"""
from __future__ import annotations


from .entity_linking import stock_name_to_code, name_to_code_direct, link_news_to_stocks
from .sentiment_scorer import score_sentiment, batch_score, aggregate_daily_sentiment
from .news_sentiment_pipeline import NewsSentimentPipeline, get_daily_news_sentiment

__all__ = [
    "stock_name_to_code",
    "name_to_code_direct",
    "link_news_to_stocks",
    "score_sentiment",
    "batch_score",
    "aggregate_daily_sentiment",
    "NewsSentimentPipeline",
    "get_daily_news_sentiment",
]
