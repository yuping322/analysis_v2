"""板块级新闻聚合 — 个股情感 → 行业情感

输入: news_sentiment_daily (个股级) + industry 分类
输出: 行业级情感聚合, 用于 sector_news_factors.py
"""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)

_INDUSTRY_CACHE: dict[str, pd.DataFrame] = {}


def _get_industry_map(level: str = "sw_l1") -> pd.DataFrame:
    """获取行业分类映射, 带缓存"""
    if level in _INDUSTRY_CACHE:
        return _INDUSTRY_CACHE[level]
    try:
        from ...data import get_industry_classification
        df = get_industry_classification(symbols=None, level=level)
        if df is not None and not df.empty:
            _INDUSTRY_CACHE[level] = df
        return df
    except Exception as e:
        logger.warning("get_industry_classification failed: %s", e)
        return pd.DataFrame()


def aggregate_industry_sentiment(
    date: str,
    level: str = "sw_l1",
    min_stock_coverage: int = 3,
) -> pd.DataFrame:
    """将个股级 news_sentiment_daily 聚合到行业级

    Args:
        date: 日期 "YYYY-MM-DD"
        level: 行业级别 "sw_l1" (31行业) 或 "sw_l2" (134行业)
        min_stock_coverage: 最少股票数, 低于此值不纳入

    Returns:
        DataFrame 列:
            industry, date, stock_count, coverage_ratio,
            sentiment_mean, sentiment_std, news_volume_total,
            positive_ratio, sentiment_zscore_mean,
            top_stocks, bottom_stocks
    """
    from ...data import get_news_sentiment_daily

    col = {"sw_l1": "industry_l1", "sw_l2": "industry_l2"}.get(level, "industry_l1")

    # 1. 获取个股情感
    sentiment = get_news_sentiment_daily(end_date=date)
    if sentiment is None or sentiment.empty:
        logger.warning("no news_sentiment_daily for %s", date)
        return pd.DataFrame()

    if "date" in sentiment.columns:
        sentiment = sentiment[sentiment["date"] == pd.Timestamp(date)]
    if sentiment.empty:
        return pd.DataFrame()

    # 2. 获取行业分类
    industry = _get_industry_map(level)
    if industry.empty or col not in industry.columns:
        logger.warning("no industry data for level %s", level)
        return pd.DataFrame()

    # 3. JOIN
    merged = sentiment.merge(
        industry[["symbol", col]], on="symbol", how="inner"
    )
    if merged.empty:
        return pd.DataFrame()

    merged = merged.rename(columns={col: "industry"})

    # 4. 计算板块总股票数 (覆盖率分母)
    total_in_industry = industry[col].value_counts().to_dict()

    # 5. 聚合
    def _agg(g: pd.DataFrame) -> dict:
        stocks = g["symbol"].tolist()
        stock_count = len(stocks)
        coverage = stock_count / max(total_in_industry.get(g.name, 1), 1)

        top3 = (
            g.nlargest(3, "sentiment_mean")[["symbol", "sentiment_mean"]]
            .to_dict("records") if "sentiment_mean" in g.columns else []
        )
        bottom3 = (
            g.nsmallest(3, "sentiment_mean")[["symbol", "sentiment_mean"]]
            .to_dict("records") if "sentiment_mean" in g.columns else []
        )

        return {
            "stock_count": stock_count,
            "coverage_ratio": round(coverage, 4),
            "sentiment_mean": round(g["sentiment_mean"].mean(), 4),
            "sentiment_std": round(g["sentiment_mean"].std(), 4),
            "news_volume_total": int(g["news_volume"].sum()),
            "positive_ratio": round((g["sentiment_mean"] > 0).mean(), 4),
            "sentiment_zscore_mean": round(
                g["sentiment_zscore"].mean(), 4
            ) if "sentiment_zscore" in g.columns else 0.0,
            "top_stocks": top3,
            "bottom_stocks": bottom3,
        }

    groups = merged.groupby("industry", as_index=False).apply(
        _agg, include_groups=False
    )
    result = pd.DataFrame(groups.tolist())
    if result.empty:
        return result
    result.insert(0, "industry", groups.index.tolist())
    result.insert(1, "date", pd.Timestamp(date))
    result = result[result["stock_count"] >= min_stock_coverage]
    return result.reset_index(drop=True)
