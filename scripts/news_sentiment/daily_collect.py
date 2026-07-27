"""Phase N0 新闻情绪每日采集脚本

采集流程:
1. RawNewsCollector.poll_once() 从 akshare 五源快讯拉取新闻 → news_raw 表（PIT 落盘）
2. 从 news_raw 读取当日条目 → entity_linking (新闻→股票)
3. rule 模式情感打分
4. 日频聚合 + 滚动标准化 → news_sentiment_daily 表

用法:
    uv run python3 scripts/news_sentiment/daily_collect.py
    uv run python3 scripts/news_sentiment/daily_collect.py --date 2026-07-27
    uv run python3 scripts/news_sentiment/daily_collect.py --with-sentiment
    uv run python3 scripts/news_sentiment/daily_collect.py --mode hybrid
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.schemas import TABLES
from analysis_v2.core.store import StoreManager
from analysis_v2.data.news.raw_collector import RawNewsCollector
from analysis_v2.data.news.entity_linking import link_news_to_stocks
from analysis_v2.data.news.sentiment_scorer import batch_score, aggregate_daily_sentiment

logger = logging.getLogger(__name__)

_SENTIMENT_DAILY_COLUMNS = [
    "symbol",
    "date",
    "sentiment_mean",
    "sentiment_std",
    "news_volume",
    "positive_ratio",
    "sentiment_zscore",
]


def _today_str() -> str:
    return datetime.now().strftime("%Y-%m-%d")


def _load_raw_for_date(day_str: str) -> pd.DataFrame:
    """从 news_raw 表读取指定日期的数据"""
    from analysis_v2.data.storage import StorageDataSource

    ds = StorageDataSource()
    try:
        df = ds.get_news_raw(start_date=day_str, end_date=day_str)
        if df is None or (hasattr(df, "empty") and df.empty):
            return pd.DataFrame()
        if "content_hash" not in df.columns:
            return pd.DataFrame()
        return df
    except Exception as e:
        logger.warning("load news_raw for %s failed: %s", day_str, e)
        return pd.DataFrame()


def _normalize_date(ts) -> date | None:
    if pd.isna(ts):
        return None
    if isinstance(ts, (int, float)):
        ts = pd.to_datetime(ts, unit="s")
    try:
        ts = pd.to_datetime(str(ts)).normalize()
        return ts.date()
    except (ValueError, TypeError):
        return None


def _compute_zscore(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    result = df.copy()
    result["sentiment_zscore"] = 0.0
    for symbol in result["symbol"].unique():
        mask = result["symbol"] == symbol
        series = result.loc[mask, "sentiment_mean"]
        mean_ = series.rolling(window=20, min_periods=1).mean()
        std_ = series.rolling(window=20, min_periods=1).std(ddof=0)
        z = (series - mean_) / std_.replace(0, float("nan"))
        result.loc[mask, "sentiment_zscore"] = z.fillna(0.0)
    return result


def collect_raw(with_policy: bool = False) -> int:
    """执行第一轮: raw_collector 轮询 → 写入 news_raw 表 (PIT)"""
    collector = RawNewsCollector()
    try:
        count = collector.poll_once(with_policy=with_policy)
    except Exception as e:
        logger.error("RawNewsCollector.poll_once failed: %s", e)
        return 0
    logger.info("raw_collector: +%d new items", count)
    return count


def process_sentiment(
    day_str: str,
    mode: str = "rule",
    write_cache: bool = True,
) -> pd.DataFrame:
    """执行第二轮: news_raw → entity_linking → sentiment → aggregation → 日频面板"""
    raw = _load_raw_for_date(day_str)
    if raw.empty:
        logger.warning("no raw news for %s, skip sentiment processing", day_str)
        return pd.DataFrame()

    logger.info("processing %d raw news items for %s", len(raw), day_str)

    linked = link_news_to_stocks(raw)
    linked = linked[linked["symbols"].apply(lambda x: len(x) > 0)]
    if linked.empty:
        logger.warning("no stock-linked news for %s", day_str)
        return pd.DataFrame()

    scored = batch_score(linked, text_column="title")
    scored["pub_date"] = pd.to_datetime(scored["date"])
    scored_exploded = scored.assign(
        symbol_str=scored["symbol_str"].str.split(",")
    ).explode("symbol_str")
    scored_exploded["symbol"] = scored_exploded["symbol_str"].str.strip()
    daily = aggregate_daily_sentiment(scored_exploded, date_column="pub_date", symbol_column="symbol")
    if daily.empty:
        logger.warning("empty sentiment daily for %s", day_str)
        return pd.DataFrame()

    std = daily["sentiment_std"].fillna(0.0)
    daily["sentiment_mean"] = daily["sentiment_mean"].round(4)
    daily["sentiment_std"] = std.round(4)
    daily["positive_ratio"] = daily["positive_ratio"].round(4)

    result = _compute_zscore(daily)
    result["date"] = pd.to_datetime(day_str).normalize()
    result = result[_SENTIMENT_DAILY_COLUMNS]

    if write_cache:
        manager = StoreManager(str(CACHE_DIR / "market_data"), table_registry=TABLES)
        try:
            manager.upsert_write("news_sentiment_daily", result, partition_value=day_str)
            logger.info(
                "news_sentiment_daily: wrote %d rows (date=%s)", len(result), day_str
            )
        except Exception as e:
            logger.error("write news_sentiment_daily failed: %s", e)

    return result


def run_daily(
    day_str: str | None = None,
    with_sentiment: bool = True,
    with_policy: bool = False,
    mode: str = "rule",
    write_cache: bool = True,
) -> dict:
    """完整一日采集流程"""
    if day_str is None:
        day_str = _today_str()

    raw_count = collect_raw(with_policy=with_policy)
    sentiment_df = pd.DataFrame()
    if with_sentiment:
        sentiment_df = process_sentiment(day_str, mode=mode, write_cache=write_cache)

    return {
        "date": day_str,
        "raw_new_items": raw_count,
        "sentiment_rows": len(sentiment_df),
        "sentiment_symbols": sentiment_df["symbol"].nunique() if not sentiment_df.empty else 0,
        "mode": mode,
    }


def main():
    parser = argparse.ArgumentParser(description="Phase N0 新闻情绪每日采集")
    parser.add_argument("--date", type=str, default=None, help="日期 YYYY-MM-DD，默认今天")
    parser.add_argument("--with-sentiment", action="store_true", default=True, help="同时跑情感处理")
    parser.add_argument("--no-sentiment", action="store_true", default=False, help="只采集 raw，不跑情感")
    parser.add_argument("--with-policy", action="store_true", default=False, help="额外拉 tushare 政策新闻")
    parser.add_argument("--mode", type=str, default="rule", choices=["rule", "hybrid", "llm"])
    parser.add_argument("--no-cache-write", action="store_true", default=False)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    mode = args.mode
    with_sentiment = not args.no_sentiment
    write_cache = not args.no_cache_write

    result = run_daily(
        day_str=args.date,
        with_sentiment=with_sentiment,
        with_policy=args.with_policy,
        mode=mode,
        write_cache=write_cache,
    )
    print(f"done: {result}")


if __name__ == "__main__":
    main()
