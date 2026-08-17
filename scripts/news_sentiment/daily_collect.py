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
from datetime import date, datetime

import pandas as pd

from analysis_v2.core.config import CACHE_DIR
from analysis_v2.core.field_mapping import normalize_symbol
from analysis_v2.core.store import StoreManager
from analysis_v2.data.news.entity_linking import link_news_to_stocks
from analysis_v2.data.news.raw_collector import RawNewsCollector
from analysis_v2.data.news.sentiment_scorer import (
    aggregate_daily_sentiment,
    batch_score,
)
from analysis_v2.schemas import TABLES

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
    from analysis_v2.data.context import DataSourceContext

    ds = DataSourceContext.get_data_source()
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


def aggregate_industry_sentiment(daily_df: pd.DataFrame, day_str: str) -> pd.DataFrame:
    """每日情绪 → 行业级聚合 → industry_news_sentiment 表。

    daily_df: per-symbol sentiment 日面板（含 sentiment_mean / news_volume / positive_ratio）。
    day_str: "YYYY-MM-DD"，用于写入日期分区。
    """
    if daily_df.empty or "symbol" not in daily_df.columns:
        return pd.DataFrame()

    from analysis_v2.core import FactorCache

    cache = FactorCache()
    try:
        ind_meta = cache.load_meta_panel("industry")
    except Exception as e:
        logger.warning("load industry meta failed: %s", e)
        return pd.DataFrame()

    if ind_meta is None or ind_meta.empty:
        logger.warning("industry meta empty, skip industry aggregation")
        return pd.DataFrame()

    def _safe_norm(s):
        try:
            return normalize_symbol(s)
        except (ValueError, TypeError):
            return None

    daily_n = daily_df.copy()
    daily_n["symbol_norm"] = daily_n["symbol"].apply(_safe_norm)
    daily_n = daily_n.dropna(subset=["symbol_norm"])

    ind_n = ind_meta.copy()
    ind_n["symbol_norm"] = ind_n["symbol"].apply(_safe_norm)
    ind_n = ind_n.dropna(subset=["symbol_norm"])

    merged = daily_n.merge(
        ind_n[["symbol_norm", "industry_l1"]],
        on="symbol_norm",
        how="inner",
    )
    if merged.empty:
        logger.warning("no symbol match for industry aggregation")
        return pd.DataFrame()

    total_symbols_by_ind = ind_n.groupby("industry_l1")["symbol_norm"].nunique()

    agg = (
        merged.groupby("industry_l1")
        .agg(
            stock_count=("symbol_norm", "nunique"),
            sentiment_mean=("sentiment_mean", "mean"),
            sentiment_std=("sentiment_mean", "std"),
            news_volume_total=("news_volume", "sum"),
            positive_ratio=(
                "sentiment_mean",
                lambda x: (x > 0).sum() / max(len(x), 1),
            ),
        )
        .reset_index()
    )
    agg["coverage_ratio"] = agg.apply(
        lambda r: (
            r["stock_count"] / max(total_symbols_by_ind.get(r["industry_l1"], 1), 1)
        ),
        axis=1,
    )

    sentiment_per_ind = merged.groupby("industry_l1")["sentiment_mean"].apply(list)
    agg["top_stocks"] = agg["industry_l1"].apply(
        lambda ind: ",".join(
            merged[(merged["industry_l1"] == ind) & (merged["sentiment_mean"] > 0)]
            .nlargest(3, "sentiment_mean")["symbol_norm"]
            .tolist()
        )
    )
    agg["bottom_stocks"] = agg["industry_l1"].apply(
        lambda ind: ",".join(
            merged[(merged["industry_l1"] == ind) & (merged["sentiment_mean"] < 0)]
            .nsmallest(3, "sentiment_mean")["symbol_norm"]
            .tolist()
        )
    )

    agg["date"] = pd.to_datetime(day_str).normalize()
    agg["sentiment_mean"] = agg["sentiment_mean"].round(4).fillna(0.0)
    agg["sentiment_std"] = agg["sentiment_std"].fillna(0.0).round(4)
    agg["news_volume_total"] = agg["news_volume_total"].fillna(0).astype("int64")
    agg["positive_ratio"] = agg["positive_ratio"].fillna(0.0).round(4)
    agg["coverage_ratio"] = agg["coverage_ratio"].fillna(0.0).round(4)
    agg["_source"] = "raw_collector_pipeline"
    agg["industry"] = agg["industry_l1"]
    agg["sentiment_zscore_mean"] = 0.0

    cols = [
        "industry",
        "date",
        "stock_count",
        "coverage_ratio",
        "sentiment_mean",
        "sentiment_std",
        "news_volume_total",
        "positive_ratio",
        "sentiment_zscore_mean",
        "top_stocks",
        "bottom_stocks",
        "_source",
    ]
    return agg[cols]


def write_industry_sentiment(industry_df: pd.DataFrame, day_str: str) -> int:
    """写入 industry_news_sentiment 表。"""
    if industry_df.empty:
        return 0
    manager = StoreManager(str(CACHE_DIR / "market_data"), table_registry=TABLES)
    try:
        manager.upsert_write(
            "industry_news_sentiment", industry_df, partition_value=day_str
        )
        return len(industry_df)
    except Exception as e:
        logger.error("write industry_news_sentiment failed: %s", e)
        return 0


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
    daily = aggregate_daily_sentiment(
        scored_exploded, date_column="pub_date", symbol_column="symbol"
    )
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
            manager.upsert_write(
                "news_sentiment_daily", result, partition_value=day_str
            )
            logger.info(
                "news_sentiment_daily: wrote %d rows (date=%s)", len(result), day_str
            )
        except Exception as e:
            logger.error("write news_sentiment_daily failed: %s", e)

    return result


def run_daily(
    day_str: str | None = None,
    with_sentiment: bool = True,
    with_industry: bool = True,
    with_policy: bool = False,
    mode: str = "rule",
    write_cache: bool = True,
) -> dict:
    """完整一日采集流程"""
    if day_str is None:
        day_str = _today_str()

    raw_count = collect_raw(with_policy=with_policy)
    sentiment_df = pd.DataFrame()
    industry_df = pd.DataFrame()
    if with_sentiment:
        sentiment_df = process_sentiment(day_str, mode=mode, write_cache=write_cache)
        if with_industry and not sentiment_df.empty:
            industry_df = aggregate_industry_sentiment(sentiment_df, day_str)
            if write_cache:
                n = write_industry_sentiment(industry_df, day_str)
                logger.info(
                    "industry_news_sentiment: wrote %d rows (date=%s)", n, day_str
                )

    return {
        "date": day_str,
        "raw_new_items": raw_count,
        "sentiment_rows": len(sentiment_df),
        "sentiment_symbols": sentiment_df["symbol"].nunique()
        if not sentiment_df.empty
        else 0,
        "industry_rows": len(industry_df),
        "mode": mode,
    }


def main():
    parser = argparse.ArgumentParser(description="Phase N0 新闻情绪每日采集")
    parser.add_argument(
        "--date", type=str, default=None, help="日期 YYYY-MM-DD，默认今天"
    )
    parser.add_argument(
        "--with-sentiment", action="store_true", default=True, help="同时跑情感处理"
    )
    parser.add_argument(
        "--no-sentiment",
        action="store_true",
        default=False,
        help="只采集 raw，不跑情感",
    )
    parser.add_argument(
        "--no-industry", action="store_true", default=False, help="不产出行业聚合"
    )
    parser.add_argument(
        "--with-policy",
        action="store_true",
        default=False,
        help="额外拉 tushare 政策新闻",
    )
    parser.add_argument(
        "--mode", type=str, default="rule", choices=["rule", "hybrid", "llm"]
    )
    parser.add_argument("--no-cache-write", action="store_true", default=False)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    mode = args.mode
    with_sentiment = not args.no_sentiment
    with_industry = not args.no_industry
    write_cache = not args.no_cache_write

    result = run_daily(
        day_str=args.date,
        with_sentiment=with_sentiment,
        with_industry=with_industry,
        with_policy=args.with_policy,
        mode=mode,
        write_cache=write_cache,
    )
    print(f"done: {result}")


if __name__ == "__main__":
    main()
