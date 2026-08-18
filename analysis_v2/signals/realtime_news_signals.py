"""
实时新闻信号模块 — 盘中实时新闻快讯/热度/情感的信号检测

设计原则:
  - 纯实时: 每次调用都通过 data_source 拉取当下最新数据
  - 不依赖历史: 单次调用即可产出信号, 历史只用作辅助增强
  - 单次成单: detect() 一次调用必返回 DataFrame (空或非空)

7 个信号类:
  1. NewsFlashRateSignal       全市场快讯速率 (绝对阈值 + 可选历史 z-score)
  2. SourceAnomalySignal        特定源突增 (源间分布偏离)
  3. NewsConsensusSignal        多源同事件交叉确认
  4. RealtimeHotRankSignal      热度榜 TopN 进出
  5. StockNewsBurstSignal       个股新闻量爆发 (绝对阈值)
  6. MarketNewsIntensitySignal  全市场新闻强度 (源覆盖 + 总量)
  7. NewsFlashSentimentSignal   快讯情感突刺 (绝对情感分)
"""

from __future__ import annotations

import logging
import re
from datetime import datetime

import pandas as pd

from .base import SignalBase, SignalRegistry

logger = logging.getLogger(__name__)

_EMPTY = pd.DataFrame(columns=["date", "type", "direction", "strength", "metadata"])

# 情感评分惰性导入 (避免硬依赖)
_batch_score = None
try:
    from analysis_v2.data.news.sentiment_scorer import batch_score as _batch_score
except ImportError:
    try:
        from ..data.news.sentiment_scorer import batch_score as _batch_score
    except ImportError:
        logger.warning("sentiment_scorer 未找到, NewsFlashSentimentSignal 将退化")


###############################################################################
# 工具函数
###############################################################################


def _dedupe_flash(df: pd.DataFrame) -> pd.DataFrame:
    """基于 title 去重 (同一新闻多源转发)。"""
    if df.empty or "title" not in df.columns:
        return df
    return df.drop_duplicates(subset=["title"]).reset_index(drop=True)


def _norm_title(t: str) -> str:
    """标题归一化: 去标点+小写, 截前 40 字 (用于多源聚类)。"""
    if not isinstance(t, str):
        return ""
    return re.sub(r"[^\u4e00-\u9fff\w]", "", t.strip().lower())[:40]


def _today_str(end_date: str | None) -> str:
    return end_date or datetime.now().strftime("%Y-%m-%d")


def _safe_div(a: float, b: float, fallback: float = 1.0) -> float:
    if b < 1:
        b = fallback
    return a / b


###############################################################################
# 信号 #1: 全市场快讯速率
###############################################################################


@SignalRegistry.register
class NewsFlashRateSignal(SignalBase):
    """全市场快讯速率信号 — 当日快讯总量绝对阈值 + 源数量。

    实时检测, 不依赖历史:
      - 当日全市场去重快讯数 >= threshold_high → alert (突发新闻潮)
      - 当日全市场去重快讯数 <= threshold_low  → quiet (信息真空)
      - 多于 min_sources 个独立源同时在报 → 信号增强
    """

    name = "news_flash_rate"
    signal_type = "realtime_news"
    timeframe = "intraday"
    description = "全市场快讯速率异常 (绝对阈值, 不依赖历史)"
    tags = ["realtime", "news", "market", "anomaly"]

    def __init__(
        self,
        threshold_high: int = 80,
        threshold_low: int = 10,
        min_sources: int = 3,
        data_source=None,
    ):
        super().__init__(data_source)
        self.threshold_high = threshold_high
        self.threshold_low = threshold_low
        self.min_sources = min_sources

    def detect(self, symbol: str = "", end_date: str | None = None) -> pd.DataFrame:
        today = _today_str(end_date)
        df = self.data_source.get_news_flash(start_date=today, end_date=today)
        if df.empty:
            return _EMPTY
        df = _dedupe_flash(df)
        total = len(df)
        n_sources = int(df["source_id"].nunique()) if "source_id" in df.columns else 1

        if total >= self.threshold_high:
            direction = "alert"
            strength = min(1.0, total / (self.threshold_high * 2))
        elif total <= self.threshold_low:
            direction = "quiet"
            strength = min(1.0, (self.threshold_low - total) / self.threshold_low)
        else:
            return _EMPTY

        # 多源增强
        if n_sources >= self.min_sources:
            strength = min(1.0, strength * 1.2)

        return pd.DataFrame(
            [
                {
                    "date": today,
                    "type": self.name,
                    "direction": direction,
                    "strength": round(float(strength), 4),
                    "metadata": {
                        "total_flash": int(total),
                        "n_sources": n_sources,
                        "threshold_high": self.threshold_high,
                        "threshold_low": self.threshold_low,
                    },
                }
            ]
        )


###############################################################################
# 信号 #2: 特定新闻源突增
###############################################################################


@SignalRegistry.register
class SourceAnomalySignal(SignalBase):
    """特定新闻源突增信号 — 单源占比远超全市场均值。

    实时检测, 不依赖历史:
      - 当日某源快讯占比 = source_count / total_count
      - 占比 >= threshold (默认 50%) → 该源突增
      - 返回所有异常源 (可能多条信号)
    """

    name = "source_anomaly"
    signal_type = "realtime_news"
    timeframe = "intraday"
    description = "特定新闻源突增 (源占比异常)"
    tags = ["realtime", "news", "source", "anomaly"]

    def __init__(
        self, threshold_ratio: float = 0.5, min_count: int = 10, data_source=None
    ):
        super().__init__(data_source)
        self.threshold_ratio = threshold_ratio
        self.min_count = min_count

    def detect(self, symbol: str = "", end_date: str | None = None) -> pd.DataFrame:
        today = _today_str(end_date)
        df = self.data_source.get_news_flash(start_date=today, end_date=today)
        if df.empty or "source_id" not in df.columns:
            return _EMPTY
        df = _dedupe_flash(df)
        total = len(df)
        if total < self.min_count:
            return _EMPTY

        counts = df["source_id"].value_counts()
        signals = []
        for sid, cnt in counts.items():
            ratio = cnt / total
            if ratio >= self.threshold_ratio:
                signals.append(
                    {
                        "date": today,
                        "type": self.name,
                        "direction": "surge",
                        "strength": round(min(1.0, ratio), 4),
                        "metadata": {
                            "source_id": str(sid),
                            "source_count": int(cnt),
                            "total": int(total),
                            "ratio": round(float(ratio), 4),
                        },
                    }
                )
        return pd.DataFrame(signals) if signals else _EMPTY


###############################################################################
# 信号 #3: 多源同事件关注
###############################################################################


@SignalRegistry.register
class NewsConsensusSignal(SignalBase):
    """多源同事件关注信号 — 多个独立源同时报道同一标题。

    实时检测:
      - 标题归一化后聚类
      - 同标题被 >= min_sources 个独立源转发 → 共识事件
      - 共识数越多, 事件影响力越大
    """

    name = "news_consensus"
    signal_type = "realtime_news"
    timeframe = "intraday"
    description = "多源同事件交叉确认"
    tags = ["realtime", "news", "consensus"]

    def __init__(self, min_sources: int = 3, data_source=None):
        super().__init__(data_source)
        self.min_sources = min_sources

    def detect(self, symbol: str = "", end_date: str | None = None) -> pd.DataFrame:
        today = _today_str(end_date)
        df = self.data_source.get_news_flash(start_date=today, end_date=today)
        if df.empty or "title" not in df.columns or "source_id" not in df.columns:
            return _EMPTY
        df = df.dropna(subset=["title", "source_id"])
        df["_norm"] = df["title"].apply(_norm_title)
        df = df[df["_norm"].str.len() > 0]
        if df.empty:
            return _EMPTY

        grouped = df.groupby("_norm").agg(
            sources=("source_id", lambda x: sorted(set(x))),
            title=("title", "first"),
            count=("source_id", "nunique"),
        )
        consensus = grouped[grouped["count"] >= self.min_sources]
        if consensus.empty:
            return _EMPTY

        signals = []
        for _, row in consensus.iterrows():
            signals.append(
                {
                    "date": today,
                    "type": self.name,
                    "direction": "consensus",
                    "strength": round(min(1.0, row["count"] / 7.0), 4),
                    "metadata": {
                        "title": str(row["title"])[:80],
                        "sources": list(row["sources"]),
                        "n_sources": int(row["count"]),
                    },
                }
            )
        return pd.DataFrame(signals)


###############################################################################
# 信号 #4: 热度榜 TopN
###############################################################################


@SignalRegistry.register
class RealtimeHotRankSignal(SignalBase):
    """热度榜 TopN 信号 — 个股是否在东方财富热度榜前列。

    实时检测:
      - 拉取当前热度排名
      - 个股在 top_n 内 → 受市场关注 (buy 信号)
      - 排名越靠前, strength 越高
    """

    name = "realtime_hot_rank"
    signal_type = "realtime_news"
    timeframe = "intraday"
    description = "个股热度榜 TopN 进出"
    tags = ["realtime", "news", "heat"]

    def __init__(self, top_n: int = 20, data_source=None):
        super().__init__(data_source)
        self.top_n = top_n

    def detect(self, symbol: str = "", end_date: str | None = None) -> pd.DataFrame:
        if not symbol:
            return _EMPTY
        today = _today_str(end_date)
        df = self.data_source.get_stock_hot_rank(date=end_date)
        if df.empty or "hot_rank" not in df.columns or "symbol" not in df.columns:
            return _EMPTY

        # 归一化 symbol 格式匹配
        sym_clean = symbol.split(".", maxsplit=1)[0]
        row = df[df["symbol"].astype(str).str.contains(sym_clean, na=False)]
        if row.empty:
            return _EMPTY

        rank = int(row["hot_rank"].iloc[0])
        if rank > self.top_n:
            return _EMPTY

        return pd.DataFrame(
            [
                {
                    "date": today,
                    "type": self.name,
                    "direction": "buy",
                    "strength": round(max(0.1, 1.0 - rank / self.top_n), 4),
                    "metadata": {
                        "rank": rank,
                        "top_n": self.top_n,
                        "change_pct": float(row["change_pct"].iloc[0])
                        if "change_pct" in row.columns
                        else 0.0,
                        "stock_name": str(row["stock_name"].iloc[0])
                        if "stock_name" in row.columns
                        else "",
                    },
                }
            ]
        )


###############################################################################
# 信号 #5: 个股新闻量爆发
###############################################################################


@SignalRegistry.register
class StockNewsBurstSignal(SignalBase):
    """个股新闻量爆发信号 — 单股当日新闻量绝对阈值。

    实时检测, 不依赖该股历史:
      - 当日个股新闻数 >= threshold → 爆发
      - 结合实时情感评分判定 buy / sell
    """

    name = "stock_news_burst"
    signal_type = "realtime_news"
    timeframe = "intraday"
    description = "个股新闻量爆发 (绝对阈值)"
    tags = ["realtime", "news", "stock", "burst"]

    def __init__(self, threshold: int = 10, data_source=None):
        super().__init__(data_source)
        self.threshold = threshold

    def detect(self, symbol: str = "", end_date: str | None = None) -> pd.DataFrame:
        if not symbol:
            return _EMPTY
        today = _today_str(end_date)
        df = self.data_source.get_stock_news(
            symbol=symbol, start_date=today, end_date=today, limit=200
        )
        if df.empty:
            return _EMPTY
        cnt = len(df)
        if cnt < self.threshold:
            return _EMPTY

        # 方向判断: 综合情感 + 标题关键词
        sent_mean = 0.0
        direction = "neutral"
        if _batch_score is not None and "title" in df.columns:
            try:
                scored = _batch_score(df, text_column="title")
                sent_mean = float(scored["sentiment_score"].mean())
            except Exception as e:
                logger.warning("StockNewsBurstSignal sentiment failed: %s", e)

        # 方向: 情感分 >= 0.15 时用情感; 否则检查标题关键词
        if abs(sent_mean) >= 0.15:
            direction = "buy" if sent_mean > 0 else "sell"
        elif "title" in df.columns:
            all_titles = " ".join(df["title"].astype(str))
            up_words = {
                "涨",
                "升",
                "突破",
                "新高",
                "利好",
                "增持",
                "买入",
                "大涨",
                "涨停",
                "拉升",
                "走强",
                "回升",
                "反弹",
                "推荐",
            }
            down_words = {
                "跌",
                "降",
                "破位",
                "新低",
                "利空",
                "减持",
                "卖出",
                "大跌",
                "跌停",
                "跳水",
                "走弱",
                "回落",
                "下调",
                "回避",
                "风险",
            }
            # 中文字符 — 优先用中文内容判断
            import re

            cn_chars = re.findall(r"[\u4e00-\u9fff]+", all_titles)
            if cn_chars:
                up_score = sum(1 for w in up_words if w in all_titles)
                down_score = sum(1 for w in down_words if w in all_titles)
                if up_score > down_score:
                    direction = "buy"
                elif down_score > up_score:
                    direction = "sell"
            # 无中文标题 → 纯代码/数字信息 → 保持 neutral

        strength = min(1.0, cnt / (self.threshold * 3))

        return pd.DataFrame(
            [
                {
                    "date": today,
                    "symbol": symbol,
                    "type": self.name,
                    "direction": direction,
                    "strength": round(float(strength), 4),
                    "metadata": {
                        "news_count": int(cnt),
                        "threshold": self.threshold,
                        "sentiment_mean": round(sent_mean, 4),
                    },
                }
            ]
        )


###############################################################################
# 信号 #6: 全市场新闻强度
###############################################################################


@SignalRegistry.register
class MarketNewsIntensitySignal(SignalBase):
    """全市场新闻强度信号 — 当日所有金融源活跃度。

    实时检测:
      - 拉取当日全量快讯
      - 覆盖源数 + 总新闻量
      - 总量 >= threshold_high 或 源覆盖 >= min_sources → active
      - 总量 <= threshold_low → quiet
    """

    name = "market_news_intensity"
    signal_type = "realtime_news"
    timeframe = "intraday"
    description = "全市场新闻强度 (源覆盖 + 总量)"
    tags = ["realtime", "news", "market", "intensity"]

    def __init__(
        self,
        threshold_high: int = 60,
        threshold_low: int = 15,
        min_sources: int = 5,
        data_source=None,
    ):
        super().__init__(data_source)
        self.threshold_high = threshold_high
        self.threshold_low = threshold_low
        self.min_sources = min_sources

    def detect(self, symbol: str = "", end_date: str | None = None) -> pd.DataFrame:
        today = _today_str(end_date)
        df = self.data_source.get_news_flash(start_date=today, end_date=today)
        if df.empty:
            return _EMPTY
        df = _dedupe_flash(df)
        total = len(df)
        n_sources = int(df["source_id"].nunique()) if "source_id" in df.columns else 1

        # 强度 = 总量 + 源覆盖
        if total >= self.threshold_high and n_sources >= self.min_sources:
            direction = "active"
            strength = min(1.0, (total / self.threshold_high + n_sources / 8) / 2)
        elif total <= self.threshold_low:
            direction = "quiet"
            strength = min(1.0, (self.threshold_low - total) / self.threshold_low)
        else:
            return _EMPTY

        return pd.DataFrame(
            [
                {
                    "date": today,
                    "type": self.name,
                    "direction": direction,
                    "strength": round(float(strength), 4),
                    "metadata": {
                        "total": int(total),
                        "n_sources": n_sources,
                        "sources": sorted(df["source_id"].unique().tolist())
                        if "source_id" in df.columns
                        else [],
                    },
                }
            ]
        )


###############################################################################
# 信号 #7: 快讯情感突刺
###############################################################################


@SignalRegistry.register
class NewsFlashSentimentSignal(SignalBase):
    """快讯情感突刺信号 — 当日快讯情感分数极值。

    实时检测, 不依赖历史:
      - 拉取当日全量快讯
      - 调 sentiment_scorer 即时评分
      - 情感均值 >= positive_threshold → positive
      - 情感均值 <= negative_threshold → negative
    """

    name = "news_flash_sentiment"
    signal_type = "realtime_news"
    timeframe = "intraday"
    description = "快讯情感突刺 (绝对情感分)"
    tags = ["realtime", "news", "sentiment"]

    def __init__(
        self,
        positive_threshold: float = 0.15,
        negative_threshold: float = -0.15,
        min_news: int = 10,
        data_source=None,
    ):
        super().__init__(data_source)
        self.positive_threshold = positive_threshold
        self.negative_threshold = negative_threshold
        self.min_news = min_news

    def detect(self, symbol: str = "", end_date: str | None = None) -> pd.DataFrame:
        if _batch_score is None:
            return _EMPTY
        today = _today_str(end_date)
        df = self.data_source.get_news_flash(start_date=today, end_date=today)
        if df.empty or "title" not in df.columns:
            return _EMPTY
        df = _dedupe_flash(df)
        if len(df) < self.min_news:
            return _EMPTY

        try:
            scored = _batch_score(df, text_column="title")
        except Exception as e:
            logger.warning("NewsFlashSentimentSignal score failed: %s", e)
            return _EMPTY

        sent_mean = float(scored["sentiment_score"].mean())
        sent_std = float(scored["sentiment_score"].std(ddof=0))
        pos_ratio = float((scored["sentiment_score"] > 0).mean())
        neg_ratio = float((scored["sentiment_score"] < 0).mean())

        if sent_mean >= self.positive_threshold:
            direction = "positive"
            strength = min(1.0, sent_mean)
        elif sent_mean <= self.negative_threshold:
            direction = "negative"
            strength = min(1.0, abs(sent_mean))
        else:
            return _EMPTY

        return pd.DataFrame(
            [
                {
                    "date": today,
                    "type": self.name,
                    "direction": direction,
                    "strength": round(float(strength), 4),
                    "metadata": {
                        "sentiment_mean": round(sent_mean, 4),
                        "sentiment_std": round(sent_std, 4),
                        "n_news": len(scored),
                        "positive_ratio": round(pos_ratio, 4),
                        "negative_ratio": round(neg_ratio, 4),
                    },
                }
            ]
        )


__all__ = [
    "MarketNewsIntensitySignal",
    "NewsConsensusSignal",
    "NewsFlashRateSignal",
    "NewsFlashSentimentSignal",
    "RealtimeHotRankSignal",
    "SourceAnomalySignal",
    "StockNewsBurstSignal",
]
