"""
LLM 驱动信号模块 — 基于 LLM 打分的事件信号

信号列表:
  - LLMAnnouncementAlert:     公告利好/利空突现（LLM 评分绝对值 > threshold）
  - LLMQAEvasionAlert:        管理层回避率异常升高
  - LLMForecastBeat:          业绩预告超预期信号（含正负）
  - LLMNewsSentimentBreak:    LLM 与词典法评分分歧（LLM 发现了词典漏判）
"""

from __future__ import annotations

import logging

import pandas as pd

from .base import SignalBase

logger = logging.getLogger(__name__)

_EMPTY = pd.DataFrame(columns=["date", "type", "direction", "strength", "metadata"])


class LLMAnnouncementAlert(SignalBase):
    name = "llm_announcement_alert"
    signal_type = "llm"
    description = "公告利好/利空信号: LLM影响评分绝对值 > threshold"
    tags = ["llm", "announcement"]

    def __init__(self, threshold: float = 0.7, data_source=None):
        super().__init__(data_source)
        self.threshold = threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            df = self.data_source.get_stock_announcement(
                symbol=symbol, end_date=end_date, limit=200
            )
            if df is None or df.empty:
                return _EMPTY

            from analysis_v2.data.news.scorers import AnnouncementLLMScorer

            scorer = AnnouncementLLMScorer()

            signals = []
            for _, row in df.iterrows():
                title = str(row.get("title", ""))
                ctx = {"category": str(row.get("category", "")), "symbol": symbol}
                detail = scorer.score_detailed(title, ctx)
                score = detail.emotional_score
                if abs(score) >= self.threshold:
                    direction = "buy" if score > 0 else "sell"
                    signals.append(
                        {
                            "date": str(row.get("announce_date", end_date or ""))[:10],
                            "type": "llm_announcement_alert",
                            "direction": direction,
                            "strength": min(1.0, abs(score)),
                            "metadata": {
                                "title": title[:80],
                                "llm_score": score,
                                "magnitude": detail.magnitude,
                                "reasoning": detail.reasoning,
                                "is_fallback": detail.is_fallback,
                            },
                        }
                    )
            return pd.DataFrame(signals) if signals else _EMPTY
        except Exception as e:
            logger.warning("LLMAnnouncementAlert failed for %s: %s", symbol, e)
            return _EMPTY


class LLMQAEvasionAlert(SignalBase):
    name = "llm_qa_evasion_alert"
    signal_type = "llm"
    description = "管理层回避率异常升高信号: evasion_score > threshold"
    tags = ["llm", "qa"]

    def __init__(self, threshold: float = 0.6, data_source=None):
        super().__init__(data_source)
        self.threshold = threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            df = self.data_source.get_interactive_qa(symbol=symbol, limit=200)
            if df is None or df.empty:
                return _EMPTY

            from analysis_v2.data.news.scorers import QALLMScorer

            scorer = QALLMScorer()

            signals = []
            for _, row in df.iterrows():
                answer = str(row.get("answer", ""))
                ctx = {"question": str(row.get("question", ""))}
                detail = scorer.score_detailed(answer, ctx)
                evasion = detail.get("evasion_score", 0.0)
                if evasion >= self.threshold and detail.confidence > 0.5:
                    signals.append(
                        {
                            "date": str(row.get("q_date", end_date or ""))[:10],
                            "type": "llm_qa_evasion_alert",
                            "direction": "sell",
                            "strength": min(1.0, evasion),
                            "metadata": {
                                "question": str(row.get("question", ""))[:80],
                                "evasion_score": evasion,
                                "event_type": detail.event_type,
                                "is_fallback": detail.is_fallback,
                            },
                        }
                    )
            return pd.DataFrame(signals) if signals else _EMPTY
        except Exception as e:
            logger.warning("LLMQAEvasionAlert failed for %s: %s", symbol, e)
            return _EMPTY


class LLMForecastBeatSignal(SignalBase):
    name = "llm_forecast_beat"
    signal_type = "llm"
    description = "业绩预告超预期信号: |emotional_score| > threshold"
    tags = ["llm", "forecast"]

    def __init__(self, threshold: float = 0.5, data_source=None):
        super().__init__(data_source)
        self.threshold = threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            df = self.data_source.get_performance_forecast(symbol)
            if df is None or df.empty:
                return _EMPTY

            from analysis_v2.data.news.scorers import ForecastLLMScorer

            scorer = ForecastLLMScorer()

            signals = []
            for _, row in df.iterrows():
                text = str(row.get("title", ""))
                ctx = {
                    "forecast_type": str(row.get("forecast_type", "")),
                    "net_profit_lower": row.get("net_profit_lower"),
                    "net_profit_upper": row.get("net_profit_upper"),
                    "change_ratio_lower": row.get("change_ratio_lower"),
                    "change_ratio_upper": row.get("change_ratio_upper"),
                }
                detail = scorer.score_detailed(text, ctx)
                score = detail.emotional_score
                if abs(score) >= self.threshold:
                    direction = "buy" if score > 0 else "sell"
                    signals.append(
                        {
                            "date": str(row.get("announce_date", end_date or ""))[:10],
                            "type": "llm_forecast_beat",
                            "direction": direction,
                            "strength": min(1.0, abs(score)),
                            "metadata": {
                                "forecast_type": str(row.get("forecast_type", "")),
                                "llm_score": score,
                                "event_type": detail.event_type,
                                "period": str(row.get("period", "")),
                                "is_fallback": detail.is_fallback,
                            },
                        }
                    )
            return pd.DataFrame(signals) if signals else _EMPTY
        except Exception as e:
            logger.warning("LLMForecastBeatSignal failed for %s: %s", symbol, e)
            return _EMPTY


class LLMNewsSentimentBreakSignal(SignalBase):
    name = "llm_news_sentiment_break"
    signal_type = "llm"
    description = "LLM与词典法情感评分分歧信号: |llm_score - rule_score| > threshold"
    tags = ["llm", "news"]

    def __init__(self, threshold: float = 0.4, data_source=None):
        super().__init__(data_source)
        self.threshold = threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            df = self.data_source.get_news_data("wallstreetcn-quick", limit=200)
            if df is None or df.empty:
                return _EMPTY

            from analysis_v2.data.news.entity_linking import stock_name_to_code
            from analysis_v2.data.news.scorers import NewsLLMScorer
            from analysis_v2.data.news.sentiment_scorer import score_sentiment

            scorer = NewsLLMScorer()

            signals = []
            for _, row in df.iterrows():
                title = str(row.get("title", ""))
                matched = stock_name_to_code(title)
                if symbol not in matched:
                    continue

                llm_detail = scorer.score_detailed(title)
                llm_score = llm_detail.emotional_score
                rule_score = score_sentiment(title)
                diff = llm_score - rule_score

                if abs(diff) >= self.threshold:
                    direction = "buy" if llm_score > rule_score else "sell"
                    # LLM 正于词典意味着 LLM 发现了词典没看到的利好（反之亦然）
                    signals.append(
                        {
                            "date": str(row.get("pub_date", end_date or ""))[:10],
                            "type": "llm_news_sentiment_break",
                            "direction": direction,
                            "strength": min(1.0, abs(diff)),
                            "metadata": {
                                "title": title[:80],
                                "llm_score": llm_score,
                                "rule_score": rule_score,
                                "diff": diff,
                                "reasoning": llm_detail.reasoning,
                                "is_fallback": llm_detail.is_fallback,
                            },
                        }
                    )
            return pd.DataFrame(signals) if signals else _EMPTY
        except Exception as e:
            logger.warning("LLMNewsSentimentBreakSignal failed for %s: %s", symbol, e)
            return _EMPTY


__all__ = [
    "LLMAnnouncementAlert",
    "LLMForecastBeatSignal",
    "LLMNewsSentimentBreakSignal",
    "LLMQAEvasionAlert",
]
