"""
LLM 驱动因子 (category=llm)

基于 LLM 对公告、互动易、业绩预告、新闻的语义理解，生成多维评分因子。

所有因子数据源为已缓存的 Parquet 数据，通过 StorageDataSource 读取，
使用对应 LLMScorer 进行结构化打分，结果缓存到 data_cache/temp/llm_cache/。

实时调用开关（P2）：compute() 默认不会现场调用 LLM——因子计算过程中
发起网络调用会带来费用、非确定性、不可复现（同一因子在不同时刻算出不同
值）等问题，且与 CLAUDE.md 中"策略内不执行 ML 模型推理，由预计算好的分数
面板传入"的依赖倒置原则同类。默认行为：直接返回空 Series 并记录 warning。
需要交互式调试时设置环境变量 ANALYSIS_LLM_LIVE=1 显式开启现场调用。
离线批量预打分（写入 data_cache/temp/llm_cache/）目前尚无独立入口，是
后续工作项，不在本次修复范围内。
"""

from __future__ import annotations

import json
import logging
import os
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from analysis_v2.core.config import CACHE_DIR
from analysis_v2.data import build_production_view

from .base import FactorBase, FactorRegistry

if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

_LLM_CACHE = CACHE_DIR / "temp" / "llm_cache"


def _live_llm_enabled() -> bool:
    """现场调用 LLM 是否开启，默认关闭。见模块 docstring。"""
    return os.getenv("ANALYSIS_LLM_LIVE", "").lower() in ("1", "true", "yes")


def _llm_cache_path(domain: str, date: str, prompt_version: str = "v1") -> Path:
    """按 domain/prompt_version 分层缓存 — prompt 一改版本号一变，
    旧版本缓存自动失效而不会被误读（见 data/news/llm_scorer.py 的 PROMPT_VERSION）。"""
    p = _LLM_CACHE / domain / prompt_version
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{date}.json"


def _load_llm_cache(domain: str, date: str, prompt_version: str = "v1") -> dict | None:
    p = _llm_cache_path(domain, date, prompt_version)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def _save_llm_cache(domain: str, date: str, data: dict, prompt_version: str = "v1"):
    p = _llm_cache_path(domain, date, prompt_version)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _get_data_source():
    return build_production_view()


# ═══════════════════════════════════════════════════════════════
# 互动问答因子
# ═══════════════════════════════════════════════════════════════


@FactorRegistry.register("llm_qa_sentiment", aliases=["LLM_QA_SENT"])
class LLMQASentimentFactor(FactorBase):
    name = "llm_qa_sentiment"
    category = "llm"
    description = "互动问答 LLM 情感得分（董秘回答积极性）"
    detail = (
        "数据来源：interactive_qa 缓存表，调用 LLM 对问答对进行结构化评分\n"
        "经济含义：管理层对投资者问题的回答态度和积极性\n"
        "取值范围：-1.0 ~ 1.0，正值=积极回应，负值=消极应付\n"
        "与词典法的差异：LLM 可理解回答的语义和语境，非关键词匹配"
    )
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        if not _live_llm_enabled():
            logger.warning(
                "llm_qa_sentiment: live LLM calls disabled (set "
                "ANALYSIS_LLM_LIVE=1 to enable); returning empty Series for %s",
                symbol,
            )
            return pd.Series(dtype=float)
        try:
            ds = _get_data_source()
            qa = ds.get_interactive_qa(symbol=symbol, limit=500)
            if qa is None or qa.empty or "answer" not in qa.columns:
                return pd.Series(dtype=float)

            from analysis_v2.data.news.scorers import QALLMScorer

            scorer = QALLMScorer()

            scores = []
            for _, row in qa.iterrows():
                text = str(row.get("answer", ""))
                ctx = {"question": str(row.get("question", ""))}
                detail = scorer.score_detailed(text, ctx)
                scores.append(
                    {
                        "date": row.get("q_date", row.get("announce_date")),
                        "score": detail.emotional_score,
                    }
                )

            if not scores:
                return pd.Series(dtype=float)
            daily = pd.DataFrame(scores)
            daily["date"] = pd.to_datetime(daily["date"]).dt.normalize()
            return daily.groupby("date")["score"].mean().sort_index()
        except Exception as e:
            logger.warning("llm_qa_sentiment compute failed for %s: %s", symbol, e)
            return pd.Series(dtype=float)


@FactorRegistry.register("llm_qa_evasion", aliases=["LLM_QA_EVADE"])
class LLMQAEvasionFactor(FactorBase):
    name = "llm_qa_evasion"
    category = "llm"
    description = "互动问答管理层回避率"
    detail = (
        "数据来源：interactive_qa 缓存表，LLM 评估回答是否回避投资者问题\n"
        "经济含义：管理层沟通透明度，回避率越高说明越不愿正面回应\n"
        "取值范围：0.0 ~ 1.0，0=正面回答，1=完全回避\n"
        "信号含义：回避率高通常对应负面信息隐藏倾向"
    )
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        if not _live_llm_enabled():
            logger.warning(
                "llm_qa_evasion: live LLM calls disabled (set "
                "ANALYSIS_LLM_LIVE=1 to enable); returning empty Series for %s",
                symbol,
            )
            return pd.Series(dtype=float)
        try:
            ds = _get_data_source()
            qa = ds.get_interactive_qa(symbol=symbol, limit=500)
            if qa is None or qa.empty or "answer" not in qa.columns:
                return pd.Series(dtype=float)

            from analysis_v2.data.news.scorers import QALLMScorer

            scorer = QALLMScorer()

            scores = []
            for _, row in qa.iterrows():
                text = str(row.get("answer", ""))
                ctx = {"question": str(row.get("question", ""))}
                detail = scorer.score_detailed(text, ctx)
                evasion = detail.get("evasion_score", 0.0)
                scores.append(
                    {
                        "date": row.get("q_date", row.get("announce_date")),
                        "evasion": float(evasion),
                    }
                )

            if not scores:
                return pd.Series(dtype=float)
            daily = pd.DataFrame(scores)
            daily["date"] = pd.to_datetime(daily["date"]).dt.normalize()
            return daily.groupby("date")["evasion"].mean().sort_index()
        except Exception as e:
            logger.warning("llm_qa_evasion compute failed for %s: %s", symbol, e)
            return pd.Series(dtype=float)


# ═══════════════════════════════════════════════════════════════
# 公告影响因子
# ═══════════════════════════════════════════════════════════════


@FactorRegistry.register("llm_announcement_impact", aliases=["LLM_ANN_IMPACT"])
class LLMAnnouncementImpactFactor(FactorBase):
    name = "llm_announcement_impact"
    category = "llm"
    description = "公告 LLM 影响评分"
    detail = (
        "数据来源：stock_announcement 缓存表，LLM 评估公告对股价的预期影响\n"
        "经济含义：公告事件对股价的潜在利好/利空程度\n"
        "取值范围：-1.0 ~ 1.0，正值=利好，负值=利空\n"
        "与公告计数因子的差异：announcement_count 只算数量，本因子理解内容"
    )
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        if not _live_llm_enabled():
            logger.warning(
                "llm_announcement_impact: live LLM calls disabled (set "
                "ANALYSIS_LLM_LIVE=1 to enable); returning empty Series for %s",
                symbol,
            )
            return pd.Series(dtype=float)
        try:
            ds = _get_data_source()
            ann = ds.get_stock_announcement(symbol=symbol, end_date=end_date, limit=500)
            if ann is None or ann.empty or "title" not in ann.columns:
                return pd.Series(dtype=float)

            from analysis_v2.data.news.scorers import AnnouncementLLMScorer

            scorer = AnnouncementLLMScorer()

            records = []
            for _, row in ann.iterrows():
                title = str(row.get("title", ""))
                ctx = {"category": str(row.get("category", "")), "symbol": symbol}
                detail = scorer.score_detailed(title, ctx)
                records.append(
                    {
                        "date": row.get("announce_date"),
                        "score": detail.emotional_score,
                    }
                )

            if not records:
                return pd.Series(dtype=float)
            daily = pd.DataFrame(records)
            daily["date"] = pd.to_datetime(daily["date"]).dt.normalize()
            return daily.groupby("date")["score"].mean().sort_index()
        except Exception as e:
            logger.warning("llm_announcement_impact failed for %s: %s", symbol, e)
            return pd.Series(dtype=float)


# ═══════════════════════════════════════════════════════════════
# 业绩预告超预期因子
# ═══════════════════════════════════════════════════════════════


@FactorRegistry.register("llm_forecast_impact", aliases=["LLM_FCAST_IMP"])
class LLMForecastImpactFactor(FactorBase):
    name = "llm_forecast_impact"
    category = "llm"
    description = "业绩预告 LLM 超预期评分"
    detail = (
        "数据来源：performance_forecast 缓存表，LLM 评估业绩预告的超预期程度\n"
        "经济含义：实际业绩相对于市场预期的偏离方向和幅度\n"
        "取值范围：-1.0 ~ 1.0，正=超预期，负=低于预期\n"
        "与 PerformanceWarningSignal 关键词法的差异：LLM 结合数值和预告类型综合判断"
    )
    error_policy = "tolerant"
    min_history = 0

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        if not _live_llm_enabled():
            logger.warning(
                "llm_forecast_impact: live LLM calls disabled (set "
                "ANALYSIS_LLM_LIVE=1 to enable); returning empty Series for %s",
                symbol,
            )
            return pd.Series(dtype=float)
        try:
            ds = _get_data_source()
            pf = ds.get_performance_forecast(symbol=symbol)
            if pf is None or pf.empty:
                return pd.Series(dtype=float)

            from analysis_v2.data.news.scorers import ForecastLLMScorer

            scorer = ForecastLLMScorer()

            records = []
            for _, row in pf.iterrows():
                text = str(row.get("title", ""))
                ctx = {
                    "forecast_type": str(row.get("forecast_type", "")),
                    "net_profit_lower": row.get("net_profit_lower"),
                    "net_profit_upper": row.get("net_profit_upper"),
                    "change_ratio_lower": row.get("change_ratio_lower"),
                    "change_ratio_upper": row.get("change_ratio_upper"),
                    "period": str(row.get("period", "")),
                }
                detail = scorer.score_detailed(text, ctx)
                records.append(
                    {
                        "date": row.get("announce_date"),
                        "score": detail.emotional_score,
                    }
                )

            if not records:
                return pd.Series(dtype=float)
            daily = pd.DataFrame(records)
            daily["date"] = pd.to_datetime(daily["date"]).dt.normalize()
            return daily.groupby("date")["score"].mean().sort_index()
        except Exception as e:
            logger.warning("llm_forecast_impact failed for %s: %s", symbol, e)
            return pd.Series(dtype=float)


# ═══════════════════════════════════════════════════════════════
# 新闻 LLM 情感因子（替代词典法）
# ═══════════════════════════════════════════════════════════════


@FactorRegistry.register("llm_news_sentiment_v2", aliases=["LLM_NEWS_SENT"])
class LLMNewsSentimentFactor(FactorBase):
    name = "llm_news_sentiment_v2"
    category = "llm"
    description = "新闻 LLM 情感评分 (替代词典法)"
    detail = (
        "数据来源：NewsNow 金融新闻 + LLM 语义分析\n"
        "经济含义：LLM 理解的新闻情感，可处理复合语义\n"
        "取值范围：-1.0 ~ 1.0\n"
        '与词典法的差异：可理解"亏损收窄"=利好,"增长放缓"=利空等复合语义'
    )
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        if not _live_llm_enabled():
            logger.warning(
                "llm_news_sentiment_v2: live LLM calls disabled (set "
                "ANALYSIS_LLM_LIVE=1 to enable); returning empty Series for %s",
                symbol,
            )
            return pd.Series(dtype=float)
        try:
            ds = _get_data_source()
            news = ds.get_news_data("wallstreetcn-quick", limit=200)
            if news is None or news.empty:
                return pd.Series(dtype=float)

            from analysis_v2.data.news.scorers import NewsLLMScorer

            scorer = NewsLLMScorer()

            from analysis_v2.data.news.entity_linking import stock_name_to_code

            scores = []
            for _, row in news.iterrows():
                title = str(row.get("title", ""))
                matched = stock_name_to_code(title)
                if symbol not in matched:
                    continue
                detail = scorer.score_detailed(title)
                pub_date = row.get("pub_date")
                scores.append(
                    {
                        "date": pub_date,
                        "score": detail.emotional_score,
                    }
                )

            if not scores:
                return pd.Series(dtype=float)
            daily = pd.DataFrame(scores)
            daily["date"] = pd.to_datetime(daily["date"]).dt.normalize()
            daily = daily.groupby("date")["score"].mean().sort_index()
            if daily.empty:
                return daily
            roll_mean = daily.rolling(window=20, min_periods=5).mean()
            roll_std = daily.rolling(window=20, min_periods=5).std().replace(0, np.nan)
            zscore = (daily - roll_mean) / roll_std
            return zscore.fillna(0.0)
        except Exception as e:
            logger.warning("llm_news_sentiment_v2 failed for %s: %s", symbol, e)
            return pd.Series(dtype=float)


__all__ = [
    "LLMAnnouncementImpactFactor",
    "LLMForecastImpactFactor",
    "LLMNewsSentimentFactor",
    "LLMQAEvasionFactor",
    "LLMQASentimentFactor",
]
