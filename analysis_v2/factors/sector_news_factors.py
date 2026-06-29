"""板块/概念新闻因子 (category=news)

板块级:
  industry_sentiment_mean      板块情感均值
  industry_sentiment_momentum  板块情感趋势 (5d-20d)
  industry_news_coverage       板块新闻覆盖度
  industry_news_breadth        板块积极面广度
  industry_composite_score     板块综合评分

概念级:
  concept_heat                 概念热度
  concept_sentiment            概念情感均值
  concept_stock_coverage       概念涉及股票数
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.news.concept_extractor import compute_concept_heat, load_concepts
from ..data.news.sector_aggregator import aggregate_industry_sentiment
from .base import FactorBase, FactorRegistry

# ═══════════════════════════════════════════════════════════════
# 板块级因子
# ═══════════════════════════════════════════════════════════════

_INDUSTRY_CACHE: dict[str, pd.DataFrame] = {}


def _get_industry_df(date: str, level: str = "sw_l1") -> pd.DataFrame:
    key = f"{date}_{level}"
    if key not in _INDUSTRY_CACHE:
        df = aggregate_industry_sentiment(date, level=level)
        if df is not None and not df.empty:
            _INDUSTRY_CACHE[key] = df
    return _INDUSTRY_CACHE.get(key, pd.DataFrame())


@FactorRegistry.register("industry_sentiment_mean", aliases=["IND_SENT_MEAN"])
class IndustrySentimentMean(FactorBase):
    name = "industry_sentiment_mean"
    category = "news"
    description = "板块情感均值"
    detail = "申万一级行业内所有有新闻股票的 sentiment_mean 均值"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide
        ctx = get_or_create_ctx(_ctx, symbols, end_date, start_date, self.data_source, self.min_history, **kwargs)
        if end_date is None:
            return pd.DataFrame()
        df = _get_industry_df(end_date, level="sw_l1")
        if df.empty or "sentiment_mean" not in df.columns:
            return pd.DataFrame()
        ind_map = _get_symbol_industry_map(ctx)
        vals = np.full(len(symbols), np.nan)
        for i, sym in enumerate(symbols):
            ind = ind_map.get(sym)
            if ind is not None:
                row = df[df["industry"] == ind]
                if not row.empty:
                    vals[i] = row["sentiment_mean"].iloc[0]
        return vec_to_wide(vals, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("industry_news_coverage", aliases=["IND_COVERAGE"])
class IndustryNewsCoverage(FactorBase):
    name = "industry_news_coverage"
    category = "news"
    description = "板块新闻覆盖度"
    detail = "板块内有新闻的股票数 / 板块总股票数"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide
        ctx = get_or_create_ctx(_ctx, symbols, end_date, start_date, self.data_source, self.min_history, **kwargs)
        if end_date is None:
            return pd.DataFrame()
        df = _get_industry_df(end_date, level="sw_l1")
        if df.empty or "coverage_ratio" not in df.columns:
            return pd.DataFrame()
        ind_map = _get_symbol_industry_map(ctx)
        vals = np.full(len(symbols), np.nan)
        for i, sym in enumerate(symbols):
            ind = ind_map.get(sym)
            if ind is not None:
                row = df[df["industry"] == ind]
                if not row.empty:
                    vals[i] = row["coverage_ratio"].iloc[0]
        return vec_to_wide(vals, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("industry_news_breadth", aliases=["IND_BREADTH"])
class IndustryNewsBreadth(FactorBase):
    name = "industry_news_breadth"
    category = "news"
    description = "板块积极面广度"
    detail = "板块内正面情感股票数 / 有新闻股票总数"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide
        ctx = get_or_create_ctx(_ctx, symbols, end_date, start_date, self.data_source, self.min_history, **kwargs)
        if end_date is None:
            return pd.DataFrame()
        df = _get_industry_df(end_date, level="sw_l1")
        if df.empty or "positive_ratio" not in df.columns:
            return pd.DataFrame()
        ind_map = _get_symbol_industry_map(ctx)
        vals = np.full(len(symbols), np.nan)
        for i, sym in enumerate(symbols):
            ind = ind_map.get(sym)
            if ind is not None:
                row = df[df["industry"] == ind]
                if not row.empty:
                    vals[i] = row["positive_ratio"].iloc[0]
        return vec_to_wide(vals, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("industry_news_momentum", aliases=["IND_MOMENTUM"])
class IndustryNewsMomentum(FactorBase):
    name = "industry_news_momentum"
    category = "news"
    description = "板块情感趋势 (5d - 20d 均值差)"
    detail = "衡量板块情感是在改善还是恶化"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide
        ctx = get_or_create_ctx(_ctx, symbols, end_date, start_date, self.data_source, self.min_history, **kwargs)
        if end_date is None or start_date is None:
            return pd.DataFrame()

        dates = pd.bdate_rng(start_date, end_date)[-20:]
        ind_map = _get_symbol_industry_map(ctx)
        vals = np.full(len(symbols), np.nan)

        for i, sym in enumerate(symbols):
            ind = ind_map.get(sym)
            if ind is None:
                continue
            sentiments = []
            for d in dates:
                ds = d.strftime("%Y-%m-%d")
                df = _get_industry_df(ds, level="sw_l1")
                if not df.empty:
                    row = df[df["industry"] == ind]
                    if not row.empty:
                        sentiments.append(row["sentiment_mean"].iloc[0])
            if len(sentiments) >= 20:
                ma5 = np.mean(sentiments[-5:])
                ma20 = np.mean(sentiments)
                vals[i] = ma5 - ma20
        return vec_to_wide(vals, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("industry_composite_score", aliases=["IND_COMPOSITE"])
class IndustryCompositeScore(FactorBase):
    name = "industry_composite_score"
    category = "news"
    description = "板块综合评分"
    detail = "= 情感动量*40% + 覆盖率*25% + 积极面*25% + 信号*10%"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide
        ctx = get_or_create_ctx(_ctx, symbols, end_date, start_date, self.data_source, self.min_history, **kwargs)
        if end_date is None:
            return pd.DataFrame()

        df = _get_industry_df(end_date, level="sw_l1")
        if df.empty:
            return pd.DataFrame()

        ind_map = _get_symbol_industry_map(ctx)
        vals = np.full(len(symbols), np.nan)

        for i, sym in enumerate(symbols):
            ind = ind_map.get(sym)
            if ind is not None:
                row = df[df["industry"] == ind]
                if not row.empty:
                    r = row.iloc[0]
                    vals[i] = (
                        r.get("sentiment_zscore_mean", 0) * 0.4
                        + r.get("coverage_ratio", 0) * 0.25
                        + r.get("positive_ratio", 0) * 0.25
                    )
        return vec_to_wide(vals, ctx, symbols, start_date, self.name, **kwargs)


# ═══════════════════════════════════════════════════════════════
# 概念级因子
# ═══════════════════════════════════════════════════════════════

_CONCEPT_CACHE: dict[str, pd.DataFrame] = {}
_CONCEPT_STOCK_MAP_CACHE: dict[str, set[str]] = {}


def _get_concept_df(date: str) -> pd.DataFrame:
    if date not in _CONCEPT_CACHE:
        df = compute_concept_heat(date)
        if df is not None and not df.empty:
            _CONCEPT_CACHE[date] = df
    return _CONCEPT_CACHE.get(date, pd.DataFrame())


@FactorRegistry.register("concept_heat", aliases=["CONCEPT_HEAT"])
class ConceptHeat(FactorBase):
    name = "concept_heat"
    category = "news"
    description = "概念热度 (当日提及量)"
    detail = "LLM 发现的热点概念在当日新闻中被提及的次数"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide
        ctx = get_or_create_ctx(_ctx, symbols, end_date, start_date, self.data_source, self.min_history, **kwargs)
        if end_date is None:
            return pd.DataFrame()
        df = _get_concept_df(end_date)
        if df.empty:
            return pd.DataFrame()
        concepts = load_concepts()
        stk_map = _build_concept_stock_map(df, concepts)
        vals = np.full(len(symbols), np.nan)
        for i, sym in enumerate(symbols):
            for concept, stocks in stk_map.items():
                if sym in stocks:
                    row = df[df["concept"] == concept]
                    if not row.empty:
                        v = vals[i]
                        vals[i] = row["mention_count"].iloc[0] if pd.isna(v) else v + row["mention_count"].iloc[0]
        return vec_to_wide(vals, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("concept_sentiment", aliases=["CONCEPT_SENT"])
class ConceptSentiment(FactorBase):
    name = "concept_sentiment"
    category = "news"
    description = "概念情感均值"
    detail = "涉及该概念的新闻情感平均分"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide
        ctx = get_or_create_ctx(_ctx, symbols, end_date, start_date, self.data_source, self.min_history, **kwargs)
        if end_date is None:
            return pd.DataFrame()
        df = _get_concept_df(end_date)
        if df.empty or "sentiment_mean" not in df.columns:
            return pd.DataFrame()
        concepts = load_concepts()
        stk_map = _build_concept_stock_map(df, concepts)
        vals = np.full(len(symbols), np.nan)
        for i, sym in enumerate(symbols):
            sents = []
            for concept, stocks in stk_map.items():
                if sym in stocks:
                    row = df[df["concept"] == concept]
                    if not row.empty:
                        sents.append(row["sentiment_mean"].iloc[0])
            if sents:
                vals[i] = np.mean(sents)
        return vec_to_wide(vals, ctx, symbols, start_date, self.name, **kwargs)


def _get_symbol_industry_map(ctx) -> dict[str, str]:
    """从 ctx 获取 symbol → 申万一级行业 映射"""
    try:
        df = ctx.val("industry_l1")
        if isinstance(df, pd.DataFrame) and "symbol" in df.columns and "industry_l1" in df.columns:
            return dict(zip(df["symbol"], df["industry_l1"]))
    except Exception:
        pass
    try:
        from ...data import get_industry_classification
        result = get_industry_classification(symbols=None, level="sw_l1")
        if result is not None and not result.empty:
            return dict(zip(result["symbol"], result["industry_l1"]))
    except Exception:
        pass
    return {}


def _build_concept_stock_map(
    concept_df: pd.DataFrame, concepts: list[str]
) -> dict[str, set[str]]:
    result = {}
    for concept in concepts:
        row = concept_df[concept_df["concept"] == concept]
        if not row.empty and "related_stocks" in row.columns:
            stocks = row["related_stocks"].iloc[0]
            if isinstance(stocks, list):
                result[concept] = set(stocks)
    return result


__all__ = [
    "ConceptHeat",
    "ConceptSentiment",
    "IndustryCompositeScore",
    "IndustryNewsBreadth",
    "IndustryNewsCoverage",
    "IndustryNewsMomentum",
    "IndustrySentimentMean",
]
