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
    from datetime import datetime as _dt

    key = f"{date}_{level}"
    if key in _INDUSTRY_CACHE:
        return _INDUSTRY_CACHE[key]
    candidates = [date, _dt.now().strftime("%Y-%m-%d")]
    for d in candidates:
        k = f"{d}_{level}"
        if k in _INDUSTRY_CACHE:
            return _INDUSTRY_CACHE[k]
        df = aggregate_industry_sentiment(d, level=level)
        if df is not None and not df.empty:
            _INDUSTRY_CACHE[k] = df
            return df
    # Final fallback: scan parquet directory for latest date
    from pathlib import Path

    from analysis_v2.core.config import MARKET_DATA_DIR

    base = MARKET_DATA_DIR / "daily" / "news_sentiment_daily"
    if base.exists():
        dates_set = {
            p.name.replace("date=", "")
            for p in base.iterdir()
            if p.is_dir() and p.name.startswith("date=")
        }
        for fp in base.glob("*.parquet"):
            if fp.is_file() and not fp.name.endswith(".tmp"):
                try:
                    _d = pd.read_parquet(fp, columns=["date"])
                    if "date" in _d.columns:
                        dates_set.update(_d["date"].astype(str).str[:10].dropna().unique())
                except Exception:
                    pass
        dates = sorted(dates_set)
        for d in reversed(dates):
            k = f"{d}_{level}"
            if k in _INDUSTRY_CACHE:
                return _INDUSTRY_CACHE[k]
            df = aggregate_industry_sentiment(d, level=level)
            if df is not None and not df.empty:
                _INDUSTRY_CACHE[k] = df
                return df
    return pd.DataFrame()


def _sym_to_vec(
    sym_to_val: dict[str, float], ctx, symbols, end_date, start_date, name, **kwargs
) -> pd.DataFrame:
    if ctx is None or not hasattr(ctx, "daily") or ctx.daily is None or ctx.daily.empty:
        return pd.DataFrame()
    daily = ctx.daily
    dates = pd.to_datetime(daily["date"].values)
    syms = daily["symbol"].to_numpy()
    unique_dates, date_idx = np.unique(dates, return_inverse=True)
    unique_syms, sym_idx = np.unique(syms, return_inverse=True)
    n_dates, n_syms = len(unique_dates), len(unique_syms)
    result = np.full((n_dates, n_syms), np.nan, dtype=float)
    result[date_idx, sym_idx] = np.array(
        [sym_to_val.get(s.upper(), np.nan) for s in syms], dtype=float
    )
    frame = pd.DataFrame(result, index=unique_dates, columns=unique_syms)
    kept = [s for s in symbols if s.upper() in {x.upper() for x in unique_syms}]
    out = {c: frame[c] for c in kept} if kept else {}
    return pd.DataFrame(out)


def _get_ctx(factor, ctx, symbols, end_date, start_date) -> object:
    """获取 PanelContext，供 compute_batch 使用"""
    from analysis_v2.factors._vectorize import get_or_create_ctx

    return get_or_create_ctx(
        ctx, symbols, end_date, start_date, factor.data_source, factor.min_history
    )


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
        if end_date is None:
            return pd.DataFrame()
        ctx = _get_ctx(self, _ctx, symbols, end_date, start_date)
        df = _get_industry_df(end_date, level="sw_l1")
        if df.empty or "sentiment_mean" not in df.columns:
            return pd.DataFrame()
        ind_map = _get_symbol_industry_map(ctx, symbols)
        sym_to_val: dict[str, float] = {}
        for sym in symbols:
            ind = ind_map.get(sym)
            if ind is not None:
                row = df[df["industry"] == ind]
                if not row.empty:
                    sym_to_val[sym] = row["sentiment_mean"].iloc[0]
        return _sym_to_vec(
            sym_to_val,
            ctx,
            symbols,
            end_date,
            start_date,
            self.name,
            data_source=self.data_source,
            min_history=self.min_history,
            **kwargs,
        )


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
        if end_date is None:
            return pd.DataFrame()
        ctx = _get_ctx(self, _ctx, symbols, end_date, start_date)
        df = _get_industry_df(end_date, level="sw_l1")
        if df.empty or "coverage_ratio" not in df.columns:
            return pd.DataFrame()
        ind_map = _get_symbol_industry_map(ctx, symbols)
        sym_to_val: dict[str, float] = {}
        for sym in symbols:
            ind = ind_map.get(sym)
            if ind is not None:
                row = df[df["industry"] == ind]
                if not row.empty:
                    sym_to_val[sym] = row["coverage_ratio"].iloc[0]
        return _sym_to_vec(
            sym_to_val,
            ctx,
            symbols,
            end_date,
            start_date,
            self.name,
            data_source=self.data_source,
            min_history=self.min_history,
            **kwargs,
        )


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
        if end_date is None:
            return pd.DataFrame()
        ctx = _get_ctx(self, _ctx, symbols, end_date, start_date)
        df = _get_industry_df(end_date, level="sw_l1")
        if df.empty or "positive_ratio" not in df.columns:
            return pd.DataFrame()
        ind_map = _get_symbol_industry_map(ctx, symbols)
        sym_to_val: dict[str, float] = {}
        for sym in symbols:
            ind = ind_map.get(sym)
            if ind is not None:
                row = df[df["industry"] == ind]
                if not row.empty:
                    sym_to_val[sym] = row["positive_ratio"].iloc[0]
        return _sym_to_vec(
            sym_to_val,
            ctx,
            symbols,
            end_date,
            start_date,
            self.name,
            data_source=self.data_source,
            min_history=self.min_history,
            **kwargs,
        )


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
        if end_date is None or start_date is None:
            return pd.DataFrame()
        ctx = _get_ctx(self, _ctx, symbols, end_date, start_date)

        dates = pd.bdate_range(start_date, end_date)[-20:]
        ind_map = _get_symbol_industry_map(ctx, symbols)
        sym_to_val: dict[str, float] = {}

        for sym in symbols:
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
                sym_to_val[sym] = ma5 - ma20
        return _sym_to_vec(
            sym_to_val,
            ctx,
            symbols,
            end_date,
            start_date,
            self.name,
            data_source=self.data_source,
            min_history=self.min_history,
            **kwargs,
        )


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
        if end_date is None:
            return pd.DataFrame()
        ctx = _get_ctx(self, _ctx, symbols, end_date, start_date)
        df = _get_industry_df(end_date, level="sw_l1")
        if df.empty:
            return pd.DataFrame()
        ind_map = _get_symbol_industry_map(ctx, symbols)
        sym_to_val: dict[str, float] = {}
        for sym in symbols:
            ind = ind_map.get(sym)
            if ind is not None:
                row = df[df["industry"] == ind]
                if not row.empty:
                    r = row.iloc[0]
                    sym_to_val[sym] = (
                        r.get("sentiment_zscore_mean", 0) * 0.4
                        + r.get("coverage_ratio", 0) * 0.25
                        + r.get("positive_ratio", 0) * 0.25
                        + r.get("sentiment_mean", 0) * 0.10
                    )
        return _sym_to_vec(
            sym_to_val,
            ctx,
            symbols,
            end_date,
            start_date,
            self.name,
            data_source=self.data_source,
            min_history=self.min_history,
            **kwargs,
        )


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
        if end_date is None:
            return pd.DataFrame()
        ctx = _get_ctx(self, _ctx, symbols, end_date, start_date)
        df = _get_concept_df(end_date)
        if df.empty:
            return pd.DataFrame()
        concepts = load_concepts()
        stk_map = _build_concept_stock_map(df, concepts)
        sym_to_val: dict[str, float] = {}
        for sym in symbols:
            v = np.nan
            for concept, stocks in stk_map.items():
                if sym in stocks:
                    row = df[df["concept"] == concept]
                    if not row.empty:
                        v = (
                            row["mention_count"].iloc[0]
                            if pd.isna(v)
                            else v + row["mention_count"].iloc[0]
                        )
            if not pd.isna(v):
                sym_to_val[sym] = v
        return _sym_to_vec(
            sym_to_val,
            ctx,
            symbols,
            end_date,
            start_date,
            self.name,
            data_source=self.data_source,
            min_history=self.min_history,
            **kwargs,
        )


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
        if end_date is None:
            return pd.DataFrame()
        ctx = _get_ctx(self, _ctx, symbols, end_date, start_date)
        df = _get_concept_df(end_date)
        if df.empty or "sentiment_mean" not in df.columns:
            return pd.DataFrame()
        concepts = load_concepts()
        stk_map = _build_concept_stock_map(df, concepts)
        sym_to_val: dict[str, float] = {}
        for sym in symbols:
            sents: list[float] = []
            for concept, stocks in stk_map.items():
                if sym in stocks:
                    row = df[df["concept"] == concept]
                    if not row.empty:
                        sents.append(row["sentiment_mean"].iloc[0])
            if sents:
                sym_to_val[sym] = np.mean(sents)
        return _sym_to_vec(
            sym_to_val,
            ctx,
            symbols,
            end_date,
            start_date,
            self.name,
            data_source=self.data_source,
            min_history=self.min_history,
            **kwargs,
        )


def _get_symbol_industry_map(ctx, symbols=None) -> dict[str, str]:
    """从 ctx 获取 symbol → 申万一级行业 映射"""
    try:
        df = ctx.val("industry_l1")
        if (
            isinstance(df, pd.DataFrame)
            and "symbol" in df.columns
            and "industry_l1" in df.columns
        ):
            return {s.upper(): ind for s, ind in zip(df["symbol"], df["industry_l1"], strict=False)}
    except Exception:
        pass
    try:
        from analysis_v2.data.context import DataSourceContext

        if ctx is not None and hasattr(ctx, "daily") and ctx.daily is not None:
            syms = ctx.daily["symbol"].unique().tolist()
        elif symbols:
            syms = symbols
        else:
            return {}
        result = DataSourceContext.get_data_source().get_industry_classification(
            symbols=syms, level="sw_l1"
        )
        if result is not None and not result.empty:
            return {
                s.upper(): ind
                for s, ind in zip(result["symbol"], result["industry_l1"], strict=False)
            }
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


@FactorRegistry.register("industry_rank", aliases=["IND_RANK"])
class IndustryRank(FactorBase):
    name = "industry_rank"
    category = "news"
    description = "板块综合评分排名 (1=最佳)"
    detail = (
        "按 industry_composite_score 降序排名, 值越小板块越好, 每只股票取所在板块的排名"
    )
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        return pd.Series(dtype=float)

    def compute_batch(
        self, symbols, end_date=None, serial=False, start_date=None, _ctx=None, **kwargs
    ) -> pd.DataFrame:
        if end_date is None:
            return pd.DataFrame()
        ctx = _get_ctx(self, _ctx, symbols, end_date, start_date)
        df = _get_industry_df(end_date, level="sw_l1")
        if df.empty or "sentiment_zscore_mean" not in df.columns:
            return pd.DataFrame()
        ind_map = _get_symbol_industry_map(ctx, symbols)
        score_series = df.set_index("industry")["sentiment_zscore_mean"]
        ranks = score_series.rank(ascending=False, method="min")
        sym_to_val: dict[str, float] = {}
        for sym in symbols:
            ind = ind_map.get(sym)
            if ind is not None and ind in ranks.index:
                sym_to_val[sym] = float(ranks[ind])
        return _sym_to_vec(
            sym_to_val,
            ctx,
            symbols,
            end_date,
            start_date,
            self.name,
            data_source=self.data_source,
            min_history=self.min_history,
            **kwargs,
        )


__all__ = [
    "ConceptHeat",
    "ConceptSentiment",
    "IndustryCompositeScore",
    "IndustryNewsBreadth",
    "IndustryNewsCoverage",
    "IndustryNewsMomentum",
    "IndustryRank",
    "IndustrySentimentMean",
]
