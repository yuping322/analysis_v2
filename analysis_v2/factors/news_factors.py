"""
新闻与事件因子 (category=news)

包含以下类别因子:
  新闻情感:    news_sentiment_score, news_sentiment_raw, news_sentiment_trend
  新闻热度:    news_volume, news_burst_intensity, news_heat_rank
  分析师:      analyst_rating_score, analyst_rating_change, analyst_attention
  内部交易:    insider_buy_intensity, insider_sell_intensity, insider_net_ratio
  合同/公告:   contract_amount_impact, announcement_count
  互动问答:    qa_sentiment
  政策:        policy_exposure
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.utils import safe_divide
from .base import FactorBase, FactorRegistry


def _ensure_date_col(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """If date_col is the index, reset it to a column."""
    if date_col not in df.columns and df.index.name == date_col:
        df = df.reset_index()
    return df


# ═══════════════════════════════════════════════════════════════
# 新闻情感因子 (依赖 news_sentiment_daily 缓存表)
# NOTE: news_sentiment_score / news_sentiment_raw 已在
#       news_sentiment_factor.py 中注册，此处只注册新增因子
# ═══════════════════════════════════════════════════════════════


@FactorRegistry.register("news_sentiment_trend", aliases=["NEWS_SENTIMENT_TREND"])
class NewsSentimentTrendFactor(FactorBase):
    name = "news_sentiment_trend"
    category = "news"
    description = "情感动量: 5日均值 - 20日均值"
    detail = "衡量短期情感相对长期的变化方向"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            df = self.data_source.get_news_sentiment_daily(
                symbol=symbol, end_date=end_date
            )
            if df is None or df.empty or "sentiment_mean" not in df.columns:
                return pd.Series(dtype=float)

            if "date" in df.columns:
                df = df.set_index("date")
            raw = df["sentiment_mean"].sort_index()
            ma5 = raw.rolling(5, min_periods=3).mean()
            ma20 = raw.rolling(20, min_periods=5).mean()
            return (ma5 - ma20).fillna(0.0)
        except Exception:
            return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        sentiment = ctx.bcast("news_sentiment_mean")
        ma5 = _rm(sentiment, ctx.gl, 5, 3).to_numpy(dtype=float)
        ma20 = _rm(sentiment, ctx.gl, 20, 5).to_numpy(dtype=float)
        result = ma5 - ma20
        # result stays as-is, nan represents missing
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ═══════════════════════════════════════════════════════════════
# 新闻热度因子
# ═══════════════════════════════════════════════════════════════


@FactorRegistry.register("news_volume", aliases=["NEWS_VOLUME"])
class NewsVolumeFactor(FactorBase):
    name = "news_volume"
    category = "news"
    description = "个股日新闻量"
    detail = "当日被新闻提及的次数，衡量市场关注度"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            df = self.data_source.get_news_sentiment_daily(
                symbol=symbol, end_date=end_date
            )
            if df is None or df.empty or "news_volume" not in df.columns:
                return pd.Series(dtype=float)

            series = (
                df.set_index("date")["news_volume"]
                if "date" in df.columns
                else df["news_volume"]
            )
            return series.sort_index().astype(float)
        except Exception:
            return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        result = ctx.bcast("news_volume")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_burst_intensity", aliases=["NEWS_BURST"])
class NewsBurstIntensityFactor(FactorBase):
    name = "news_burst_intensity"
    category = "news"
    description = "新闻爆发度: 当日量 / 20日均量"
    detail = ">2 表示新闻关注度异常爆发"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            df = self.data_source.get_news_sentiment_daily(
                symbol=symbol, end_date=end_date
            )
            if df is None or df.empty or "news_volume" not in df.columns:
                return pd.Series(dtype=float)

            if "date" in df.columns:
                df = df.set_index("date")
            vol = df["news_volume"].sort_index().astype(float)
            ma20 = vol.rolling(20, min_periods=5).mean()
            ratio = safe_divide(vol, ma20, fill_value=1.0)
            return ratio
        except Exception:
            return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        from analysis_v2.indicators.kernels.group_rolling import rolling_mean as _rm

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        vol = ctx.bcast("news_volume")
        ma20 = _rm(vol, ctx.gl, 20, 5).to_numpy(dtype=float)
        ma20 = np.where(ma20 == 0, np.nan, ma20)
        ratio = np.where(ma20 != 0, vol / ma20, 1.0)
        # ratio stays as-is, nan represents missing
        return vec_to_wide(ratio, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("news_heat_rank", aliases=["NEWS_HEAT"])
class NewsHeatRankFactor(FactorBase):
    name = "news_heat_rank"
    category = "news"
    description = "热度排名 (值越小越热)"
    detail = "从 stock_hot_rank 表读取，1 为最热"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            df = self.data_source.get_stock_hot_rank(date=end_date)
            if df is None or df.empty or "hot_rank" not in df.columns:
                return pd.Series(dtype=float)
            sym = symbol
            row = df[df["symbol"] == sym]
            if row.empty:
                return pd.Series(dtype=float)
            return pd.Series(
                {
                    pd.Timestamp(
                        end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
                    ): float(row["hot_rank"].iloc[0])
                }
            )
        except Exception:
            return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        result = ctx.bcast("stock_hot_rank")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ═══════════════════════════════════════════════════════════════
# 分析师因子
# ═══════════════════════════════════════════════════════════════

_RATING_MAP = {
    "买入": 1.0,
    "买": 1.0,
    "强烈推荐": 1.0,
    "推荐": 1.0,
    "增持": 0.5,
    "优于大市": 0.5,
    "跑赢行业": 0.5,
    "中性": 0.0,
    "持有": 0.0,
    "同步大市": 0.0,
    "减持": -0.5,
    "弱于大市": -0.5,
    "卖出": -1.0,
    "卖": -1.0,
    "回避": -1.0,
}


def _normalize_rating(rating: str) -> float:
    return _RATING_MAP.get(str(rating).strip(), 0.0)


@FactorRegistry.register("analyst_rating_score", aliases=["ANALYST_RATING"])
class AnalystRatingScoreFactor(FactorBase):
    name = "analyst_rating_score"
    category = "news"
    description = "研报评级分数 (买入=1, 增持=0.5, 中性=0, 减持=-0.5, 卖出=-1)"
    detail = "当日所有覆盖研报评级的平均分"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            df = self.data_source.get_analyst_report(
                symbol=symbol, end_date=end_date, limit=500
            )
            if df is None or df.empty or "rating" not in df.columns:
                return pd.Series(dtype=float)
            df = _ensure_date_col(df, "pub_date")
            df["_score"] = df["rating"].apply(_normalize_rating)
            if "pub_date" in df.columns:
                daily = df.groupby(df["pub_date"].dt.normalize())["_score"].mean()
                return daily.sort_index()
            return pd.Series(dtype=float)
        except Exception:
            return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        result = ctx.analyst("rating_score")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("analyst_rating_change", aliases=["ANALYST_RATING_CHG"])
class AnalystRatingChangeFactor(FactorBase):
    name = "analyst_rating_change"
    category = "news"
    description = "研报评级变化: 最新评级 - 上次评级"
    detail = "正值表示上调，负值表示下调"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            df = self.data_source.get_analyst_report(
                symbol=symbol, end_date=end_date, limit=500
            )
            if df is None or df.empty or "rating" not in df.columns:
                return pd.Series(dtype=float)
            df = _ensure_date_col(df, "pub_date")
            df["_score"] = df["rating"].apply(_normalize_rating)
            if "pub_date" in df.columns:
                df = df.sort_values("pub_date")
                df["_score_change"] = df["_score"].diff()
                df["pub_date"] = pd.to_datetime(df["pub_date"]).dt.normalize()
                return df.set_index("pub_date")["_score_change"].dropna().sort_index()
            return pd.Series(dtype=float)
        except Exception:
            return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        from analysis_v2.indicators.kernels.group_rolling import shift as _rshift

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        rating = ctx.analyst("rating_score")
        prev_rating = _rshift(rating, ctx.gl, 1)
        result = rating - prev_rating
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("analyst_attention", aliases=["ANALYST_ATTENTION"])
class AnalystAttentionFactor(FactorBase):
    name = "analyst_attention"
    category = "news"
    description = "研报覆盖数量 (30日滚动窗口)"
    detail = "反映机构关注度"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            df = self.data_source.get_analyst_report(
                symbol=symbol, end_date=end_date, limit=500
            )
            if df is None or df.empty:
                return pd.Series(dtype=float)
            df = _ensure_date_col(df, "pub_date")
            if "pub_date" in df.columns:
                df["pub_date"] = pd.to_datetime(df["pub_date"]).dt.normalize()
                daily = df.groupby(df["pub_date"]).size()
                daily = daily.sort_index()
                attention = daily.rolling(30, min_periods=1).sum()
                return attention.astype(float)
            return pd.Series(dtype=float)
        except Exception:
            return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        from analysis_v2.indicators.kernels.group_rolling import rolling_sum as _rsum

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        count = ctx.analyst("report_count")
        result = _rsum(count, ctx.gl, 30, 1).to_numpy(dtype=float)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ═══════════════════════════════════════════════════════════════
# 内部交易因子
# ═══════════════════════════════════════════════════════════════


@FactorRegistry.register("insider_buy_intensity", aliases=["INSIDER_BUY"])
class InsiderBuyIntensityFactor(FactorBase):
    name = "insider_buy_intensity"
    category = "news"
    description = "增持强度: 增持金额 / 流通市值"
    detail = "内部人增持的相对力度"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            df = self.data_source.get_insider_trade(symbol=symbol, end_date=end_date)
            if df is None or df.empty:
                return pd.Series(dtype=float)

            buys = df[df["change_shares"] > 0].copy()
            if buys.empty:
                return pd.Series(dtype=float)
            if "change_price" in buys.columns and "change_shares" in buys.columns:
                buys["_amount"] = buys["change_shares"] * buys["change_price"].fillna(0)
                if "trade_date" in buys.columns:
                    buys["trade_date"] = pd.to_datetime(
                        buys["trade_date"]
                    ).dt.normalize()
                    daily = buys.groupby("trade_date")["_amount"].sum()
                    return daily.sort_index()
            return pd.Series(dtype=float)
        except Exception:
            return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        buy_amount = ctx.bcast("insider_buy_amount")
        circ_mcap = ctx.val("circulating_market_cap")
        result = np.where(circ_mcap != 0, buy_amount / circ_mcap, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("insider_sell_intensity", aliases=["INSIDER_SELL"])
class InsiderSellIntensityFactor(FactorBase):
    name = "insider_sell_intensity"
    category = "news"
    description = "减持强度: 减持金额 / 流通市值"
    detail = "内部人减持的相对力度"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            df = self.data_source.get_insider_trade(symbol=symbol, end_date=end_date)
            if df is None or df.empty:
                return pd.Series(dtype=float)

            sells = df[df["change_shares"] < 0].copy()
            if sells.empty:
                return pd.Series(dtype=float)
            if "change_price" in sells.columns and "change_shares" in sells.columns:
                sells["_amount"] = sells["change_shares"].abs() * sells[
                    "change_price"
                ].fillna(0)
                if "trade_date" in sells.columns:
                    sells["trade_date"] = pd.to_datetime(
                        sells["trade_date"]
                    ).dt.normalize()
                    daily = sells.groupby("trade_date")["_amount"].sum()
                    return daily.sort_index()
            return pd.Series(dtype=float)
        except Exception:
            return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        sell_amount = ctx.bcast("insider_sell_amount")
        circ_mcap = ctx.val("circulating_market_cap")
        result = np.where(circ_mcap != 0, sell_amount / circ_mcap, np.nan)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("insider_net_ratio", aliases=["INSIDER_NET"])
class InsiderNetRatioFactor(FactorBase):
    name = "insider_net_ratio"
    category = "news"
    description = "内部净买卖比: net_buy / (net_buy + net_sell)"
    detail = "正值=内部人净买入，负值=净卖出"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            df = self.data_source.get_insider_trade(symbol=symbol, end_date=end_date)
            if df is None or df.empty:
                return pd.Series(dtype=float)

            if "change_shares" not in df.columns or "change_price" not in df.columns:
                return pd.Series(dtype=float)
            df["_amount"] = df["change_shares"] * df["change_price"].fillna(0)
            if "trade_date" in df.columns:
                df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.normalize()
                daily = df.groupby("trade_date")["_amount"].sum()
                buy = daily.clip(lower=0)
                sell = daily.clip(upper=0).abs()
                denom = buy + sell
                ratio = (buy - sell) / denom.replace(0, np.nan)
                return ratio.fillna(0.0).sort_index()
            return pd.Series(dtype=float)
        except Exception:
            return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        net_amount = ctx.bcast("insider_net_amount")
        buy = np.clip(net_amount, 0, None)
        sell = np.clip(net_amount, None, 0)
        sell = np.abs(sell)
        denom = buy + sell
        result = np.where(denom != 0, (buy - sell) / denom, 0.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ═══════════════════════════════════════════════════════════════
# 合同/公告因子
# ═══════════════════════════════════════════════════════════════


@FactorRegistry.register("contract_amount_impact", aliases=["CONTRACT_IMPACT"])
class ContractAmountImpactFactor(FactorBase):
    name = "contract_amount_impact"
    category = "news"
    description = "重大合同金额 / 年营收"
    detail = "合同相对规模，越高表明对业绩影响越大"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            df = self.data_source.get_major_contract(end_date=end_date)
            if df is None or df.empty or "revenue_ratio" not in df.columns:
                return pd.Series(dtype=float)

            df = df[df["symbol"] == symbol] if "symbol" in df.columns else df
            if df.empty:
                return pd.Series(dtype=float)
            if "announce_date" in df.columns:
                df["announce_date"] = pd.to_datetime(df["announce_date"]).dt.normalize()
                impact = df.set_index("announce_date")["revenue_ratio"]
                # 将百分比转小数
                if impact.max() > 1:
                    impact = impact / 100.0
                return impact.sort_index()
            return pd.Series(dtype=float)
        except Exception:
            return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        result = ctx.bcast("contract_revenue_ratio")
        result = np.where(result > 1, result / 100.0, result)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


@FactorRegistry.register("announcement_count", aliases=["ANNOUNCE_CNT"])
class AnnouncementCountFactor(FactorBase):
    name = "announcement_count"
    category = "news"
    description = "公告频次 (30日窗口累计)"
    detail = "衡量信息披露密集度"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            df = self.data_source.get_stock_announcement(
                symbol=symbol, end_date=end_date, limit=1000
            )
            if df is None or df.empty:
                return pd.Series(dtype=float)

            if "announce_date" in df.columns:
                df["announce_date"] = pd.to_datetime(df["announce_date"]).dt.normalize()
                daily = df.groupby("announce_date").size()
                daily = daily.sort_index()
                rolling = daily.rolling(30, min_periods=1).sum()
                return rolling.astype(float)
            return pd.Series(dtype=float)
        except Exception:
            return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        from analysis_v2.indicators.kernels.group_rolling import rolling_sum as _rsum

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        count = ctx.bcast("announcement_count")
        result = _rsum(count, ctx.gl, 30, 1).to_numpy(dtype=float)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ═══════════════════════════════════════════════════════════════
# 互动问答因子
# ═══════════════════════════════════════════════════════════════


@FactorRegistry.register("qa_sentiment", aliases=["QA_SENTIMENT"])
class QASentimentFactor(FactorBase):
    name = "qa_sentiment"
    category = "news"
    description = "互动问答情感得分（董秘回答积极程度）"
    detail = "从问答文本中提取情感分数，反映公司沟通态度"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            df = self.data_source.get_interactive_qa(symbol=symbol, limit=200)
            if df is None or df.empty or "answer" not in df.columns:
                return pd.Series(dtype=float)
            from ..data.news.sentiment_scorer import score_sentiment

            df["_score"] = df["answer"].fillna("").apply(score_sentiment)
            if "q_date" in df.columns:
                df["q_date"] = pd.to_datetime(df["q_date"]).dt.normalize()
                daily = df.groupby("q_date")["_score"].mean()
                return daily.sort_index()
            return pd.Series(dtype=float)
        except Exception:
            return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        result = ctx.bcast("qa_sentiment")
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ═══════════════════════════════════════════════════════════════
# 政策因子
# ═══════════════════════════════════════════════════════════════


@FactorRegistry.register("policy_exposure", aliases=["POLICY_EXPOSE"])
class PolicyExposureFactor(FactorBase):
    name = "policy_exposure"
    category = "news"
    description = "政策关键词命中度"
    detail = "基于行业匹配政策标签，衡量政策相关性"
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        try:
            df = self.data_source.get_policy_news(end_date=end_date)
            if df is None or df.empty:
                return pd.Series(dtype=float)
            from ..data.news.classifier import classify_news

            try:
                industry_df = self.data_source.get_industry_classification([symbol])
                industries: set[str] = set()
                if industry_df is not None and not industry_df.empty:
                    for _, row in industry_df.iterrows():
                        for col in ["industry_l1", "industry_l2", "industry_l3"]:
                            val = row.get(col)
                            if val and isinstance(val, str):
                                industries.add(str(val))
            except Exception:
                industries = set()
            hits = 0
            for _, row in df.iterrows():
                title = str(row.get("title", ""))
                categories = classify_news(title)
                for cat in categories:
                    if cat in ("policy", "macro", "regulatory"):
                        hits += 1
                        break
                if industries:
                    for ind in industries:
                        if ind and len(ind) >= 2 and ind in title:
                            hits += 1
                            break
            date_val = pd.Timestamp(
                end_date or pd.Timestamp.today().strftime("%Y-%m-%d")
            )
            return pd.Series({date_val: min(1.0, hits / 10.0)})
        except Exception:
            return pd.Series(dtype=float)

    def compute_batch(
        self,
        symbols: list[str],
        end_date: str | None = None,
        serial: bool = False,
        start_date: str | None = None,
        _ctx: object | None = None,
        **kwargs,
    ) -> pd.DataFrame:
        from analysis_v2.factors._vectorize import get_or_create_ctx, vec_to_wide

        ctx = get_or_create_ctx(
            _ctx,
            symbols,
            end_date,
            start_date,
            self.data_source,
            self.min_history,
            **kwargs,
        )
        keyword_hit = ctx.bcast("policy_keyword_hit")
        result = keyword_hit
        result = np.minimum(result, 1.0)
        return vec_to_wide(result, ctx, symbols, start_date, self.name, **kwargs)


# ═══════════════════════════════════════════════════════════════
# 新事件数据 — 辅助模块导出
# ═══════════════════════════════════════════════════════════════

__all__ = [
    "AnalystAttentionFactor",
    "AnalystRatingChangeFactor",
    "AnalystRatingScoreFactor",
    "AnnouncementCountFactor",
    "ContractAmountImpactFactor",
    "InsiderBuyIntensityFactor",
    "InsiderNetRatioFactor",
    "InsiderSellIntensityFactor",
    "NewsBurstIntensityFactor",
    "NewsHeatRankFactor",
    "NewsSentimentTrendFactor",
    "NewsVolumeFactor",
    "PolicyExposureFactor",
    "QASentimentFactor",
]
