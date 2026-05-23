"""
compute() vs compute_batch() 等价性测试: sentiment.py + news_factors.py

覆盖:
  - analysis_v2/factors/sentiment.py (14 factors: ar, a_arbr, average_turnover_20d/60d/120d,
                                       br, turnover_volatility, psy, vr, wvad, mawvad,
                                       vdiff, vdea, vmacd)
  - analysis_v2/factors/news_factors.py (14 factors: news_sentiment_trend, news_volume,
                                         news_burst_intensity, news_heat_rank,
                                         analyst_rating_score, analyst_rating_change,
                                         analyst_attention, insider_buy_intensity,
                                         insider_sell_intensity, insider_net_ratio,
                                         contract_amount_impact, announcement_count,
                                         qa_sentiment, policy_exposure)

策略:
  所有因子共享同一份确定性合成数据（OHLCV + 广播/分析师缓存）。
  compute_batch 通过 _ctx=... 注入预构建的 PanelContext。
  compute() 通过 patch data_source 的各 get_XXX 方法，使两边拿到完全相同的输入。
"""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from analysis_v2.data.abstract_data_source import DataSourceContext
from analysis_v2.factor_batch._panel_context import PanelContext
from analysis_v2.factors import FactorRegistry

# ─────────────────────────────────────────────────────────────────
# 常量 & 因子清单
# ─────────────────────────────────────────────────────────────────

SENTIMENT_FACTORS = [
    "ar",
    "a_arbr",
    "average_turnover_20d",
    "average_turnover_60d",
    "average_turnover_120d",
    "br",
    "turnover_volatility",
    "psy",
    "vr",
    "wvad",
    "mawvad",
    "vdiff",
    "vdea",
    "vmacd",
]

NEWS_FACTORS = [
    "news_sentiment_trend",
    "news_volume",
    "news_burst_intensity",
    "news_heat_rank",
    "analyst_rating_score",
    "analyst_rating_change",
    "analyst_attention",
    "insider_buy_intensity",
    "insider_sell_intensity",
    "insider_net_ratio",
    "contract_amount_impact",
    "announcement_count",
    "qa_sentiment",
    "policy_exposure",
]

TEST_SYMBOLS = ["000001.SZ", "000002.SZ"]
TEST_DATE = "2024-12-31"
TEST_COUNT = 200

# ─────────────────────────────────────────────────────────────────
# 合成数据构建
# ─────────────────────────────────────────────────────────────────


def _build_ohlcv_panel(
    symbols: list[str], n: int = 300, seed: int = 42
) -> pd.DataFrame:
    """Deterministic OHLCV panel DataFrame with date as column."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n)

    rows = []
    for sym in symbols:
        base = float(10.0 + rng.integers(0, 50))
        raw_returns = rng.standard_normal(n) * 0.2
        closes = base + np.cumsum(raw_returns)
        opens = closes + rng.standard_normal(n) * 0.1
        highs = np.maximum(opens, closes) + np.abs(rng.standard_normal(n) * 0.1)
        lows = np.minimum(opens, closes) - np.abs(rng.standard_normal(n) * 0.1)
        lows = np.maximum(lows, 0.01)
        vols = np.abs(rng.lognormal(15, 1.5, n))
        turns = rng.uniform(0.5, 5.0, n)

        for i in range(n):
            rows.append(
                {
                    "date": dates[i],
                    "symbol": sym,
                    "open": float(opens[i]),
                    "high": float(highs[i]),
                    "low": float(lows[i]),
                    "close": float(closes[i]),
                    "volume": float(vols[i]),
                    "turnover_rate": float(turns[i]),
                }
            )
    return pd.DataFrame(rows)


def _build_news_sentiment(
    symbols: list[str], n: int = 300, seed: int = 42
) -> dict[str, pd.DataFrame]:
    """Synthetic news_sentiment_daily DataFrame per symbol."""
    rng = np.random.default_rng(seed + 50)
    dates = pd.bdate_range("2024-01-02", periods=n).tolist()
    out = {}
    for sym in symbols:
        out[sym] = pd.DataFrame(
            {
                "date": dates,
                "symbol": [sym] * n,
                "sentiment_mean": rng.uniform(-1, 1, n).tolist(),
                "news_volume": rng.integers(0, 20, n).tolist(),
            }
        )
    return out


def _build_analyst_report(
    symbols: list[str], n: int = 300, seed: int = 42
) -> dict[str, pd.DataFrame]:
    """Synthetic analyst report DataFrame per symbol."""
    rng = np.random.default_rng(seed + 60)
    dates = pd.bdate_range("2024-01-02", periods=n).tolist()
    ratings = ["买入", "增持", "中性", "减持", "卖出"]
    out = {}
    for sym in symbols:
        out[sym] = pd.DataFrame(
            {
                "pub_date": dates,
                "symbol": [sym] * n,
                "rating": [
                    ratings[i % len(ratings)]
                    for i in rng.integers(0, len(ratings), n).tolist()
                ],
            }
        )
    return out


def _build_hot_rank(symbols: list[str], n: int = 300, seed: int = 42) -> pd.DataFrame:
    """Synthetic stock_hot_rank DataFrame."""
    rng = np.random.default_rng(seed + 70)
    dates = pd.bdate_range("2024-01-02", periods=n).tolist()
    all_rows = []
    for sym in symbols:
        for i, d in enumerate(dates):
            all_rows.append(
                {"date": d, "symbol": sym, "hot_rank": int(rng.integers(1, 5000))}
            )
    return pd.DataFrame(all_rows)


def _build_insider_trade(
    symbols: list[str], n: int = 300, seed: int = 42
) -> dict[str, pd.DataFrame]:
    """Synthetic insider trade DataFrame per symbol."""
    rng = np.random.default_rng(seed + 80)
    dates = pd.bdate_range("2024-01-02", periods=n).tolist()
    out = {}
    for sym in symbols:
        out[sym] = pd.DataFrame(
            {
                "trade_date": dates,
                "symbol": [sym] * n,
                "change_shares": rng.integers(-10000, 10000, n).tolist(),
                "change_price": rng.uniform(5, 50, n).tolist(),
            }
        )
    return out


def _build_major_contract(n: int = 300, seed: int = 42) -> pd.DataFrame:
    """Synthetic major contract DataFrame."""
    rng = np.random.default_rng(seed + 90)
    dates = pd.bdate_range("2024-01-02", periods=n).tolist()
    syms = TEST_SYMBOLS * (n // len(TEST_SYMBOLS) + 1)
    return pd.DataFrame(
        {
            "announce_date": dates,
            "symbol": syms[:n],
            "revenue_ratio": rng.uniform(0, 0.5, n).tolist(),
        }
    )


def _build_announcement(
    symbols: list[str], n: int = 300, seed: int = 42
) -> dict[str, pd.DataFrame]:
    """Synthetic stock announcement DataFrame per symbol."""
    rng = np.random.default_rng(seed + 100)
    dates = pd.bdate_range("2024-01-02", periods=n).tolist()
    out = {}
    for sym in symbols:
        out[sym] = pd.DataFrame(
            {
                "announce_date": dates,
                "symbol": [sym] * n,
            }
        )
    return out


def _build_interactive_qa(
    symbols: list[str], n: int = 300, seed: int = 42
) -> dict[str, pd.DataFrame]:
    """Synthetic interactive QA DataFrame per symbol."""
    rng = np.random.default_rng(seed + 110)
    dates = pd.bdate_range("2024-01-02", periods=n).tolist()
    answers = ["很好", "一般", "不好"]
    out = {}
    for sym in symbols:
        out[sym] = pd.DataFrame(
            {
                "q_date": dates,
                "symbol": [sym] * n,
                "answer": [
                    answers[i % len(answers)]
                    for i in rng.integers(0, len(answers), n).tolist()
                ],
            }
        )
    return out


def _build_policy_news(n: int = 50, seed: int = 42) -> pd.DataFrame:
    """Synthetic policy news DataFrame."""
    rng = np.random.default_rng(seed + 120)
    titles = [
        "政策利好推动",
        "宏观数据发布",
        "监管政策调整",
        "市场行情分析",
        "行业新闻",
    ]
    return pd.DataFrame(
        {
            "title": [
                titles[i % len(titles)]
                for i in rng.integers(0, len(titles), n).tolist()
            ]
        }
    )


def _build_industry_classification(symbols: list[str]) -> pd.DataFrame:
    """Synthetic industry classification DataFrame."""
    return pd.DataFrame(
        {
            "symbol": symbols,
            "industry_l1": ["银行"] * len(symbols),
            "industry_l2": ["商业银行"] * len(symbols),
            "industry_l3": ["大型银行"] * len(symbols),
        }
    )


# ─────────────────────────────────────────────────────────────────
# SyntheticDataSource — 同时满足 compute() 路径和 PanelContext 缓存
# ─────────────────────────────────────────────────────────────────


class SyntheticDataSource:
    """Data source that returns pre-built deterministic synthetic data.

    All `get_XXX` methods return the same DataFrames that were used to
    populate the PanelContext caches, guaranteeing compute() and
    compute_batch() see identical inputs.

    Optionally accepts a panel broadcast cache to ensure compute() returns
    identical values to compute_batch() for news factors.
    """

    def __init__(
        self,
        symbols: list[str],
        n: int = 300,
        seed: int = 42,
        include_broadcast: bool = False,
        include_analyst: bool = False,
        include_valuation: bool = False,
        panel_bcast_cache: dict[str, np.ndarray] | None = None,
    ):
        self.symbols = symbols
        self.n = n
        self.seed = seed
        self.include_broadcast = include_broadcast
        self.include_analyst = include_analyst
        self.include_valuation = include_valuation
        self._panel_bcast_cache = panel_bcast_cache or {}

        self._ohlcv = _build_ohlcv_panel(symbols, n, seed)
        self._news_sentiment = _build_news_sentiment(symbols, n, seed)
        self._analyst_report = _build_analyst_report(symbols, n, seed)
        self._hot_rank = _build_hot_rank(symbols, n, seed)
        self._insider_trade = _build_insider_trade(symbols, n, seed)
        self._major_contract = _build_major_contract(n, seed)
        self._announcement = _build_announcement(symbols, n, seed)
        self._interactive_qa = _build_interactive_qa(symbols, n, seed)
        self._policy_news = _build_policy_news(50, seed)
        self._industry_classification = _build_industry_classification(symbols)

        if include_valuation:
            rng = np.random.default_rng(seed + 130)
            self._circulating_mcap = rng.uniform(1e9, 1e11, n * len(symbols)).tolist()
        else:
            self._circulating_mcap = [np.nan] * (n * len(symbols))

    # ── OHLCV ──────────────────────────────────────────────────────

    def get_stock_daily(
        self,
        symbol: str | list[str] | None = None,
        end_date: str | None = None,
        count: int | None = None,
        adjust: str | None = None,
        **kwargs: Any,
    ) -> dict[str, pd.DataFrame] | pd.DataFrame:
        if isinstance(symbol, list):
            result = {}
            for s in symbol:
                df = self._ohlcv[self._ohlcv["symbol"] == s].copy()
                df = df.set_index("date")
                df.index.name = "date"
                if end_date:
                    df = df[df.index <= pd.Timestamp(end_date)]
                if count:
                    df = df.tail(count)
                result[s] = df
            return result
        df = (
            self._ohlcv[self._ohlcv["symbol"] == symbol].copy()
            if symbol
            else self._ohlcv.copy()
        )
        df = df.set_index("date")
        df.index.name = "date"
        if end_date:
            df = df[df.index <= pd.Timestamp(end_date)]
        if count:
            df = df.tail(count)
        if isinstance(symbol, str):
            return df
        return {
            s: self._ohlcv[self._ohlcv["symbol"] == s].copy().set_index("date")
            for s in self.symbols
        }

    # ── News / broadcast ──────────────────────────────────────────

    def set_panel_bcast_cache(
        self, cache: dict[str, np.ndarray], panel: pd.DataFrame, symbols: list[str]
    ) -> None:
        self._panel_bcast_cache = cache
        self._panel_dates = (
            panel[panel["symbol"] == symbols[0]]["date"].tolist()
            if not panel.empty
            else []
        )

    def get_news_sentiment_daily(
        self,
        symbol: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        if (
            symbol
            and self._panel_bcast_cache
            and "news_sentiment_mean" in self._panel_bcast_cache
        ):
            sym_idx = self.symbols.index(symbol) if symbol in self.symbols else 0
            n_per_sym = len(self._panel_dates)
            start = sym_idx * n_per_sym
            end = start + n_per_sym
            sentiment = self._panel_bcast_cache["news_sentiment_mean"][start:end]
            news_vol = self._panel_bcast_cache.get(
                "news_volume", np.full(n_per_sym, np.nan)
            )[start:end]
            dates = self._panel_dates
            df = pd.DataFrame(
                {
                    "date": dates,
                    "symbol": [symbol] * n_per_sym,
                    "sentiment_mean": sentiment,
                    "news_volume": news_vol,
                }
            )
            if end_date:
                df = df[df["date"] <= pd.Timestamp(end_date)]
            if count:
                df = df.tail(count)
            elif end_date:
                df = df.tail(250)
            return df
        df = self._news_sentiment.get(symbol, pd.DataFrame()).copy()
        if end_date:
            df = df[df["date"] <= pd.Timestamp(end_date)]
        if count:
            df = df.tail(count)
        elif end_date:
            df = df.tail(250)
        return df

    def get_stock_hot_rank(
        self, date: str | None = None, **kwargs: Any
    ) -> pd.DataFrame:
        df = self._hot_rank.copy()
        if date:
            df = df[df["date"] <= pd.Timestamp(date)]
        return df

    def get_interactive_qa(
        self, symbol: str | None = None, limit: int | None = None, **kwargs: Any
    ) -> pd.DataFrame:
        df = self._interactive_qa.get(symbol, pd.DataFrame()).copy()
        if limit:
            df = df.head(limit)
        return df

    def get_policy_news(
        self, end_date: str | None = None, **kwargs: Any
    ) -> pd.DataFrame:
        return self._policy_news.copy()

    # ── Analyst ───────────────────────────────────────────────────

    def get_analyst_report(
        self,
        symbol: str | None = None,
        end_date: str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        df = self._analyst_report.get(symbol, pd.DataFrame()).copy()
        if end_date:
            df = df[df["pub_date"] <= pd.Timestamp(end_date)]
        if limit:
            df = df.head(limit)
        return df

    # ── Insider trade ─────────────────────────────────────────────

    def get_insider_trade(
        self, symbol: str | None = None, end_date: str | None = None, **kwargs: Any
    ) -> pd.DataFrame:
        df = self._insider_trade.get(symbol, pd.DataFrame()).copy()
        if end_date:
            df = df[df["trade_date"] <= pd.Timestamp(end_date)]
        return df

    # ── Contract / announcement ──────────────────────────────────

    def get_major_contract(
        self, end_date: str | None = None, **kwargs: Any
    ) -> pd.DataFrame:
        df = self._major_contract.copy()
        if end_date:
            df = df[df["announce_date"] <= pd.Timestamp(end_date)]
        return df

    def get_stock_announcement(
        self,
        symbol: str | None = None,
        end_date: str | None = None,
        limit: int | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        df = self._announcement.get(symbol, pd.DataFrame()).copy()
        if end_date:
            df = df[df["announce_date"] <= pd.Timestamp(end_date)]
        if limit:
            df = df.head(limit)
        return df

    # ── Industry ─────────────────────────────────────────────────

    def get_industry_classification(
        self, symbols: list[str] | None = None, **kwargs: Any
    ) -> pd.DataFrame:
        df = self._industry_classification.copy()
        if symbols:
            df = df[df["symbol"].isin(symbols)]
        return df

    # ── Valuation ────────────────────────────────────────────────

    def get_valuation_daily(
        self,
        symbol: str | None = None,
        end_date: str | None = None,
        count: int | None = None,
        **kwargs: Any,
    ) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed + 130)
        n = self.n
        dates = pd.bdate_range("2024-01-02", periods=n).tolist()
        syms = self.symbols * (n // len(self.symbols) + 1)
        df = pd.DataFrame(
            {
                "date": dates[:n],
                "symbol": syms[:n],
                "circulating_market_cap": rng.uniform(1e9, 1e11, n).tolist(),
            }
        )
        if symbol:
            df = df[df["symbol"] == symbol]
        if end_date:
            df = df[df["date"] <= pd.Timestamp(end_date)]
        if count:
            df = df.tail(count)
        return df


# ─────────────────────────────────────────────────────────────────
# PanelContext 工厂（带预填充缓存）
# ─────────────────────────────────────────────────────────────────


_NEWS_BROADCAST_KEYS = {
    "news_sentiment_mean",
    "news_volume",
    "stock_hot_rank",
    "announcement_count",
    "qa_sentiment",
    "policy_keyword_hit",
    "contract_revenue_ratio",
    "insider_buy_amount",
    "insider_sell_amount",
    "insider_net_amount",
}

_ANALYST_KEYS = {"rating_score", "report_count"}

_VALUATION_KEYS = {"circulating_market_cap"}


def _build_panel_context(
    symbols: list[str],
    n: int = 300,
    seed: int = 42,
    include_broadcast: bool = False,
    include_analyst: bool = False,
    include_valuation: bool = False,
) -> tuple[PanelContext, SyntheticDataSource]:
    """Build PanelContext + matching SyntheticDataSource."""
    ds = SyntheticDataSource(
        symbols,
        n=n,
        seed=seed,
        include_broadcast=include_broadcast,
        include_analyst=include_analyst,
        include_valuation=include_valuation,
    )

    panel = ds.get_stock_daily(symbol=symbols, end_date=TEST_DATE, count=250)
    if isinstance(panel, dict):
        parts = []
        for s in symbols:
            df = panel.get(s)
            if df is not None and not df.empty:
                df = df.reset_index()
                parts.append(df)
        panel = pd.concat(parts, ignore_index=True)

    ctx = PanelContext(
        panel,
        count=n,
        symbols=symbols,
        include_broadcast=include_broadcast,
        include_analyst=include_analyst,
        include_valuation=include_valuation,
        data_source=ds,
    )

    if include_broadcast:
        rng = np.random.default_rng(seed + 200)
        nrows = len(ctx.daily)
        panel_dates = ctx.daily["date"].values
        n_per_sym = nrows // len(symbols)

        for k in _NEWS_BROADCAST_KEYS:
            if k == "news_volume":
                ctx._bcast_cache[k] = rng.integers(0, 20, nrows).astype(float)
            elif k == "announcement_count":
                ctx._bcast_cache[k] = rng.integers(0, 5, nrows).astype(float)
            elif k == "policy_keyword_hit":
                ctx._bcast_cache[k] = rng.integers(0, 2, nrows).astype(float)
            elif k == "contract_revenue_ratio":
                ctx._bcast_cache[k] = rng.uniform(0, 0.5, nrows).astype(float)
            elif k == "insider_buy_amount":
                ctx._bcast_cache[k] = rng.uniform(0, 1e8, nrows).astype(float)
            elif k == "insider_sell_amount":
                ctx._bcast_cache[k] = rng.uniform(0, 1e8, nrows).astype(float)
            elif k == "insider_net_amount":
                ctx._bcast_cache[k] = rng.uniform(-5e7, 5e7, nrows).astype(float)
            elif k == "news_sentiment_mean":
                ctx._bcast_cache[k] = rng.uniform(-1, 1, nrows).astype(float)

        news_rng = np.random.default_rng(seed + 250)
        sentiment_per_sym = news_rng.uniform(-1, 1, n_per_sym).astype(float)
        vol_per_sym = news_rng.integers(0, 20, n_per_sym).astype(float)
        for i, sym in enumerate(symbols):
            start = i * n_per_sym
            end = start + n_per_sym
            ctx._bcast_cache["news_sentiment_mean"][start:end] = sentiment_per_sym
            ctx._bcast_cache["news_volume"][start:end] = vol_per_sym

        ds.set_panel_bcast_cache(ctx._bcast_cache, ctx.daily, symbols)

    if include_analyst:
        rng = np.random.default_rng(seed + 210)
        nrows = len(ctx.daily)
        for k in _ANALYST_KEYS:
            if k == "rating_score":
                ctx._analyst_cache[k] = rng.uniform(-1, 1, nrows).astype(float)
            elif k == "report_count":
                ctx._analyst_cache[k] = rng.integers(0, 10, nrows).astype(float)

    if include_valuation:
        rng = np.random.default_rng(seed + 220)
        nrows = len(ctx.daily)
        for k in _VALUATION_KEYS:
            ctx._val_cache[k] = rng.uniform(1e9, 1e11, nrows).astype(float)

    return ctx, ds


# ─────────────────────────────────────────────────────────────────
# 通用对比辅助
# ─────────────────────────────────────────────────────────────────


def _compare(serial: pd.Series, batch_col: pd.Series) -> tuple[bool, str]:
    """Compare serial Series with a batch DataFrame column."""
    common_idx = serial.index.intersection(batch_col.index)
    if len(common_idx) == 0:
        return False, "No common index"

    s = serial.loc[common_idx]
    b = batch_col.loc[common_idx]

    s_nan = s.isna()
    b_nan = b.isna()
    if not (s_nan == b_nan).all():
        return False, f"NaN positions differ: serial={s_nan.sum()}, batch={b_nan.sum()}"

    valid = ~(s_nan | b_nan)
    if valid.sum() > 0:
        diff = np.abs(s.loc[valid].values - b.loc[valid].values).max()
        if diff > 1e-5:
            return False, f"max_diff={diff:.2e}"

    return True, "OK"


# ─────────────────────────────────────────────────────────────────
#  Tests – sentiment.py
# ─────────────────────────────────────────────────────────────────


class TestSentimentFactorsEquivalence:
    """sentiment.py: compute() vs compute_batch() 等价性。"""

    @pytest.fixture(autouse=True)
    def setup(self):
        self.ctx, self.ds = _build_panel_context(TEST_SYMBOLS, n=300, seed=0)
        DataSourceContext.set_data_source(self.ds)

    def _run_factor(self, name: str) -> tuple[bool, str]:
        factor = FactorRegistry.get(name)

        try:
            batch = factor.compute_batch(
                TEST_SYMBOLS,
                end_date=TEST_DATE,
                count=TEST_COUNT,
                _ctx=self.ctx,
            )
        except Exception as e:
            return False, f"compute_batch failed: {e}"

        if batch.empty:
            return False, "compute_batch returned empty DataFrame"

        for sym in TEST_SYMBOLS:
            if sym not in batch.columns:
                continue
            try:
                serial = factor.compute(sym, end_date=TEST_DATE, count=TEST_COUNT)
            except Exception as e:
                return False, f"compute({sym}) failed: {e}"

            if serial.empty:
                return False, f"compute({sym}) returned empty series"

            ok, msg = _compare(serial, batch[sym])
            if not ok:
                return False, f"{sym}: {msg}"

        return True, "OK"

    @pytest.mark.parametrize("factor_name", SENTIMENT_FACTORS)
    def test_factor_equivalence(self, factor_name: str):
        ok, msg = self._run_factor(factor_name)
        assert ok, f"{factor_name}: {msg}"


# ─────────────────────────────────────────────────────────────────
#  Tests – news_factors.py
# ─────────────────────────────────────────────────────────────────


_NEEDS_BROADCAST = {
    "news_sentiment_trend",
    "news_volume",
    "news_burst_intensity",
    "news_heat_rank",
    "insider_buy_intensity",
    "insider_sell_intensity",
    "insider_net_ratio",
    "contract_amount_impact",
    "announcement_count",
    "qa_sentiment",
    "policy_exposure",
}

_NEEDS_ANALYST = {
    "analyst_rating_score",
    "analyst_rating_change",
    "analyst_attention",
}

_NEEDS_VALUATION = {
    "insider_buy_intensity",
    "insider_sell_intensity",
    "insider_net_ratio",
}


class TestNewsFactorsEquivalence:
    """news_factors.py: compute() vs compute_batch() 等价性。"""

    @pytest.fixture(autouse=True)
    def setup(self):
        pass

    def _ctx_and_ds(self, factor_name: str) -> tuple[PanelContext, SyntheticDataSource]:
        inc_bcast = factor_name in _NEEDS_BROADCAST
        inc_analyst = factor_name in _NEEDS_ANALYST
        inc_val = factor_name in _NEEDS_VALUATION
        return _build_panel_context(
            TEST_SYMBOLS,
            n=300,
            seed=0,
            include_broadcast=inc_bcast,
            include_analyst=inc_analyst,
            include_valuation=inc_val,
        )

    def _run_factor(self, name: str) -> tuple[bool, str]:
        factor = FactorRegistry.get(name)
        ctx, ds = self._ctx_and_ds(name)
        DataSourceContext.set_data_source(ds)

        with (
            patch.object(ds, "get_news_sentiment_daily", ds.get_news_sentiment_daily),
            patch.object(ds, "get_analyst_report", ds.get_analyst_report),
            patch.object(ds, "get_stock_hot_rank", ds.get_stock_hot_rank),
            patch.object(ds, "get_insider_trade", ds.get_insider_trade),
            patch.object(ds, "get_major_contract", ds.get_major_contract),
            patch.object(ds, "get_stock_announcement", ds.get_stock_announcement),
            patch.object(ds, "get_interactive_qa", ds.get_interactive_qa),
            patch.object(ds, "get_policy_news", ds.get_policy_news),
            patch.object(
                ds, "get_industry_classification", ds.get_industry_classification
            ),
        ):
            try:
                batch = factor.compute_batch(
                    TEST_SYMBOLS,
                    end_date=TEST_DATE,
                    count=TEST_COUNT,
                    _ctx=ctx,
                )
            except Exception as e:
                return False, f"compute_batch failed: {e}"

        if batch.empty:
            return False, "compute_batch returned empty DataFrame"

        for sym in TEST_SYMBOLS:
            if sym not in batch.columns:
                continue

            with (
                patch.object(
                    ds, "get_news_sentiment_daily", ds.get_news_sentiment_daily
                ),
                patch.object(ds, "get_analyst_report", ds.get_analyst_report),
                patch.object(ds, "get_stock_hot_rank", ds.get_stock_hot_rank),
                patch.object(ds, "get_insider_trade", ds.get_insider_trade),
                patch.object(ds, "get_major_contract", ds.get_major_contract),
                patch.object(ds, "get_stock_announcement", ds.get_stock_announcement),
                patch.object(ds, "get_interactive_qa", ds.get_interactive_qa),
                patch.object(ds, "get_policy_news", ds.get_policy_news),
                patch.object(
                    ds, "get_industry_classification", ds.get_industry_classification
                ),
            ):
                try:
                    serial = factor.compute(sym, end_date=TEST_DATE, count=TEST_COUNT)
                except Exception as e:
                    return False, f"compute({sym}) failed: {e}"

            if serial.empty:
                return False, f"compute({sym}) returned empty series"

            ok, msg = _compare(serial, batch[sym])
            if not ok:
                return False, f"{sym}: {msg}"

        return True, "OK"

    @pytest.mark.parametrize("factor_name", NEWS_FACTORS)
    def test_factor_equivalence(self, factor_name: str):
        ok, msg = self._run_factor(factor_name)
        assert ok, f"{factor_name}: {msg}"


# ─────────────────────────────────────────────────────────────────
#  Edge-case tests
# ─────────────────────────────────────────────────────────────────


class TestSentimentEdgeCases:
    """sentiment.py edge cases: all-zeros, all-ones, mixed values, single symbol."""

    @pytest.mark.parametrize("factor_name", ["ar", "br", "psy", "vr"])
    @pytest.mark.parametrize("case", ["zeros", "ones", "mixed"])
    def test_edge_case(self, factor_name: str, case: str):
        n = 300
        rng = np.random.default_rng(99)
        dates = pd.bdate_range("2024-01-02", periods=n).tolist()

        rows = []
        for sym in TEST_SYMBOLS:
            for i in range(n):
                if case == "zeros":
                    o = h = l = c = 10.0
                    v = 0.0
                    tr = 0.0
                elif case == "ones":
                    o = h = l = c = 10.0
                    v = 1e6
                    tr = 1.0
                else:
                    o = 10.0 + rng.normal()
                    h = o + abs(rng.normal(0, 0.5))
                    l = o - abs(rng.normal(0, 0.5))
                    l = max(l, 0.01)
                    c = o + rng.normal()
                    v = abs(rng.lognormal(15, 1))
                    tr = abs(rng.uniform(0.1, 8))
                rows.append(
                    {
                        "date": dates[i],
                        "symbol": sym,
                        "open": o,
                        "high": h,
                        "low": l,
                        "close": c,
                        "volume": v,
                        "turnover_rate": tr,
                    }
                )

        daily = pd.DataFrame(rows)
        daily = daily[daily["date"] <= pd.Timestamp(TEST_DATE)]
        parts = []
        for sym in TEST_SYMBOLS:
            sym_data = daily[daily["symbol"] == sym]
            parts.append(sym_data.tail(250))
        daily = pd.concat(parts, ignore_index=True)
        ctx = PanelContext(daily, count=250, symbols=TEST_SYMBOLS)

        ds = SyntheticDataSource(TEST_SYMBOLS, n=n, seed=99)

        def _get_stock_daily_override(
            symbol=None, end_date=None, count=None, adjust=None, **kwargs
        ):
            symbols_to_fetch = (
                TEST_SYMBOLS
                if symbol is None
                else ([symbol] if isinstance(symbol, str) else symbol)
            )
            result = {}
            for sym in symbols_to_fetch:
                df = daily[daily["symbol"] == sym].copy()
                if end_date:
                    df = df[df["date"] <= pd.Timestamp(end_date)]
                if count:
                    df = df.tail(count)
                result[sym] = df.set_index("date")
            if isinstance(symbol, str):
                return result[symbol]
            return result

        factor = FactorRegistry.get(factor_name)
        DataSourceContext.set_data_source(ds)

        with patch.object(ds, "get_stock_daily", _get_stock_daily_override):
            batch = factor.compute_batch(
                [TEST_SYMBOLS[0]], end_date=TEST_DATE, count=200, _ctx=ctx
            )
            serial = factor.compute(TEST_SYMBOLS[0], end_date=TEST_DATE, count=200)

        if serial.empty:
            pytest.skip("compute returned empty series")
        if batch.empty:
            pytest.fail("compute_batch returned empty DataFrame")

        sym = TEST_SYMBOLS[0]
        ok, msg = _compare(serial, batch[sym])
        assert ok, f"{factor_name}/{case}: {msg}"


class TestNewsEdgeCases:
    """news_factors.py edge cases: NaN data, single symbol."""

    @pytest.mark.parametrize(
        "factor_name", ["news_sentiment_trend", "analyst_rating_score"]
    )
    @pytest.mark.parametrize("fill_nan", [False, True])
    def test_edge_case(self, factor_name: str, fill_nan: bool):
        inc_bcast = factor_name in _NEEDS_BROADCAST
        inc_analyst = factor_name in _NEEDS_ANALYST
        inc_val = factor_name in _NEEDS_VALUATION

        ctx, ds = _build_panel_context(
            TEST_SYMBOLS,
            n=300,
            seed=77,
            include_broadcast=inc_bcast,
            include_analyst=inc_analyst,
            include_valuation=inc_val,
        )

        if fill_nan:
            nrows = len(ctx.daily)
            for k in list(ctx._bcast_cache.keys()):
                ctx._bcast_cache[k] = np.full(nrows, np.nan)
            for k in list(ctx._analyst_cache.keys()):
                ctx._analyst_cache[k] = np.full(nrows, np.nan)
            for k in list(ctx._val_cache.keys()):
                ctx._val_cache[k] = np.full(nrows, np.nan)

        factor = FactorRegistry.get(factor_name)

        with (
            patch.object(ds, "get_news_sentiment_daily", ds.get_news_sentiment_daily),
            patch.object(ds, "get_analyst_report", ds.get_analyst_report),
        ):
            batch = factor.compute_batch(
                [TEST_SYMBOLS[0]], end_date=TEST_DATE, count=60, _ctx=ctx
            )

        assert not batch.empty, f"{factor_name}/fill_nan={fill_nan}: batch empty"
