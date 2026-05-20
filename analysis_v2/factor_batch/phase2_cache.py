"""Phase 2 文件组内共享行情/收益矩阵，避免每个因子重复拉取 OHLCV。"""

from __future__ import annotations

import contextvars
import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator

import pandas as pd
from analysis_v2.data._error import API_EXCEPTIONS, _MUST_RERAISE

if TYPE_CHECKING:
    from ..data.abstract_data_source import AbstractDataSource

logger = logging.getLogger(__name__)

_DEFAULT_FETCH = 500

_cache_var: contextvars.ContextVar[Phase2Cache | None] = contextvars.ContextVar(
    "phase2_cache", default=None
)


def _norm_symbols(symbols: list[str]) -> list[str]:
    return [str(s).lower() for s in symbols]


class Phase2Cache:
    """单次 Phase2 日期 × 文件组 计算上下文。"""

    __slots__ = (
        "symbols",
        "end_date",
        "adjust",
        "fetch_count",
        "returns_df",
        "shibor_change",
    )

    def __init__(
        self,
        symbols: list[str],
        end_date: str,
        adjust: str = "qfq",
        fetch_count: int = _DEFAULT_FETCH,
    ) -> None:
        self.symbols = _norm_symbols(symbols)
        self.end_date = end_date
        self.adjust = adjust
        self.fetch_count = fetch_count
        self.returns_df: pd.DataFrame | None = None
        self.shibor_change: pd.Series | None = None


def get_active_cache() -> Phase2Cache | None:
    return _cache_var.get()


def _lookup_daily(
    all_daily: dict[str, pd.DataFrame] | pd.DataFrame,
    sym: str,
) -> pd.DataFrame | None:
    if not isinstance(all_daily, dict):
        return None
    sym_l = str(sym).lower()
    df = all_daily.get(sym_l)
    if df is None:
        df = all_daily.get(sym)
    return df


def _daily_to_returns(
    symbols: list[str],
    all_daily: dict[str, pd.DataFrame] | pd.DataFrame,
) -> pd.DataFrame:
    ret_list: list[pd.Series] = []
    for sym in symbols:
        df = _lookup_daily(all_daily, sym)
        if df is None or df.empty or "close" not in df.columns:
            continue
        ret = df["close"].astype(float).pct_change(fill_method=None)
        if len(ret) >= 5:
            ret_list.append(ret.rename(str(sym).lower()))
    if not ret_list:
        return pd.DataFrame()
    return pd.concat(ret_list, axis=1, join="outer")


def build_returns_df(
    symbols: list[str],
    end_date: str | None,
    data_source: AbstractDataSource,
    *,
    adjust: str = "qfq",
    fetch_count: int = _DEFAULT_FETCH,
) -> pd.DataFrame:
    """构建宽表收益率 (index=date, columns=symbols lowercase)。"""
    from analysis_v2.data.session_cache import SessionDataSource
    from analysis_v2.factors.risk import _BATCH_DAYS_ESTIMATE

    symbols = _norm_symbols(symbols)
    if isinstance(data_source, SessionDataSource):
        all_daily = data_source.get_stock_daily(
            symbols, end_date=end_date, count=None, adjust=adjust
        )
    else:
        fc = max(fetch_count, _BATCH_DAYS_ESTIMATE)
        all_daily = data_source.get_stock_daily(
            symbols, end_date=end_date, count=fc, adjust=adjust
        )
    if not isinstance(all_daily, dict):
        return pd.DataFrame()
    return _daily_to_returns(symbols, all_daily)


def build_returns_df_extended(
    symbols: list[str],
    end_date: str | None,
    data_source: AbstractDataSource,
    *,
    adjust: str = "qfq",
    min_bars: int = _DEFAULT_FETCH,
) -> pd.DataFrame:
    """market 组单次扩展读盘，拉取更长历史（绕过 Session count 上限）。"""
    from analysis_v2.data.session_cache import SessionDataSource
    from analysis_v2.factors.risk import _BATCH_DAYS_ESTIMATE

    symbols = _norm_symbols(symbols)
    min_bars = max(min_bars, _BATCH_DAYS_ESTIMATE)
    ds = (
        data_source._ds
        if isinstance(data_source, SessionDataSource)
        else data_source
    )
    all_daily = ds.get_stock_daily(
        symbols, end_date=end_date, count=min_bars, adjust=adjust
    )
    if not isinstance(all_daily, dict):
        return pd.DataFrame()
    out = _daily_to_returns(symbols, all_daily)
    if not out.empty:
        logger.info(
            "Phase2 cache: extended returns %s (min_bars=%d)",
            out.shape,
            min_bars,
        )
    return out


def get_cached_returns(
    symbols: list[str],
    end_date: str | None,
    data_source: AbstractDataSource,
    *,
    adjust: str = "qfq",
    fetch_count: int = _DEFAULT_FETCH,
) -> pd.DataFrame | None:
    """优先返回 Phase2 缓存的 returns_df；空表视为 miss 并重建。"""
    symbols = _norm_symbols(symbols)
    cache = get_active_cache()
    if cache is not None and cache.returns_df is not None:
        if cache.returns_df.empty:
            cache.returns_df = build_returns_df(
                symbols, end_date, data_source, adjust=adjust, fetch_count=fetch_count
            )
        if not cache.returns_df.empty:
            cols = [c for c in symbols if c in cache.returns_df.columns]
            if cols:
                return cache.returns_df.reindex(columns=cols)
            return cache.returns_df
    built = build_returns_df(
        symbols, end_date, data_source, adjust=adjust, fetch_count=fetch_count
    )
    if cache is not None:
        cache.returns_df = built
    return built if not built.empty else None


def get_cached_shibor_change(data_source: AbstractDataSource) -> pd.Series | None:
    cache = get_active_cache()
    if cache is not None and cache.shibor_change is not None:
        return cache.shibor_change
    try:
        macro_df = data_source.get_macro_indicator(indicator_type="shibor")
    except API_EXCEPTIONS:
        return None
    if macro_df is None or macro_df.empty:
        return None
    from analysis_v2.factors.macro import _read_col

    return _read_col(macro_df, "shibor").diff()


@contextmanager
def phase2_cache_scope(
    symbols: list[str],
    end_date: str,
    data_source: AbstractDataSource,
    *,
    adjust: str = "qfq",
    fetch_count: int = _DEFAULT_FETCH,
    preload_macro: bool = False,
) -> Iterator[Phase2Cache]:
    """在 Phase2 单文件组×单日计算前预加载共享数据。"""
    from analysis_v2.factors.risk import _BATCH_DAYS_ESTIMATE

    symbols = _norm_symbols(symbols)
    cache = Phase2Cache(symbols, end_date, adjust, fetch_count)
    token = _cache_var.set(cache)
    try:
        cache.returns_df = build_returns_df(
            symbols, end_date, data_source, adjust=adjust, fetch_count=fetch_count
        )
        if preload_macro:
            if cache.returns_df is None or cache.returns_df.empty:
                cache.returns_df = build_returns_df_extended(
                    symbols, end_date, data_source, adjust=adjust
                )
            elif len(cache.returns_df) < _BATCH_DAYS_ESTIMATE:
                extended = build_returns_df_extended(
                    symbols, end_date, data_source, adjust=adjust
                )
                if not extended.empty and len(extended) > len(cache.returns_df):
                    cache.returns_df = extended
            cache.shibor_change = get_cached_shibor_change(data_source)
        logger.info(
            "Phase2 cache: returns %s, macro=%s",
            cache.returns_df.shape if cache.returns_df is not None else None,
            preload_macro,
        )
        yield cache
    finally:
        _cache_var.reset(token)
