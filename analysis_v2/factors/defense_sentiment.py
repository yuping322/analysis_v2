"""
Defense 情绪与流动性因子

从 evaluate_defense_alpha_theme.add_sentiment_composite / add_liquidity_factors 移植。
所有因子使用 get_stock_daily() 返回的 OHLCV + turn 数据。
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry

logger = logging.getLogger(__name__)

# ── 辅助函数 ────────────────────────────────────────────────────

_STREAK_WINDOWS = (3, 5, 10)


def _fetch_ohlcv(symbol: str, end_date: str | None, count: int) -> pd.DataFrame:
    """获取个股OHLCV数据（含turn=换手率）"""
    from ..core.config import WARMUP_MARGIN
    from ..data.abstract_data_source import DataSourceContext

    ds = DataSourceContext.get_data_source()
    fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
    return ds.get_stock_daily(
        symbol, end_date=end_date, count=fetch_count, adjust="qfq"
    )


def _compute_streaks(close: pd.Series, up: bool = True) -> dict[int, pd.Series]:
    """计算连续上涨/下跌天数

    up=True:  连续上涨天数（close > close.shift(1)）
    up=False: 连续下跌天数（close < close.shift(1)）
    返回 {window: streak_binary_indicator}，值=1表示满足条件。
    """
    cond = close.pct_change() > 0 if up else close.pct_change() < 0
    # 累计连续天数
    streak = cond.astype(int)
    streak = streak * (streak.groupby((streak != streak.shift(1)).cumsum()).cumsum() + 1)
    result = {}
    for w in _STREAK_WINDOWS:
        result[w] = (streak >= w).astype(float)
    return result


def _robust_zscore(s: pd.Series, cap: float = 5.0) -> pd.Series:
    """MAD-based robust z-score"""
    s = s.astype(float).copy()
    med = s.median()
    mad = (s - med).abs().median() * 1.4826
    if mad == 0 or np.isnan(mad):
        return (s - med) / (s.std() + 1e-12)
    capped = s.clip(med - cap * mad, med + cap * mad) if cap > 0 else s
    return (capped - capped.mean()) / (capped.std() + 1e-12)


# ── 情绪因子 (Volume/Amount-based) ──────────────────────────────


@FactorRegistry.register("defense_vol_abnormality", aliases=["VOL_ABNORMALITY"])
class DefenseVolAbnormalityFactor(FactorBase):
    """成交量异常度: (v - v.rolling(20).mean()) / v.rolling(20).std()"""

    name = "defense_vol_abnormality"
    category = "defense_sentiment"
    description = "成交量异常度 — (v - 20dMA) / 20dStd"
    min_history = 70

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        v = df["volume"].astype(float)
        ma20 = v.rolling(20, min_periods=5).mean()
        std20 = v.rolling(20, min_periods=5).std()
        result = (v - ma20) / std20.replace(0, np.nan)
        return _trim_result(result, count)


@FactorRegistry.register("defense_vol_deviation", aliases=["VOL_DEVIATION"])
class DefenseVolDeviationFactor(FactorBase):
    """成交量偏离度: (v - v.rolling(20).mean()) / v.rolling(20).mean()"""

    name = "defense_vol_deviation"
    category = "defense_sentiment"
    description = "成交量偏离度 — (v - 20dMA) / 20dMA"
    min_history = 70

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        v = df["volume"].astype(float)
        ma20 = v.rolling(20, min_periods=5).mean()
        result = (v - ma20) / ma20.replace(0, np.nan)
        return _trim_result(result, count)


@FactorRegistry.register("defense_amount_abnormality", aliases=["AMOUNT_ABNORMALITY"])
class DefenseAmountAbnormalityFactor(FactorBase):
    """成交额异常度: amount / amount.rolling(20).mean()"""

    name = "defense_amount_abnormality"
    category = "defense_sentiment"
    description = "成交额异常度 — amount / 20dMA"
    min_history = 70

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        a = df["amount"].astype(float)
        ma20 = a.rolling(20, min_periods=5).mean()
        result = a / ma20.replace(0, np.nan)
        return _trim_result(result, count)


@FactorRegistry.register("defense_amount_trend", aliases=["AMOUNT_TREND"])
class DefenseAmountTrendFactor(FactorBase):
    """成交额趋势: amount.rolling(5).mean() / amount.rolling(20).mean()"""

    name = "defense_amount_trend"
    category = "defense_sentiment"
    description = "成交额趋势 — 5dMA / 20dMA"
    min_history = 70

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        a = df["amount"].astype(float)
        ma5 = a.rolling(5, min_periods=2).mean()
        ma20 = a.rolling(20, min_periods=5).mean()
        result = ma5 / ma20.replace(0, np.nan)
        return _trim_result(result, count)


@FactorRegistry.register("defense_turnover_change", aliases=["TURNOVER_CHANGE"])
class DefenseTurnoverChangeFactor(FactorBase):
    """换手率变化: turn.pct_change(20)"""

    name = "defense_turnover_change"
    category = "defense_sentiment"
    description = "换手率变化 — 20日pct_change"
    min_history = 70

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        turn = df["turn"].astype(float)
        result = turn.pct_change(20, fill_method=None)
        return _trim_result(result, count)


# ── 连续上涨/下跌天数 ──────────────────────────────────────────

for _w in [3, 5, 10]:

    @FactorRegistry.register(f"defense_streak_up_{_w}", aliases=[f"STREAK_UP_{_w}"])
    class DefenseStreakUpFactor(FactorBase):
        name = f"defense_streak_up_{_w}"
        category = "defense_sentiment"
        description = f"连续上涨≥{_w}天"
        min_history = _w + 10

        def __init_subclass__(cls, **kwargs):
            cls.__w = _w

        def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
            w = type(self).__w  # noqa: F841
            count = kwargs.get("count")
            df = _fetch_ohlcv(symbol, end_date, count)
            if df.empty:
                return pd.Series(dtype=float)
            streaks = _compute_streaks(df["close"], up=True)
            result = streaks[w]
            return _trim_result(result, count)

    # 修复：动态生成的类需要唯一名字
    DefenseStreakUpFactor.__name__ = f"DefenseStreakUp{_w}Factor"

    @FactorRegistry.register(f"defense_streak_down_{_w}", aliases=[f"STREAK_DOWN_{_w}"])
    class DefenseStreakDownFactor(FactorBase):
        name = f"defense_streak_down_{_w}"
        category = "defense_sentiment"
        description = f"连续下跌≥{_w}天"
        min_history = _w + 10

        def __init_subclass__(cls, **kwargs):
            cls.__w = _w

        def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
            w = type(self).__w  # noqa: F841
            count = kwargs.get("count")
            df = _fetch_ohlcv(symbol, end_date, count)
            if df.empty:
                return pd.Series(dtype=float)
            streaks = _compute_streaks(df["close"], up=False)
            result = streaks[w]
            return _trim_result(result, count)

    DefenseStreakDownFactor.__name__ = f"DefenseStreakDown{_w}Factor"


# ── 流动性因子 (Turnover-based) ────────────────────────────────

del _w  # clean up loop variable
del _STREAK_WINDOWS


@FactorRegistry.register("defense_turnover", aliases=["TURNOVER"])
class DefenseTurnoverFactor(FactorBase):
    """换手率"""

    name = "defense_turnover"
    category = "defense_liquidity"
    description = "换手率"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        return _trim_result(df["turn"].astype(float), count)


@FactorRegistry.register("defense_turnover_ma5", aliases=["TURNOVER_MA5"])
class DefenseTurnoverMa5Factor(FactorBase):
    """换手率 5日移动平均"""

    name = "defense_turnover_ma5"
    category = "defense_liquidity"
    description = "换手率 5日MA"
    min_history = 25

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        result = df["turn"].astype(float).rolling(5, min_periods=2).mean()
        return _trim_result(result, count)


@FactorRegistry.register("defense_turnover_ma20", aliases=["TURNOVER_MA20"])
class DefenseTurnoverMa20Factor(FactorBase):
    """换手率 20日移动平均"""

    name = "defense_turnover_ma20"
    category = "defense_liquidity"
    description = "换手率 20日MA"
    min_history = 70

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        result = df["turn"].astype(float).rolling(20, min_periods=5).mean()
        return _trim_result(result, count)


@FactorRegistry.register("defense_turnover_price_corr", aliases=["TURNOVER_PRICE_CORR"])
class DefenseTurnoverPriceCorrFactor(FactorBase):
    """换手率与价格的滚动秩相关 (Spearman-like)"""

    name = "defense_turnover_price_corr"
    category = "defense_liquidity"
    description = "换手率-价格相关"
    min_history = 120

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        turn = df["turn"].astype(float)
        close = df["close"].astype(float)
        corr = turn.rolling(20, min_periods=10).corr(close)
        return _trim_result(corr.fillna(0), count)


@FactorRegistry.register("defense_amihud", aliases=["AMIHUD", "liquidity_amihud"])
class DefenseAmihudFactor(FactorBase):
    """Amihud 非流动性指标: |close.pct_change()| / amount * 1e8"""

    name = "defense_amihud"
    category = "defense_liquidity"
    description = "Amihud非流动性 — |收益|/成交额×1e8"
    min_history = 20

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        ret_abs = df["close"].pct_change().abs()
        safe_amt = df["amount"].replace(0, np.nan)
        result = ret_abs / safe_amt * 1e8
        return _trim_result(result, count)


@FactorRegistry.register("defense_amihud_ma20", aliases=["AMIHUD_MA20"])
class DefenseAmihudMa20Factor(FactorBase):
    """Amihud非流动性 20日均值"""

    name = "defense_amihud_ma20"
    category = "defense_liquidity"
    description = "Amihud非流动性 20日MA"
    min_history = 70

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        df = _fetch_ohlcv(symbol, end_date, count)
        if df.empty:
            return pd.Series(dtype=float)
        ret_abs = df["close"].pct_change().abs()
        safe_amt = df["amount"].replace(0, np.nan)
        amihud = ret_abs / safe_amt * 1e8
        result = amihud.rolling(20, min_periods=5).mean()
        return _trim_result(result, count)
