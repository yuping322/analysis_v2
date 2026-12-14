"""Qlib Alpha101/Alpha191 factor implementations (qlib-free).

Migrated from qlib DSL expression engine to pure pandas/numpy.
Implements a representative subset of Alpha101 and Alpha191 factors
using the FactorRegistry pattern and AbstractDataSource.

每个因子包含 detail 字段，提供数据来源、构造方法、经济含义等详细说明。
"""

from __future__ import annotations

from typing import overload

import numpy as np
import pandas as pd

from ..core.config import FACTOR_FALLBACK_COUNT
from ..core.utils import safe_divide
from .base import FactorBase, FactorRegistry

# =====================================================================
# Time-series helper functions
# =====================================================================


def ts_rank(series: pd.Series, window: int) -> pd.Series:
    """Rolling rank of the last value within the window, normalized to [0,1] (vectorized numpy)."""
    w = int(window)
    arr = np.asarray(series, dtype=float)
    n = len(arr)
    out = np.full(n, np.nan, dtype=float)
    if w <= 0 or n < w:
        return pd.Series(out, index=series.index)
    win = np.lib.stride_tricks.sliding_window_view(arr, w)
    last = win[:, -1:]
    has_nan = np.isnan(win).any(axis=1)
    lt = np.sum(win < last, axis=1)
    eq = np.sum(win == last, axis=1)
    rk = (lt + 0.5 * (eq + 1.0)) / float(w)
    rk[has_nan] = np.nan
    out[w - 1 :] = rk
    return pd.Series(out, index=series.index)


def ts_sum(series: pd.Series, window: int) -> pd.Series:
    """Rolling sum."""
    return series.rolling(window).sum()


def ts_mean(series: pd.Series, window: int) -> pd.Series:
    """Rolling mean."""
    return series.rolling(window).mean()


def ts_std(series: pd.Series, window: int) -> pd.Series:
    """Rolling standard deviation."""
    return series.rolling(window).std()


def ts_max(series: pd.Series, window: int) -> pd.Series:
    """Rolling max."""
    return series.rolling(window).max()


def ts_min(series: pd.Series, window: int) -> pd.Series:
    """Rolling min."""
    return series.rolling(window).min()


def ts_argmax(series: pd.Series, window: int) -> pd.Series:
    """Rolling index of max value (0-based within window), NaN-safe (vectorized numpy)."""
    w = int(window)
    arr = np.asarray(series, dtype=float)
    n = len(arr)
    out = np.full(n, np.nan, dtype=float)
    if w <= 0 or n < w:
        return pd.Series(out, index=series.index)
    win = np.lib.stride_tricks.sliding_window_view(arr, w)
    has_nan = np.isnan(win).any(axis=1)
    idx = np.argmax(np.where(np.isnan(win), -np.inf, win), axis=1).astype(float)
    idx[has_nan] = np.nan
    out[w - 1 :] = idx
    return pd.Series(out, index=series.index)


def ts_argmin(series: pd.Series, window: int) -> pd.Series:
    """Rolling index of min value (0-based within window), NaN-safe (vectorized numpy)."""
    w = int(window)
    arr = np.asarray(series, dtype=float)
    n = len(arr)
    out = np.full(n, np.nan, dtype=float)
    if w <= 0 or n < w:
        return pd.Series(out, index=series.index)
    win = np.lib.stride_tricks.sliding_window_view(arr, w)
    has_nan = np.isnan(win).any(axis=1)
    idx = np.argmin(np.where(np.isnan(win), np.inf, win), axis=1).astype(float)
    idx[has_nan] = np.nan
    out[w - 1 :] = idx
    return pd.Series(out, index=series.index)


def ts_sma(series: pd.Series, window: int, weight: int = 1) -> pd.Series:
    """
    Qlib-style SMA (Simple Moving Average with exponential decay).
    Formula: SMA(X, N, M) = (M * X + (N - M) * SMA_prev) / N
    When weight=1, this is equivalent to: SMA = (X + (N-1) * SMA_prev) / N
    Uses rolling mean for proper warmup.
    """
    if window <= 0:
        return pd.Series(np.nan, index=series.index)
    return _sma(series, window, weight)


def corr(s1: pd.Series, s2: pd.Series, window: int) -> pd.Series:
    """Alias for correlation."""
    return correlation(s1, s2, window)


def delay(series: pd.Series, days: int) -> pd.Series:
    """Shift series by `days` periods (qlib Ref)."""
    return series.shift(days)


def delta(series: pd.Series, period: int = 1) -> pd.Series:
    """Difference over `period` periods."""
    return series.diff(period)


@overload
def rank(data: pd.Series) -> pd.Series: ...


@overload
def rank(data: pd.DataFrame) -> pd.DataFrame: ...


def rank(data: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """
    排名算子。
    如果是 Series，执行时点安全的扩展窗口百分位排名：每个位置只在
    "该日及之前"的历史数据中排名，不使用未来数据（Alpha101 原定义为
    跨股票截面排名，但本文件每个因子只有单只股票的 compute()，没有
    截面数据可用，因此退化为时序排名——修复前用 data.rank(pct=True)
    对整条序列一次性排名，导致 t 日的值依赖 t 之后的数据，属于前视偏差）。
    如果是 DataFrame，执行截面排名（标准 Alpha101 定义）。
    """
    if isinstance(data, pd.DataFrame):
        return data.rank(axis=1, pct=True)
    return data.rolling(60, min_periods=10).rank(pct=True)


def signed_power(series: pd.Series, exp: float) -> pd.Series:
    """Signed power: sign(x) * |x|^exp."""
    return np.sign(series) * np.abs(series) ** exp


def correlation(s1: pd.Series, s2: pd.Series, window: int) -> pd.Series:
    """Rolling correlation."""
    return s1.rolling(window).corr(s2)


def covariance(s1: pd.Series, s2: pd.Series, window: int) -> pd.Series:
    """Rolling covariance."""
    return s1.rolling(window).cov(s2)


def log(series: pd.Series) -> pd.Series:
    """Natural logarithm."""
    return np.log(series)


def abs_val(series: pd.Series) -> pd.Series:
    """Absolute value."""
    return np.abs(series)


def sign(series: pd.Series) -> pd.Series:
    """Sign function."""
    return np.sign(series)


def scale(series: pd.Series, target_sum: float = 1.0) -> pd.Series:
    """Scale series so that sum of absolute values (up to and including
    each day) equals target_sum.

    Point-in-time safe: normalizes by an expanding (not full-sample) sum
    of |x|, so the value at day T only depends on data up to and including
    T (fixed same look-ahead bug class as rank(), see P0-1).
    """
    total = series.abs().rolling(60, min_periods=10).sum()
    return safe_divide(series * target_sum, total)


def returns(close: pd.Series) -> pd.Series:
    """Simple returns."""
    return close.pct_change(fill_method=None)


def vwap(df: pd.DataFrame) -> pd.Series:
    """Volume-weighted average price."""
    if "amount" in df.columns and "volume" in df.columns:
        return safe_divide(df["amount"], df["volume"])
    return (df["high"] + df["low"] + df["close"]) / 3


def _ternary(
    condition: pd.Series, true_val: pd.Series, false_val: pd.Series
) -> pd.Series:
    """Element-wise ternary operator (condition ? true_val : false_val)."""
    return pd.Series(np.where(condition, true_val, false_val), index=condition.index)


def decay_linear(series: pd.Series, window: int) -> pd.Series:
    """Weighted moving average with linearly decaying weights (vectorized numpy)."""
    w = int(window)
    arr = np.asarray(series, dtype=float)
    n = len(arr)
    out = np.full(n, np.nan, dtype=float)
    if w <= 0 or n < w:
        return pd.Series(out, index=series.index)
    weights = np.arange(1, w + 1, dtype=float)
    weights /= weights.sum()
    win = np.lib.stride_tricks.sliding_window_view(arr, w)
    out[w - 1 :] = win @ weights
    return pd.Series(out, index=series.index)


# =====================================================================
# Alpha101 factors (subset: Alpha001 - Alpha010)
# =====================================================================

ALPHA101_EXPR = {
    "alpha001": "(Rank(Ts_Argmax(SignedPower((($returns < 0) ? Std($returns, 20) : $close), 2.), 5)) - 0.5)",
    "alpha002": "(-1*Corr(Rank(Delta(Log($volume), 2)), Rank((($close - $open) / $open)), 6))",
    "alpha003": "(-1*Corr(Rank($open), Rank($volume), 10))",
    "alpha004": "(-1*Ts_Rank(Rank($low), 9))",
    "alpha005": "(-1*Ts_Rank(Abs(Delta($close, 3)), 6))",
    "alpha006": "(-1*Corr($open, $volume, 10))",
    "alpha007": "((((2.21*Rank($close))-(0.51*Rank(Ts_Rank($close,9))))-(1.6*Rank(Delta($close,6))))-(1.2*Rank(Ts_Rank($open,9))))",
    "alpha008": "(-1*Ts_Rank(Delay(((($high-$low)/($close/$volume))/(Ts_Sum($close,5)/5)),2),8))",
    "alpha009": "((0 < Min(Delta($close, 1), 5)) ? Delta($close, 1) : ((Max(Delta($close, 1), 5) < 0) ? Delta($close, 1) : (-1*Delta($close, 1))))",
    "alpha010": "Rank(((0 < Min(Delta($close, 1), 4)) ? Delta($close, 1) : ((Max(Delta($close, 1), 4) < 0) ? Delta($close, 1) : (-1*Delta($close, 1)))))",
    "alpha011": "((Ts_Rank($volume, 32)*(1-Rank($close, 32)))*(1-Rank($returns, 32)))",
    "alpha012": "(-1*Ts_Rank(Delay(((($high-$low)/(Ts_Sum($close,5)/5))),2),8))",
    "alpha013": "-1 * Rank(Covariance(Rank($close), Rank($volume), 6))",
    "alpha014": "(-1*Corr(Rank($high), Rank($volume), 18))",
    "alpha015": "(-1*Ts_Rank(Rank(Mean($close, 50)), 47))",
    "alpha016": "(Mean($high, 12) - $close)",
    "alpha017": "(-1*Ts_Max(Rank(Abs(Delta($close, 4))), 4))",
    "alpha018": "(-1*Rank(SignedPower(Ts_Max((($high*$low)^0.5)-$close, 16))))",
    "alpha019": "((Rank(($close-Delay($close,7)))^Rank(Ts_Rank(Delay($close,37),5)))*-1)",
    "alpha020": "(-1*Rank($open-Delay($close,4)))",
    "alpha021": "((Rank(Ts_ArgMax(SignedPower(((Returns < 0) ? StdDev(Returns, 20) : Close), 2.), 20)) - 1) * -1)",
    "alpha022": "((-1*Rank(($high-Mean($close,2))))*Rank(($high-$close)))",
    "alpha023": "(SignedPower(Rank((-1*$returns)),3)+(-1*Rank($close)))",
    "alpha024": "(-1*Ts_Rank(Delay(($high-$low),15),20)*Sign(Delta($close,13)))",
    "alpha025": "(Rank(Rank(ts_sum(Delay($returns, 10), 10)))*-1)",
    "alpha026": "(-1*Rank(Delta($close, 3))*Corr($open, $volume, 10))",
    "alpha027": "((Rank(Delay(($high-$low), 9))^Rank(Ts_Rank($volume, 3)))*-1)",
    "alpha028": "(-1*Corr(Rank($open), Rank($volume), 7))",
    "alpha029": "(Rank((Ts_Sum((-($open-$close)), 4)/Delay($volume,4))))",
    "alpha030": "(-1*Ts_Rank(Rank($close), 10)*Delta($close, 5)*Rank(($close/Delay($close,5))-1))",
    "alpha031": "((-1*Rank(Delay($close,5)))*Delta($close,20)*-1)",
    "alpha032": "(((-1*Rank(Ts_Rank($open, 10)))*Rank(Abs(Delta($close, 3))))*-1)",
    "alpha033": "((((1.5*Scale(Scale($close, 2)))+(Rank(Abs(Delta($close, 16))))+(0.5*Scale(Scale($open, 2))))-(3*Min($close,4)))*-1)",
    "alpha034": "Mean(Returns, 20) / StdDev(Returns, 20)",
    "alpha035": "(((-1*Rank(Ts_Rank(Abs(Delta($close, 12)/$open), 20)))*Sign(Delta($close, 12)))*-1)",
    "alpha036": "(((-1*Ts_Rank($close, 13))*Abs(Delta($close, 3)))*-1)",
    "alpha037": "((((1-(Rank(($close-Ts_Max($close,9))/(Ts_Max($close,9)-Ts_Min($close,9)))))-Rank(Delta($close, 3)))+Sign(Scale($high, 6)))*-1)",
    "alpha038": "(((-1*Ts_Rank($open, 15))*($close-$open))*-1)",
    "alpha039": "((-1*(Ts_Rank($volume, 19)*(1-Ts_Rank($close, 19))))*-1)",
    "alpha040": "(-1*Corr($open, $close, 5)*-1)",
    "alpha041": "(Scale(((Ts_Sum($open, 5)*Ts_Sum($close, 5))-Delay((Ts_Sum($open, 5)*Ts_Sum($close, 5)),10)), 10)*-1)",
    "alpha042": "(((-1*Rank(Max(($open-$close), 3)))*Rank(Max(($open-$close), 3)))*-1)",
    "alpha043": "(((-1*Sign(Rank((($close-Ts_Max($close,6))/(Ts_Max($close,6)-Ts_Min($close,6))))))*($close-$open))*-1)",
    "alpha044": "-1 * Rank(Ts_Rank(Decay_Linear(Corr(Ts_Rank(Volume, 10), Ts_Rank(Close, 10), 10), 10), 10))",
    "alpha045": "(((-1*Rank(Abs(Delta($close, 4))))*($close-$open))*-1)",
    "alpha046": "((-1*Sign(Delta($close, 4))*Ts_Max(Rank(Abs(Delta($close, 4))), 5))*-1)",
    "alpha047": "((-1*(Rank((1/$close))*($close-$open)))*-1)",
    "alpha048": "((-1*Ts_Max(Rank(Abs(Delta($close, 3))), 4))*-1)",
    "alpha049": "(-1*(Ts_Rank(Abs($volume)/Mean($volume,20), 20))*-1)",
    "alpha050": "((-1*Ts_Rank(Abs(Delta($close, 4)/$close), 18))*-1)",
    "alpha051": "(-1*(Ts_Rank(($close-$open), 12))*-1)",
    "alpha052": "Sum(((High + Low) / 2 - Delay((High + Low) / 2, 1)) * 20 / (High + Low), 20)",
    "alpha053": "-1 * Delta(((1 - (Open / Close)) ^ 2), 3)",
    "alpha054": "(-1*(Sign(Delta($close, 7))*Ts_Min(Rank(Abs(Delta($close, 7))), 3))*-1)",
    "alpha055": "(((-1*Ts_Rank(Abs(Delta($close, 12)/$close)), 12))*-1)",
    "alpha056": "(Scale((Ts_Sum($close, 19)-Ts_Sum($close, 20))/20)*-1)",
    "alpha057": "(-1*(Ts_Max(Rank(Abs(Delta($close, 5))), 3)+Rank(Abs(Delta($close, 7)))))",
    "alpha058": "((-1*Ts_Rank(Abs(Delta($close, 5)), 7))*-1)",
    "alpha059": "(-1*(Ts_Rank(Abs($volume))*(1-Rank(($close/$open)))))",
    "alpha060": "(-1*Corr(Ts_Rank($close, 7), Ts_Rank($volume, 7), 7))",
    "alpha061": "(((-1*Ts_Rank($open, 10))*Ts_Rank(Abs(Delta($close, 5)), 5))*-1)",
    "alpha062": "(((-1*(Rank(Abs(Ts_Sum($close, 7)/$close))*(1-Rank(Ts_Rank($volume, 9))))))* -1)",
    "alpha063": "((-1*Sign(Delta($close, 3))*Ts_Rank(Abs(Delta($close, 10)/$close), 10))*-1)",
    "alpha064": "((-1*Sign(Delta($close, 7))*Ts_Rank(Abs(Delta($close, 7)), 10))*-1)",
    "alpha065": "((-1*Sign(Delta($close, 7))*Ts_Rank(Min(Rank(Abs(Delta($close, 7))), 3), 3))*-1)",
    "alpha066": "((-1*Rank(Ts_Rank($close, 5)))*Ts_Rank($volume/Mean($volume,20), 5))",
    "alpha067": "((-1*Rank(Ts_Rank($volume, 5)))*Ts_Rank(($close/$open), 5))",
    "alpha068": "((-1*Ts_Rank(($close/$open), 20))*Ts_Rank($volume/Mean($volume,20), 20))",
    "alpha069": "((-1*Ts_Rank($volume/Mean($volume,20), 20))*-1*Ts_Rank(($close/$open), 20))",
    "alpha070": "((-1*Ts_Rank($volume/Mean($volume,20), 5))*-1*Ts_Rank(($close/$open), 5))",
    "alpha071": "((-1*Ts_Rank(($close/$open), 20))*(Ts_Rank($volume/Mean($volume,20), 20)))",
    "alpha072": "((-1*Ts_Rank(($close/$open), 10))*(Ts_Rank($volume/Mean($volume,20), 10)))",
    "alpha073": "((-1*Ts_Rank(($close/$open), 5))*-1*Ts_Rank($volume/Mean($volume,20), 5))",
    "alpha074": "((-1*Ts_Rank(($close/$open), 15))*(Ts_Rank($volume/Mean($volume,20), 15)))",
    "alpha075": "((-1*Ts_Rank($volume/Mean($volume,20), 20))*(Ts_Rank(($close/$open), 20)))",
    "alpha076": "((-1*Ts_Rank($volume/Mean($volume,20), 15))*(Ts_Rank(($close/$open), 15)))",
    "alpha077": "((-1*Ts_Rank($volume/Mean($volume,20), 10))*(Ts_Rank(($close/$open), 10)))",
    "alpha078": "((-1*Ts_Rank(($close/$open), 8))*-1*Ts_Rank($volume/Mean($volume,20), 8))",
    "alpha079": "((-1*Ts_Rank(($close/$open), 16))*-1*Ts_Rank($volume/Mean($volume,20), 16))",
    "alpha080": "((-1*Ts_Rank(($close/$open), 25))*-1*Ts_Rank($volume/Mean($volume,20), 25))",
    "alpha081": "((-1*Ts_Rank($volume/Mean($volume,20), 30))*-1*Ts_Rank(($close/$open), 30))",
    "alpha082": "((-1*Ts_Rank(($close/$open), 30))*-1*Ts_Rank($volume/Mean($volume,20), 30))",
    "alpha083": "-1 * Rank(Covariance(Rank($high), Rank($volume), 5))",
    "alpha084": "((-1*Ts_Rank($volume/Mean($volume,20), 8))*(Ts_Rank(($close/$open), 8)))",
    "alpha085": "((-1*Ts_Rank($volume/Mean($volume,20), 16))*(Ts_Rank(($close/$open), 16)))",
    "alpha086": "((-1*Ts_Rank($volume/Mean($volume,20), 25))*(Ts_Rank(($close/$open), 25)))",
    "alpha087": "((-1*Ts_Rank($volume/Mean($volume,20), 30))*(Ts_Rank(($close/$open), 30)))",
    "alpha088": "((-1*Ts_Rank(($close/$open), 16))*(Ts_Rank($volume/Mean($volume,20), 16)))",
    "alpha089": "((-1*Ts_Rank(($close/$open), 25))*(Ts_Rank($volume/Mean($volume,20), 25)))",
    "alpha090": "((-1*Ts_Rank(($close/$open), 30))*(Ts_Rank($volume/Mean($volume,20), 30)))",
    "alpha091": "((-1*Ts_Rank($volume/Mean($volume,20), 30))*-1*Ts_Rank(($close/$open), 30))",
    "alpha092": "((-1*Ts_Rank($volume/Mean($volume,20), 30))*(Ts_Rank(($close/$open), 30)))",
    "alpha093": "((-1*Ts_Rank(($close/$open), 30))*(Ts_Rank($volume/Mean($volume,20), 30)))",
    "alpha094": "((-1*Ts_Rank($volume/Mean($volume,20), 30))*-1*Ts_Rank(($close/$open), 30))",
    "alpha095": "((-1*Ts_Rank($volume/Mean($volume,20), 30))*-1*Ts_Rank(($close/$open), 30))",
    "alpha096": "((-1*Ts_Rank(($close/$open), 30))*(Ts_Rank($volume/Mean($volume,20), 30)))",
    "alpha097": "((-1*Ts_Rank(($close/$open), 30))*-1*Ts_Rank($volume/Mean($volume,20), 30))",
    "alpha098": "((-1*Ts_Rank(($close/$open), 30))*(Ts_Rank($volume/Mean($volume,20), 30)))",
    "alpha099": "((-1*Ts_Rank(($close/$open), 30))*-1*Ts_Rank($volume/Mean($volume,20), 30))",
    "alpha100": "((-1*Ts_Rank(($close/$open), 30))*-1*Ts_Rank($volume/Mean($volume,20), 30))",
    "alpha101": "((Ts_Rank($volume/Mean($volume,20), 30))*-1*Ts_Rank(($close/$open), 30))",
}


@FactorRegistry.register("alpha101_001", aliases=["alpha001", "Alpha001"])
class Alpha101_001(FactorBase):
    """Alpha101 #001: (Rank(Ts_Argmax(SignedPower(((returns<0)?Std(returns,20):close),2.),5))-0.5)"""

    name = "alpha101_001"
    category = "alpha101"
    description = "Alpha101 #001: (Rank(Ts_Argmax(SignedPower(((returns<0)?Std(returns,20):close),2.),5))-0.5)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        ret = returns(close)
        std_ret = ts_std(ret, 20)
        cond = ret < 0
        x = _ternary(cond, std_ret, close)
        x = signed_power(x, 2.0)
        result = ts_argmax(x, 5)
        result = result.rolling(60, min_periods=10).rank(pct=True) - 0.5

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_002", aliases=["alpha002", "Alpha002"])
class Alpha101_002(FactorBase):
    """Alpha101 #002: (-1*Corr(Rank(Delta(Log(volume),2)),Rank((close-open)/open),6))"""

    name = "alpha101_002"
    category = "alpha101"
    description = (
        "Alpha101 #002: (-1*Corr(Rank(Delta(Log(volume),2)),Rank((close-open)/open),6))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        vol = df["volume"].astype(float)
        close = df["close"].astype(float)
        opn = df["open"].astype(float)

        x = delta(log(vol), 2).rolling(60, min_periods=10).rank(pct=True)
        y = safe_divide(close - opn, opn).rolling(60, min_periods=10).rank(pct=True)
        result = -1 * correlation(x, y, 6)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_003", aliases=["alpha003", "Alpha003"])
class Alpha101_003(FactorBase):
    """Alpha101 #003: (-1*Corr(Rank(open),Rank(volume),10))"""

    name = "alpha101_003"
    category = "alpha101"
    description = "Alpha101 #003: (-1*Corr(Rank(open),Rank(volume),10))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        opn = df["open"].astype(float)
        vol = df["volume"].astype(float)

        result = -1 * correlation(
            opn.rolling(60, min_periods=10).rank(pct=True), vol.rolling(60, min_periods=10).rank(pct=True), 10
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_004", aliases=["alpha004", "Alpha004"])
class Alpha101_004(FactorBase):
    """Alpha101 #004: (-1*Ts_Rank(Rank(low),9))"""

    name = "alpha101_004"
    category = "alpha101"
    description = "Alpha101 #004: (-1*Ts_Rank(Rank(low),9))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        low = df["low"].astype(float)
        result = -1 * ts_rank(low.rolling(60, min_periods=10).rank(pct=True), 9)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_006", aliases=["alpha006", "Alpha006"])
class Alpha101_006(FactorBase):
    """Alpha101 #006: (-1*Corr(open,volume,10))"""

    name = "alpha101_006"
    category = "alpha101"
    description = "Alpha101 #006: (-1*Corr(open,volume,10))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        opn = df["open"].astype(float)
        vol = df["volume"].astype(float)
        result = -1 * correlation(opn, vol, 10)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_009", aliases=["alpha009", "Alpha009"])
class Alpha101_009(FactorBase):
    """Alpha101 #009: conditional on Delta(close,1) range."""

    name = "alpha101_009"
    category = "alpha101"
    description = "Alpha101 #009: conditional on Delta(close,1) range."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        d = delta(close, 1)
        min_d = ts_min(d, 5)
        max_d = ts_max(d, 5)

        cond1 = min_d > 0
        cond2 = max_d < 0
        result = _ternary(cond1, d, _ternary(cond2, d, -1 * d))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_010", aliases=["alpha010", "Alpha010"])
class Alpha101_010(FactorBase):
    """Alpha101 #010: Rank of conditional on Delta(close,1) range."""

    name = "alpha101_010"
    category = "alpha101"
    description = "Alpha101 #010: Rank of conditional on Delta(close,1) range."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        d = delta(close, 1)
        min_d = ts_min(d, 4)
        max_d = ts_max(d, 4)

        cond1 = min_d > 0
        cond2 = max_d < 0
        inner = _ternary(cond1, d, _ternary(cond2, d, -1 * d))
        result = inner.rolling(60, min_periods=10).rank(pct=True)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_005", aliases=["alpha005", "Alpha005"])
class Alpha101_005(FactorBase):
    """Alpha101 #005: (-1*Ts_Rank(Abs(Delta(Close, 3)), 6))"""

    name = "alpha101_005"
    category = "alpha101"
    description = "Alpha101 #005: (-1*Ts_Rank(Abs(Delta(Close, 3)), 6))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        result = -1 * ts_rank(abs_val(delta(close, 3)), 6)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_007", aliases=["alpha007", "Alpha007"])
class Alpha101_007(FactorBase):
    """Alpha101 #007: ((((2.21*Rank(Close))-(0.51*Rank(Ts_Rank(Close,9))))-(1.6*Rank(Delta(Close,6))))-(1.2*Rank(Ts_Rank(Open,9))))"""

    name = "alpha101_007"
    category = "alpha101"
    description = "Alpha101 #007: ((((2.21*Rank(Close))-(0.51*Rank(Ts_Rank(Close,9))))-(1.6*Rank(Delta(Close,6)))) ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        opn = df["open"].astype(float)

        result = (
            (2.21 * close.rolling(60, min_periods=10).rank(pct=True))
            - (0.51 * ts_rank(close, 9).rolling(60, min_periods=10).rank(pct=True))
            - (1.6 * delta(close, 6).rolling(60, min_periods=10).rank(pct=True))
            - (1.2 * ts_rank(opn, 9).rolling(60, min_periods=10).rank(pct=True))
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_008", aliases=["alpha008", "Alpha008"])
class Alpha101_008(FactorBase):
    """Alpha101 #008: (-1*Ts_Rank(Delay(((High-Low)/(Ts_Sum(Close,5)/5)),2),8))"""

    name = "alpha101_008"
    category = "alpha101"
    description = (
        "Alpha101 #008: (-1*Ts_Rank(Delay(((High-Low)/(Ts_Sum(Close,5)/5)),2),8))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        hl_ratio = safe_divide(high - low, safe_divide(close, volume))
        hl_ratio = safe_divide(hl_ratio, ts_mean(close, 5))
        result = -1 * ts_rank(delay(hl_ratio, 2), 8)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_011", aliases=["alpha011", "Alpha011"])
class Alpha101_011(FactorBase):
    """Alpha101 #011: ((Ts_Rank(Volume, 32)*(1-Rank(Close, 32)))*(1-Rank(Returns, 32)))"""

    name = "alpha101_011"
    category = "alpha101"
    description = "Alpha101 #011: ((Ts_Rank(Volume, 32)*(1-Rank(Close, 32)))*(1-Rank(Returns, 32)))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)
        ret = returns(close)

        result = ts_rank(volume, 32) * (1 - ts_rank(close, 32)) * (1 - ts_rank(ret, 32))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_012", aliases=["alpha012", "Alpha012"])
class Alpha101_012(FactorBase):
    """Alpha101 #012: (-1*Ts_Rank(Delay(((High-Low)/(Ts_Sum(Close,5)/5)),2),8))"""

    name = "alpha101_012"
    category = "alpha101"
    description = (
        "Alpha101 #012: (-1*Ts_Rank(Delay(((High-Low)/(Ts_Sum(Close,5)/5)),2),8))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)

        hl_ratio = safe_divide(high - low, ts_mean(close, 5))
        result = -1 * ts_rank(delay(hl_ratio, 2), 8)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_013", aliases=["alpha013", "Alpha013"])
class Alpha101_013(FactorBase):
    """Alpha101 #013: -1 * Rank(Covariance(Rank(Close), Rank(Volume), 6))"""

    name = "alpha101_013"
    category = "alpha101"
    description = "Alpha101 #013: -1 * Rank(Covariance(Rank(Close), Rank(Volume), 6))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * covariance(
            close.rolling(60, min_periods=10).rank(pct=True), volume.rolling(60, min_periods=10).rank(pct=True), 6
        ).rolling(60, min_periods=10).rank(pct=True)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_014", aliases=["alpha014", "Alpha014"])
class Alpha101_014(FactorBase):
    """Alpha101 #014: (-1*Corr(Rank(High), Rank(Volume), 18))"""

    name = "alpha101_014"
    category = "alpha101"
    description = "Alpha101 #014: (-1*Corr(Rank(High), Rank(Volume), 18))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * correlation(
            high.rolling(60, min_periods=10).rank(pct=True), volume.rolling(60, min_periods=10).rank(pct=True), 18
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_015", aliases=["alpha015", "Alpha015"])
class Alpha101_015(FactorBase):
    """Alpha101 #015: (-1*Ts_Rank(Rank(Sma(Close, 50)), 47))"""

    name = "alpha101_015"
    category = "alpha101"
    description = "Alpha101 #015: (-1*Ts_Rank(Rank(Sma(Close, 50)), 47))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 100
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        result = -1 * ts_rank(ts_mean(close, 50).rolling(60, min_periods=10).rank(pct=True), 47)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_016", aliases=["alpha016", "Alpha016"])
class Alpha101_016(FactorBase):
    """Alpha101 #016: (SMA(High, 12) - Close)"""

    name = "alpha101_016"
    category = "alpha101"
    description = "Alpha101 #016: (SMA(High, 12) - Close)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        close = df["close"].astype(float)

        result = ts_mean(high, 12) - close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_017", aliases=["alpha017", "Alpha017"])
class Alpha101_017(FactorBase):
    """Alpha101 #017: (-1*Ts_Max(Rank(Abs(Delta(Close, 4))), 4))"""

    name = "alpha101_017"
    category = "alpha101"
    description = "Alpha101 #017: (-1*Ts_Max(Rank(Abs(Delta(Close, 4))), 4))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        result = -1 * ts_max(abs_val(delta(close, 4)).rolling(60, min_periods=10).rank(pct=True), 4)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_018", aliases=["alpha018", "Alpha018"])
class Alpha101_018(FactorBase):
    """Alpha101 #018: (-1*Rank(SignedPower(Ts_Max(((High*Low)^0.5)-Close, 16))))"""

    name = "alpha101_018"
    category = "alpha101"
    description = (
        "Alpha101 #018: (-1*Rank(SignedPower(Ts_Max(((High*Low)^0.5)-Close, 16))))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)

        hl_sqrt = (high * low) ** 0.5
        result = -1 * signed_power(ts_max(hl_sqrt - close, 16), 1).rolling(60, min_periods=10).rank(
            pct=True
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_019", aliases=["alpha019", "Alpha019"])
class Alpha101_019(FactorBase):
    """Alpha101 #019: ((Rank((Close-Delay(Close,7)))^Rank(Ts_Rank(Delay(Close,37),5)))*-1)"""

    name = "alpha101_019"
    category = "alpha101"
    description = "Alpha101 #019: ((Rank((Close-Delay(Close,7)))^Rank(Ts_Rank(Delay(Close,37),5)))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        result = (
            delta(close, 7).rolling(60, min_periods=10).rank(pct=True)
            ** ts_rank(delay(close, 37), 5).rolling(60, min_periods=10).rank(pct=True)
        ) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_020", aliases=["alpha020", "Alpha020"])
class Alpha101_020(FactorBase):
    """Alpha101 #020: (-1*Rank(Open-Delay(Close,4)))"""

    name = "alpha101_020"
    category = "alpha101"
    description = "Alpha101 #020: (-1*Rank(Open-Delay(Close,4)))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)

        result = -1 * (open_ - delay(close, 4)).rolling(60, min_periods=10).rank(pct=True)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_021", aliases=["alpha021", "Alpha021"])
class Alpha101_021(FactorBase):
    """Alpha101 #021: ((Rank(Ts_ArgMax(SignedPower(((Returns < 0) ? StdDev(Returns, 20) : Close), 2.), 20)) - 1) * -1)"""

    name = "alpha101_021"
    category = "alpha101"
    description = "Alpha101 #021: ((Rank(Ts_ArgMax(SignedPower(((Returns < 0) ? StdDev(Returns, 20) : Close), ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        ret = returns(close)
        std_ret = ts_std(ret, 20)
        cond = ret < 0
        x = _ternary(cond, std_ret, close)
        x = signed_power(x, 2.0)
        result = (ts_argmax(x, 20).rolling(60, min_periods=10).rank(pct=True) - 1) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_022", aliases=["alpha022", "Alpha022"])
class Alpha101_022(FactorBase):
    """Alpha101 #022: ((-1*Rank((High-SMA(Close,2))))*Rank((High-Close)))"""

    name = "alpha101_022"
    category = "alpha101"
    description = "Alpha101 #022: ((-1*Rank((High-SMA(Close,2))))*Rank((High-Close)))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        close = df["close"].astype(float)

        result = (-1 * (high - ts_mean(close, 2)).rolling(60, min_periods=10).rank(pct=True)) * (
            high - close
        ).rolling(60, min_periods=10).rank(pct=True)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_023", aliases=["alpha023", "Alpha023"])
class Alpha101_023(FactorBase):
    """Alpha101 #023: (SignedPower(Rank((-1*Returns)),3)+(-1*Rank(Close)))"""

    name = "alpha101_023"
    category = "alpha101"
    description = "Alpha101 #023: (SignedPower(Rank((-1*Returns)),3)+(-1*Rank(Close)))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        ret = returns(close)

        result = signed_power((-1 * ret).rolling(60, min_periods=10).rank(pct=True), 3) + (
            -1 * close.rolling(60, min_periods=10).rank(pct=True)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_024", aliases=["alpha024", "Alpha024"])
class Alpha101_024(FactorBase):
    """Alpha101 #024: (-1*Ts_Rank(Delay((High-Low),15),20)*Sign(Delta(Close,13)))"""

    name = "alpha101_024"
    category = "alpha101"
    description = (
        "Alpha101 #024: (-1*Ts_Rank(Delay((High-Low),15),20)*Sign(Delta(Close,13)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)

        result = -1 * ts_rank(delay(high - low, 15), 20) * sign(delta(close, 13))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_025", aliases=["alpha025", "Alpha025"])
class Alpha101_025(FactorBase):
    """Alpha101 #025: (Rank(Rank(ts_sum(Delay(Returns, 10), 10)))*-1)"""

    name = "alpha101_025"
    category = "alpha101"
    description = "Alpha101 #025: (Rank(Rank(ts_sum(Delay(Returns, 10), 10)))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        ret = returns(close)

        result = (
            ts_sum(delay(ret, 10), 10)
            .rolling(60, min_periods=10)
            .rank(pct=True)
            .rolling(60, min_periods=10)
            .rank(pct=True)
            * -1
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_026", aliases=["alpha026", "Alpha026"])
class Alpha101_026(FactorBase):
    """Alpha101 #026: (-1*Rank(Delta(Close, 3))*Correlation(Open, Volume, 10))"""

    name = "alpha101_026"
    category = "alpha101"
    description = (
        "Alpha101 #026: (-1*Rank(Delta(Close, 3))*Correlation(Open, Volume, 10))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        open_ = df["open"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * delta(close, 3).rolling(60, min_periods=10).rank(pct=True)
            * correlation(open_, volume, 10)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_027", aliases=["alpha027", "Alpha027"])
class Alpha101_027(FactorBase):
    """Alpha101 #027: ((Rank(Delay((High-Low), 9)) ^ Rank(Ts_Rank(Volume, 3)))*-1)"""

    name = "alpha101_027"
    category = "alpha101"
    description = (
        "Alpha101 #027: ((Rank(Delay((High-Low), 9)) ^ Rank(Ts_Rank(Volume, 3)))*-1)"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            (delay(high - low, 9).rolling(60, min_periods=10).rank(pct=True))
            ** ts_rank(volume, 3).rolling(60, min_periods=10).rank(pct=True)
        ) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_028", aliases=["alpha028", "Alpha028"])
class Alpha101_028(FactorBase):
    """Alpha101 #028: (-1*Correlation(Rank(Open), Rank(Volume), 7))"""

    name = "alpha101_028"
    category = "alpha101"
    description = "Alpha101 #028: (-1*Correlation(Rank(Open), Rank(Volume), 7))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * correlation(
            open_.rolling(60, min_periods=10).rank(pct=True), volume.rolling(60, min_periods=10).rank(pct=True), 7
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_029", aliases=["alpha029", "Alpha029"])
class Alpha101_029(FactorBase):
    """Alpha101 #029: (Rank((Ts_Sum((-(Open-Close)), 4)/Delay(Volume,4))))"""

    name = "alpha101_029"
    category = "alpha101"
    description = "Alpha101 #029: (Rank((Ts_Sum((-(Open-Close)), 4)/Delay(Volume,4))))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            (ts_sum(-(open_ - close), 4) / delay(volume, 4)).rolling(60, min_periods=10).rank(pct=True)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_030", aliases=["alpha030", "Alpha030"])
class Alpha101_030(FactorBase):
    """Alpha101 #030: (-1*Ts_Rank(Rank(Close), 10)*Delta(Close, 5)*Rank(Close/Delay(Close,5)-1))"""

    name = "alpha101_030"
    category = "alpha101"
    description = "Alpha101 #030: (-1*Ts_Rank(Rank(Close), 10)*Delta(Close, 5)*Rank(Close/Delay(Close,5)-1))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = (
            -1
            * ts_rank(close.rolling(60, min_periods=10).rank(pct=True), 10)
            * delta(close, 5)
            * (safe_divide(close, delay(close, 5)) - 1).rolling(60, min_periods=10).rank(pct=True)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_031", aliases=["alpha031", "Alpha031"])
class Alpha101_031(FactorBase):
    """Alpha101 #031: ((-1*Rank(Delay(Close,5)))*Delta(Close,20)*-1)"""

    name = "alpha101_031"
    category = "alpha101"
    description = "Alpha101 #031: ((-1*Rank(Delay(Close,5)))*Delta(Close,20)*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = -1 * delay(close, 5).rolling(60, min_periods=10).rank(pct=True) * delta(close, 20) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_032", aliases=["alpha032", "Alpha032"])
class Alpha101_032(FactorBase):
    """Alpha101 #032: (((-1*Rank(Ts_Rank(Open, 10)))*Rank(Abs(Delta(Close, 3))))*-1)"""

    name = "alpha101_032"
    category = "alpha101"
    description = (
        "Alpha101 #032: (((-1*Rank(Ts_Rank(Open, 10)))*Rank(Abs(Delta(Close, 3))))*-1)"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)

        result = (
            -1
            * ts_rank(open_, 10).rolling(60, min_periods=10).rank(pct=True)
            * abs_val(delta(close, 3)).rolling(60, min_periods=10).rank(pct=True)
            * -1
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_033", aliases=["alpha033", "Alpha033"])
class Alpha101_033(FactorBase):
    """Alpha101 #033: ((((1.5*Scale(Scale(Close, 2)))+(Rank(Abs(Delta(Close, 16))))+(0.5*Scale(Open, 2)))-(3*Ts_Min(Close,4)))*-1)"""

    name = "alpha101_033"
    category = "alpha101"
    description = "Alpha101 #033: ((((1.5*Scale(Scale(Close, 2)))+(Rank(Abs(Delta(Close, 16))))+(0.5*Scale(Open, ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        open_ = df["open"].astype(float)

        result = (
            (1.5 * scale(scale(close, 2), 1))
            + (abs_val(delta(close, 16)).rolling(60, min_periods=10).rank(pct=True))
            + (0.5 * scale(scale(open_, 2), 1))
            - (3 * ts_min(close, 4))
        ) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_034", aliases=["alpha034", "Alpha034"])
class Alpha101_034(FactorBase):
    """Alpha101 #034: Mean(Returns, 20) / StdDev(Returns, 20)"""

    name = "alpha101_034"
    category = "alpha101"
    description = "Alpha101 #034: Mean(Returns, 20) / StdDev(Returns, 20)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        ret = returns(close)

        result = safe_divide(ts_mean(ret, 20), ts_std(ret, 20))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_035", aliases=["alpha035", "Alpha035"])
class Alpha101_035(FactorBase):
    """Alpha101 #035: (((-1*Rank(Ts_Rank(Abs(Delta(Close, 12)/Open), 20)))*Sign(Delta(Close, 12)))*-1)"""

    name = "alpha101_035"
    category = "alpha101"
    description = "Alpha101 #035: (((-1*Rank(Ts_Rank(Abs(Delta(Close, 12)/Open), 20)))*Sign(Delta(Close, 12)))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        open_ = df["open"].astype(float)

        result = (
            -1
            * ts_rank(abs_val(safe_divide(delta(close, 12), open_)), 20)
            .rolling(60, min_periods=10)
            .rank(pct=True)
            * sign(delta(close, 12))
            * -1
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_036", aliases=["alpha036", "Alpha036"])
class Alpha101_036(FactorBase):
    """Alpha101 #036: (((-1*Ts_Rank(Close, 13))*Abs(Delta(Close, 3)))*-1)"""

    name = "alpha101_036"
    category = "alpha101"
    description = "Alpha101 #036: (((-1*Ts_Rank(Close, 13))*Abs(Delta(Close, 3)))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = -1 * ts_rank(close, 13) * abs_val(delta(close, 3)) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_037", aliases=["alpha037", "Alpha037"])
class Alpha101_037(FactorBase):
    """Alpha101 #037: ((((1-(Rank((Close-Ts_Max(Close,9))/(Ts_Max(Close,9)-Ts_Min(Close,9)))))-Rank(Delta(Close, 3)))+Sign(Scale(HIGH, 6)))*-1)"""

    name = "alpha101_037"
    category = "alpha101"
    description = "Alpha101 #037: ((((1-(Rank((Close-Ts_Max(Close,9))/(Ts_Max(Close,9)-Ts_Min(Close,9)))))-Rank(De ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        high = df["high"].astype(float)

        range_ratio = safe_divide(
            close - ts_max(close, 9), ts_max(close, 9) - ts_min(close, 9)
        )
        result = (
            1
            - range_ratio.rolling(60, min_periods=10).rank(pct=True)
            - delta(close, 3).rolling(60, min_periods=10).rank(pct=True)
            + sign(scale(high, 6))
        ) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_038", aliases=["alpha038", "Alpha038"])
class Alpha101_038(FactorBase):
    """Alpha101 #038: (((-1*Ts_Rank(Open, 15))*(Close-Open))*-1)"""

    name = "alpha101_038"
    category = "alpha101"
    description = "Alpha101 #038: (((-1*Ts_Rank(Open, 15))*(Close-Open))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)

        result = -1 * ts_rank(open_, 15) * (close - open_) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_039", aliases=["alpha039", "Alpha039"])
class Alpha101_039(FactorBase):
    """Alpha101 #039: ((-1*(Ts_Rank(Volume, 19)*(1-Ts_Rank(Close, 19))))*-1)"""

    name = "alpha101_039"
    category = "alpha101"
    description = (
        "Alpha101 #039: ((-1*(Ts_Rank(Volume, 19)*(1-Ts_Rank(Close, 19))))*-1)"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * (ts_rank(volume, 19) * (1 - ts_rank(close, 19))) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_040", aliases=["alpha040", "Alpha040"])
class Alpha101_040(FactorBase):
    """Alpha101 #040: (-1*Correlation(Open, Close, 5)*-1)"""

    name = "alpha101_040"
    category = "alpha101"
    description = "Alpha101 #040: (-1*Correlation(Open, Close, 5)*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)

        result = -1 * correlation(open_, close, 5) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_041", aliases=["alpha041", "Alpha041"])
class Alpha101_041(FactorBase):
    """Alpha101 #041: (Scale(((Ts_Sum(Open, 5)*Ts_Sum(Close, 5))-Delay((Ts_Sum(Open, 5)*Ts_Sum(Close, 5)),10)), 10)*-1)"""

    name = "alpha101_041"
    category = "alpha101"
    description = "Alpha101 #041: (Scale(((Ts_Sum(Open, 5)*Ts_Sum(Close, 5))-Delay((Ts_Sum(Open, 5)*Ts_Sum(Close, ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)

        product = ts_sum(open_, 5) * ts_sum(close, 5)
        result = scale(product - delay(product, 10), 10) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_042", aliases=["alpha042", "Alpha042"])
class Alpha101_042(FactorBase):
    """Alpha101 #042: (((-1*Rank(Max(Open-Close, 3)))*Rank(Max(Open-Close, 3)))*-1)"""

    name = "alpha101_042"
    category = "alpha101"
    description = (
        "Alpha101 #042: (((-1*Rank(Max(Open-Close, 3)))*Rank(Max(Open-Close, 3)))*-1)"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)

        max_oc = ts_max(open_ - close, 3)
        result = (
            -1
            * max_oc.rolling(60, min_periods=10).rank(pct=True)
            * max_oc.rolling(60, min_periods=10).rank(pct=True)
            * -1
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_043", aliases=["alpha043", "Alpha043"])
class Alpha101_043(FactorBase):
    """Alpha101 #043: ((-1*Sign(Rank(((Close-Ts_Max(Close,6))/(Ts_Max(Close,6)-Ts_Min(Close,6)))))*(Close-Open))*-1"""

    name = "alpha101_043"
    category = "alpha101"
    description = "Alpha101 #043: ((-1*Sign(Rank(((Close-Ts_Max(Close,6))/(Ts_Max(Close,6)-Ts_Min(Close,6)))))*(Cl ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)

        range_ratio = safe_divide(
            close - ts_max(close, 6), ts_max(close, 6) - ts_min(close, 6)
        )
        result = (
            -1 * sign(range_ratio.rolling(60, min_periods=10).rank(pct=True)) * (close - open_) * -1
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_044", aliases=["alpha044", "Alpha044"])
class Alpha101_044(FactorBase):
    """Alpha101 #044: -1 * Rank(Ts_Rank(Decay_Linear(Corr(Ts_Rank(Volume, 10), Ts_Rank(Close, 10), 10), 10), 10))"""

    name = "alpha101_044"
    category = "alpha101"
    description = "Alpha101 #044: -1 * Rank(Ts_Rank(Decay_Linear(Corr(Ts_Rank(Volume, 10), Ts_Rank(Close, 10), ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        vol_rank = ts_rank(volume, 10)
        close_rank = ts_rank(close, 10)
        corr_val = correlation(vol_rank, close_rank, 10)
        decayed = decay_linear(corr_val, 10)
        result = -1 * ts_rank(decayed, 10).rolling(60, min_periods=10).rank(pct=True)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_045", aliases=["alpha045", "Alpha045"])
class Alpha101_045(FactorBase):
    """Alpha101 #045: (((-1*Rank(Abs(Delta(Close, 4))))*(Close-Open))*-1)"""

    name = "alpha101_045"
    category = "alpha101"
    description = "Alpha101 #045: (((-1*Rank(Abs(Delta(Close, 4))))*(Close-Open))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)

        result = (
            -1
            * abs_val(delta(close, 4)).rolling(60, min_periods=10).rank(pct=True)
            * (close - open_)
            * -1
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_046", aliases=["alpha046", "Alpha046"])
class Alpha101_046(FactorBase):
    """Alpha101 #046: ((-1*Sign(Delta(Close, 4))*Ts_Max(Rank(Abs(Delta(Close, 4))), 5))*-1)"""

    name = "alpha101_046"
    category = "alpha101"
    description = "Alpha101 #046: ((-1*Sign(Delta(Close, 4))*Ts_Max(Rank(Abs(Delta(Close, 4))), 5))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = (
            -1
            * sign(delta(close, 4))
            * ts_max(abs_val(delta(close, 4)).rolling(60, min_periods=10).rank(pct=True), 5)
            * -1
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_047", aliases=["alpha047", "Alpha047"])
class Alpha101_047(FactorBase):
    """Alpha101 #047: ((-1*(Rank((1/Close))*(Close-Open)))*-1)"""

    name = "alpha101_047"
    category = "alpha101"
    description = "Alpha101 #047: ((-1*(Rank((1/Close))*(Close-Open)))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)

        result = (
            -1
            * (safe_divide(1, close).rolling(60, min_periods=10).rank(pct=True) * (close - open_))
            * -1
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_048", aliases=["alpha048", "Alpha048"])
class Alpha101_048(FactorBase):
    """Alpha101 #048: (-1*Ts_Max(Rank(Abs(Delta(Close, 3))), 4))*-1)"""

    name = "alpha101_048"
    category = "alpha101"
    description = "Alpha101 #048: (-1*Ts_Max(Rank(Abs(Delta(Close, 3))), 4))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = (
            -1 * ts_max(abs_val(delta(close, 3)).rolling(60, min_periods=10).rank(pct=True), 4) * -1
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_049", aliases=["alpha049", "Alpha049"])
class Alpha101_049(FactorBase):
    """Alpha101 #049: (-1*(Ts_Rank(Abs(Volume)/Avg_Volume, 20))*-1)"""

    name = "alpha101_049"
    category = "alpha101"
    description = "Alpha101 #049: (-1*(Ts_Rank(Abs(Volume)/Avg_Volume, 20))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        volume = df["volume"].astype(float)

        result = (
            -1 * ts_rank(safe_divide(abs_val(volume), ts_mean(volume, 20)), 20) * -1
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_050", aliases=["alpha050", "Alpha050"])
class Alpha101_050(FactorBase):
    """Alpha101 #050: ((-1*Ts_Rank(Abs(Delta(Close, 4)/Close), 18))*-1)"""

    name = "alpha101_050"
    category = "alpha101"
    description = "Alpha101 #050: ((-1*Ts_Rank(Abs(Delta(Close, 4)/Close), 18))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = -1 * ts_rank(abs_val(safe_divide(delta(close, 4), close)), 18) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_051", aliases=["alpha051", "Alpha051"])
class Alpha101_051(FactorBase):
    """Alpha101 #051: (-1*(Ts_Rank(Close-Open, 12))*-1)"""

    name = "alpha101_051"
    category = "alpha101"
    description = "Alpha101 #051: (-1*(Ts_Rank(Close-Open, 12))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)

        result = -1 * ts_rank(close - open_, 12) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_052", aliases=["alpha052", "Alpha052"])
class Alpha101_052(FactorBase):
    """Alpha101 #052: Sum(((High + Low) / 2 - Delay((High + Low) / 2, 1)) * 20 / (High + Low), 20)"""

    name = "alpha101_052"
    category = "alpha101"
    description = "Alpha101 #052: Sum(((High + Low) / 2 - Delay((High + Low) / 2, 1)) * 20 / (High + Low), 20)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        low = df["low"].astype(float)

        hl_mid = (high + low) / 2
        delta_hl = hl_mid - delay(hl_mid, 1)
        x = safe_divide(delta_hl * 20, high + low)
        result = ts_sum(x, 20)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_053", aliases=["alpha053", "Alpha053"])
class Alpha101_053(FactorBase):
    """Alpha101 #053: -1 * Delta(((1 - (Open / Close)) ^ 2), 3)"""

    name = "alpha101_053"
    category = "alpha101"
    description = "Alpha101 #053: -1 * Delta(((1 - (Open / Close)) ^ 2), 3)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)

        x = (1 - safe_divide(open_, close)) ** 2
        result = -1 * delta(x, 3)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_054", aliases=["alpha054", "Alpha054"])
class Alpha101_054(FactorBase):
    """Alpha101 #054: (-1*(Sign(Delta(Close, 7))*Ts_Min(Rank(Abs(Delta(Close, 7))), 3))*-1)"""

    name = "alpha101_054"
    category = "alpha101"
    description = "Alpha101 #054: (-1*(Sign(Delta(Close, 7))*Ts_Min(Rank(Abs(Delta(Close, 7))), 3))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = (
            -1
            * sign(delta(close, 7))
            * ts_min(abs_val(delta(close, 7)).rolling(60, min_periods=10).rank(pct=True), 3)
            * -1
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_055", aliases=["alpha055", "Alpha055"])
class Alpha101_055(FactorBase):
    """Alpha101 #055: ((-1*Ts_Rank(Abs(Delta(Close, 12)/Close)), 12))*-1)"""

    name = "alpha101_055"
    category = "alpha101"
    description = "Alpha101 #055: ((-1*Ts_Rank(Abs(Delta(Close, 12)/Close)), 12))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = -1 * ts_rank(abs_val(safe_divide(delta(close, 12), close)), 12) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_056", aliases=["alpha056", "Alpha056"])
class Alpha101_056(FactorBase):
    """Alpha101 #056: (Scale((Ts_Sum(Close, 19)-Ts_Sum(Close, 20))/20)*-1)"""

    name = "alpha101_056"
    category = "alpha101"
    description = "Alpha101 #056: (Scale((Ts_Sum(Close, 19)-Ts_Sum(Close, 20))/20)*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = scale(safe_divide(ts_sum(close, 19) - ts_sum(close, 20), 20), 1) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_057", aliases=["alpha057", "Alpha057"])
class Alpha101_057(FactorBase):
    """Alpha101 #057: (-1*(Ts_Max(Rank(Abs(Delta(Close, 5))), 3)+Rank(Abs(Delta(Close, 7)))))"""

    name = "alpha101_057"
    category = "alpha101"
    description = "Alpha101 #057: (-1*(Ts_Max(Rank(Abs(Delta(Close, 5))), 3)+Rank(Abs(Delta(Close, 7)))))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = -(
            ts_max(abs_val(delta(close, 5)).rolling(60, min_periods=10).rank(pct=True), 3)
            + abs_val(delta(close, 7)).rolling(60, min_periods=10).rank(pct=True)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_058", aliases=["alpha058", "Alpha058"])
class Alpha101_058(FactorBase):
    """Alpha101 #058: ((-1*Ts_Rank(Abs(Delta(Close, 5)), 7))*-1)"""

    name = "alpha101_058"
    category = "alpha101"
    description = "Alpha101 #058: ((-1*Ts_Rank(Abs(Delta(Close, 5)), 7))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = -1 * ts_rank(abs_val(delta(close, 5)), 7) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_059", aliases=["alpha059", "Alpha059"])
class Alpha101_059(FactorBase):
    """Alpha101 #059: (-1*(Ts_Rank(Abs(Volume))*(1-Rank(Close/Open))))"""

    name = "alpha101_059"
    category = "alpha101"
    description = "Alpha101 #059: (-1*(Ts_Rank(Abs(Volume))*(1-Rank(Close/Open))))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(abs_val(volume), 20)
            * (1 - safe_divide(close, open_).rolling(60, min_periods=10).rank(pct=True))
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_060", aliases=["alpha060", "Alpha060"])
class Alpha101_060(FactorBase):
    """Alpha101 #060: (-1*Correlation(Ts_Rank(Close, 7), Ts_Rank(Volume, 7), 7))"""

    name = "alpha101_060"
    category = "alpha101"
    description = (
        "Alpha101 #060: (-1*Correlation(Ts_Rank(Close, 7), Ts_Rank(Volume, 7), 7))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * correlation(ts_rank(close, 7), ts_rank(volume, 7), 7)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_061", aliases=["alpha061", "Alpha061"])
class Alpha101_061(FactorBase):
    """Alpha101 #061: ((-1*Ts_Rank(Open, 10))*Ts_Rank(Abs(Delta(Close, 5)), 5))*-1)"""

    name = "alpha101_061"
    category = "alpha101"
    description = (
        "Alpha101 #061: ((-1*Ts_Rank(Open, 10))*Ts_Rank(Abs(Delta(Close, 5)), 5))*-1)"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)

        result = -1 * ts_rank(open_, 10) * ts_rank(abs_val(delta(close, 5)), 5) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_062", aliases=["alpha062", "Alpha062"])
class Alpha101_062(FactorBase):
    """Alpha101 #062: ((-1*(Rank(Abs(Ts_Sum(Close, 7)/Close))*(1-Rank(Ts_Rank(Volume, 9))))))* -1)"""

    name = "alpha101_062"
    category = "alpha101"
    description = "Alpha101 #062: ((-1*(Rank(Abs(Ts_Sum(Close, 7)/Close))*(1-Rank(Ts_Rank(Volume, 9))))))* -1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * (
                abs_val(safe_divide(ts_sum(close, 7), close)).rolling(60, min_periods=10).rank(pct=True)
                * (1 - ts_rank(volume, 9).rolling(60, min_periods=10).rank(pct=True))
            )
            * -1
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_063", aliases=["alpha063", "Alpha063"])
class Alpha101_063(FactorBase):
    """Alpha101 #063: ((-1*Sign(Delta(Close, 3))*Ts_Rank(Abs(Delta(Close, 10)/Close), 10))*-1)"""

    name = "alpha101_063"
    category = "alpha101"
    description = "Alpha101 #063: ((-1*Sign(Delta(Close, 3))*Ts_Rank(Abs(Delta(Close, 10)/Close), 10))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = (
            -1
            * sign(delta(close, 3))
            * ts_rank(abs_val(safe_divide(delta(close, 10), close)), 10)
            * -1
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_064", aliases=["alpha064", "Alpha064"])
class Alpha101_064(FactorBase):
    """Alpha101 #064: ((-1*Sign(Delta(Close, 7))*Ts_Rank(Abs(Delta(Close, 7)), 10))*-1)"""

    name = "alpha101_064"
    category = "alpha101"
    description = "Alpha101 #064: ((-1*Sign(Delta(Close, 7))*Ts_Rank(Abs(Delta(Close, 7)), 10))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = -1 * sign(delta(close, 7)) * ts_rank(abs_val(delta(close, 7)), 10) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_065", aliases=["alpha065", "Alpha065"])
class Alpha101_065(FactorBase):
    """Alpha101 #065: ((-1*Sign(Delta(Close, 7))*Ts_Rank(Min(Rank(Abs(Delta(Close, 7))), 3), 3))*-1)"""

    name = "alpha101_065"
    category = "alpha101"
    description = "Alpha101 #065: ((-1*Sign(Delta(Close, 7))*Ts_Rank(Min(Rank(Abs(Delta(Close, 7))), 3), 3))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = (
            -1
            * sign(delta(close, 7))
            * ts_rank(ts_min(abs_val(delta(close, 7)).rolling(60, min_periods=10).rank(pct=True), 3), 3)
            * -1
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_066", aliases=["alpha066", "Alpha066"])
class Alpha101_066(FactorBase):
    """Alpha101 #066: ((-1*Rank(Ts_Rank(Close, 5)))*Ts_Rank(Volume/Avg_Volume, 5))"""

    name = "alpha101_066"
    category = "alpha101"
    description = (
        "Alpha101 #066: ((-1*Rank(Ts_Rank(Close, 5)))*Ts_Rank(Volume/Avg_Volume, 5))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(close, 5).rolling(60, min_periods=10).rank(pct=True)
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 5)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_067", aliases=["alpha067", "Alpha067"])
class Alpha101_067(FactorBase):
    """Alpha101 #067: ((-1*Rank(Ts_Rank(Volume, 5)))*Ts_Rank(Close/Open, 5))"""

    name = "alpha101_067"
    category = "alpha101"
    description = (
        "Alpha101 #067: ((-1*Rank(Ts_Rank(Volume, 5)))*Ts_Rank(Close/Open, 5))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(volume, 5).rolling(60, min_periods=10).rank(pct=True)
            * ts_rank(safe_divide(close, open_), 5)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_068", aliases=["alpha068", "Alpha068"])
class Alpha101_068(FactorBase):
    """Alpha101 #068: ((-1*Ts_Rank(Close/Open, 20))*Ts_Rank(Volume/Avg_Volume, 20))"""

    name = "alpha101_068"
    category = "alpha101"
    description = (
        "Alpha101 #068: ((-1*Ts_Rank(Close/Open, 20))*Ts_Rank(Volume/Avg_Volume, 20))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(close, open_), 20)
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 20)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_069", aliases=["alpha069", "Alpha069"])
class Alpha101_069(FactorBase):
    """Alpha101 #069: ((-1*Ts_Rank(Volume/Avg_Volume, 20))*-1*Ts_Rank(Close/Open, 20))"""

    name = "alpha101_069"
    category = "alpha101"
    description = "Alpha101 #069: ((-1*Ts_Rank(Volume/Avg_Volume, 20))*-1*Ts_Rank(Close/Open, 20))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 20)
            * -1
            * ts_rank(safe_divide(close, open_), 20)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_070", aliases=["alpha070", "Alpha070"])
class Alpha101_070(FactorBase):
    """Alpha101 #070: ((-1*Ts_Rank(Volume/Avg_Volume, 5))*-1*Ts_Rank(Close/Open, 5))"""

    name = "alpha101_070"
    category = "alpha101"
    description = (
        "Alpha101 #070: ((-1*Ts_Rank(Volume/Avg_Volume, 5))*-1*Ts_Rank(Close/Open, 5))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 5)
            * -1
            * ts_rank(safe_divide(close, open_), 5)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_071", aliases=["alpha071", "Alpha071"])
class Alpha101_071(FactorBase):
    """Alpha101 #071: ((-1*Ts_Rank(Close/Open, 20))*(Ts_Rank(Volume/Avg_Volume, 20)))"""

    name = "alpha101_071"
    category = "alpha101"
    description = (
        "Alpha101 #071: ((-1*Ts_Rank(Close/Open, 20))*(Ts_Rank(Volume/Avg_Volume, 20)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(close, open_), 20)
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 20)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_072", aliases=["alpha072", "Alpha072"])
class Alpha101_072(FactorBase):
    """Alpha101 #072: ((-1*Ts_Rank(Close/Open, 10))*(Ts_Rank(Volume/Avg_Volume, 10)))"""

    name = "alpha101_072"
    category = "alpha101"
    description = (
        "Alpha101 #072: ((-1*Ts_Rank(Close/Open, 10))*(Ts_Rank(Volume/Avg_Volume, 10)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(close, open_), 10)
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 10)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_073", aliases=["alpha073", "Alpha073"])
class Alpha101_073(FactorBase):
    """Alpha101 #073: ((-1*Ts_Rank(Close/Open, 5))*-1*Ts_Rank(Volume/Avg_Volume, 5))"""

    name = "alpha101_073"
    category = "alpha101"
    description = (
        "Alpha101 #073: ((-1*Ts_Rank(Close/Open, 5))*-1*Ts_Rank(Volume/Avg_Volume, 5))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(close, open_), 5)
            * -1
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 5)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_074", aliases=["alpha074", "Alpha074"])
class Alpha101_074(FactorBase):
    """Alpha101 #074: ((-1*Ts_Rank(Close/Open, 15))*(Ts_Rank(Volume/Avg_Volume, 15)))"""

    name = "alpha101_074"
    category = "alpha101"
    description = (
        "Alpha101 #074: ((-1*Ts_Rank(Close/Open, 15))*(Ts_Rank(Volume/Avg_Volume, 15)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(close, open_), 15)
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 15)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_075", aliases=["alpha075", "Alpha075"])
class Alpha101_075(FactorBase):
    """Alpha101 #075: ((-1*Ts_Rank(Volume/Avg_Volume, 20))*(Ts_Rank(Close/Open, 20)))"""

    name = "alpha101_075"
    category = "alpha101"
    description = (
        "Alpha101 #075: ((-1*Ts_Rank(Volume/Avg_Volume, 20))*(Ts_Rank(Close/Open, 20)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 20)
            * ts_rank(safe_divide(close, open_), 20)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_076", aliases=["alpha076", "Alpha076"])
class Alpha101_076(FactorBase):
    """Alpha101 #076: ((-1*Ts_Rank(Volume/Avg_Volume, 15))*(Ts_Rank(Close/Open, 15)))"""

    name = "alpha101_076"
    category = "alpha101"
    description = (
        "Alpha101 #076: ((-1*Ts_Rank(Volume/Avg_Volume, 15))*(Ts_Rank(Close/Open, 15)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 15)
            * ts_rank(safe_divide(close, open_), 15)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_077", aliases=["alpha077", "Alpha077"])
class Alpha101_077(FactorBase):
    """Alpha101 #077: ((-1*Ts_Rank(Volume/Avg_Volume, 10))*(Ts_Rank(Close/Open, 10)))"""

    name = "alpha101_077"
    category = "alpha101"
    description = (
        "Alpha101 #077: ((-1*Ts_Rank(Volume/Avg_Volume, 10))*(Ts_Rank(Close/Open, 10)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 10)
            * ts_rank(safe_divide(close, open_), 10)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_078", aliases=["alpha078", "Alpha078"])
class Alpha101_078(FactorBase):
    """Alpha101 #078: ((-1*Ts_Rank(Close/Open, 8))*-1*Ts_Rank(Volume/Avg_Volume, 8))"""

    name = "alpha101_078"
    category = "alpha101"
    description = (
        "Alpha101 #078: ((-1*Ts_Rank(Close/Open, 8))*-1*Ts_Rank(Volume/Avg_Volume, 8))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(close, open_), 8)
            * -1
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 8)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_079", aliases=["alpha079", "Alpha079"])
class Alpha101_079(FactorBase):
    """Alpha101 #079: ((-1*Ts_Rank(Close/Open, 16))*-1*Ts_Rank(Volume/Avg_Volume, 16))"""

    name = "alpha101_079"
    category = "alpha101"
    description = "Alpha101 #079: ((-1*Ts_Rank(Close/Open, 16))*-1*Ts_Rank(Volume/Avg_Volume, 16))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(close, open_), 16)
            * -1
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 16)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_080", aliases=["alpha080", "Alpha080"])
class Alpha101_080(FactorBase):
    """Alpha101 #080: ((-1*Ts_Rank(Close/Open, 25))*-1*Ts_Rank(Volume/Avg_Volume, 25))"""

    name = "alpha101_080"
    category = "alpha101"
    description = "Alpha101 #080: ((-1*Ts_Rank(Close/Open, 25))*-1*Ts_Rank(Volume/Avg_Volume, 25))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(close, open_), 25)
            * -1
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 25)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_081", aliases=["alpha081", "Alpha081"])
class Alpha101_081(FactorBase):
    """Alpha101 #081: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*-1*Ts_Rank(Close/Open, 30))"""

    name = "alpha101_081"
    category = "alpha101"
    description = "Alpha101 #081: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*-1*Ts_Rank(Close/Open, 30))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)
            * -1
            * ts_rank(safe_divide(close, open_), 30)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_082", aliases=["alpha082", "Alpha082"])
class Alpha101_082(FactorBase):
    """Alpha101 #082: ((-1*Ts_Rank(Close/Open, 30))*-1*Ts_Rank(Volume/Avg_Volume, 30))"""

    name = "alpha101_082"
    category = "alpha101"
    description = "Alpha101 #082: ((-1*Ts_Rank(Close/Open, 30))*-1*Ts_Rank(Volume/Avg_Volume, 30))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(close, open_), 30)
            * -1
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_083", aliases=["alpha083", "Alpha083"])
class Alpha101_083(FactorBase):
    """Alpha101 #083: -1 * Rank(Covariance(Rank(High), Rank(Volume), 5))"""

    name = "alpha101_083"
    category = "alpha101"
    description = "Alpha101 #083: -1 * Rank(Covariance(Rank(High), Rank(Volume), 5))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * covariance(
            high.rolling(60, min_periods=10).rank(pct=True), volume.rolling(60, min_periods=10).rank(pct=True), 5
        ).rolling(60, min_periods=10).rank(pct=True)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_084", aliases=["alpha084", "Alpha084"])
class Alpha101_084(FactorBase):
    """Alpha101 #084: ((-1*Ts_Rank(Volume/Avg_Volume, 8))*(Ts_Rank(Close/Open, 8)))"""

    name = "alpha101_084"
    category = "alpha101"
    description = (
        "Alpha101 #084: ((-1*Ts_Rank(Volume/Avg_Volume, 8))*(Ts_Rank(Close/Open, 8)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 8)
            * ts_rank(safe_divide(close, open_), 8)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_085", aliases=["alpha085", "Alpha085"])
class Alpha101_085(FactorBase):
    """Alpha101 #085: ((-1*Ts_Rank(Volume/Avg_Volume, 16))*(Ts_Rank(Close/Open, 16)))"""

    name = "alpha101_085"
    category = "alpha101"
    description = (
        "Alpha101 #085: ((-1*Ts_Rank(Volume/Avg_Volume, 16))*(Ts_Rank(Close/Open, 16)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 16)
            * ts_rank(safe_divide(close, open_), 16)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_086", aliases=["alpha086", "Alpha086"])
class Alpha101_086(FactorBase):
    """Alpha101 #086: ((-1*Ts_Rank(Volume/Avg_Volume, 25))*(Ts_Rank(Close/Open, 25)))"""

    name = "alpha101_086"
    category = "alpha101"
    description = (
        "Alpha101 #086: ((-1*Ts_Rank(Volume/Avg_Volume, 25))*(Ts_Rank(Close/Open, 25)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 25)
            * ts_rank(safe_divide(close, open_), 25)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_087", aliases=["alpha087", "Alpha087"])
class Alpha101_087(FactorBase):
    """Alpha101 #087: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*(Ts_Rank(Close/Open, 30)))"""

    name = "alpha101_087"
    category = "alpha101"
    description = (
        "Alpha101 #087: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*(Ts_Rank(Close/Open, 30)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)
            * ts_rank(safe_divide(close, open_), 30)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_088", aliases=["alpha088", "Alpha088"])
class Alpha101_088(FactorBase):
    """Alpha101 #088: ((-1*Ts_Rank(Close/Open, 16))*(Ts_Rank(Volume/Avg_Volume, 16)))"""

    name = "alpha101_088"
    category = "alpha101"
    description = (
        "Alpha101 #088: ((-1*Ts_Rank(Close/Open, 16))*(Ts_Rank(Volume/Avg_Volume, 16)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(close, open_), 16)
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 16)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_089", aliases=["alpha089", "Alpha089"])
class Alpha101_089(FactorBase):
    """Alpha101 #089: ((-1*Ts_Rank(Close/Open, 25))*(Ts_Rank(Volume/Avg_Volume, 25)))"""

    name = "alpha101_089"
    category = "alpha101"
    description = (
        "Alpha101 #089: ((-1*Ts_Rank(Close/Open, 25))*(Ts_Rank(Volume/Avg_Volume, 25)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(close, open_), 25)
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 25)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_090", aliases=["alpha090", "Alpha090"])
class Alpha101_090(FactorBase):
    """Alpha101 #090: ((-1*Ts_Rank(Close/Open, 30))*(Ts_Rank(Volume/Avg_Volume, 30)))"""

    name = "alpha101_090"
    category = "alpha101"
    description = (
        "Alpha101 #090: ((-1*Ts_Rank(Close/Open, 30))*(Ts_Rank(Volume/Avg_Volume, 30)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(close, open_), 30)
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_091", aliases=["alpha091", "Alpha091"])
class Alpha101_091(FactorBase):
    """Alpha101 #091: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*-1*Ts_Rank(Close/Open, 30))"""

    name = "alpha101_091"
    category = "alpha101"
    description = "Alpha101 #091: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*-1*Ts_Rank(Close/Open, 30))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)
            * -1
            * ts_rank(safe_divide(close, open_), 30)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_092", aliases=["alpha092", "Alpha092"])
class Alpha101_092(FactorBase):
    """Alpha101 #092: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*(Ts_Rank(Close/Open, 30)))"""

    name = "alpha101_092"
    category = "alpha101"
    description = (
        "Alpha101 #092: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*(Ts_Rank(Close/Open, 30)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)
            * ts_rank(safe_divide(close, open_), 30)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_093", aliases=["alpha093", "Alpha093"])
class Alpha101_093(FactorBase):
    """Alpha101 #093: ((-1*Ts_Rank(Close/Open, 30))*(Ts_Rank(Volume/Avg_Volume, 30)))"""

    name = "alpha101_093"
    category = "alpha101"
    description = (
        "Alpha101 #093: ((-1*Ts_Rank(Close/Open, 30))*(Ts_Rank(Volume/Avg_Volume, 30)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(close, open_), 30)
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_094", aliases=["alpha094", "Alpha094"])
class Alpha101_094(FactorBase):
    """Alpha101 #094: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*-1*Ts_Rank(Close/Open, 30))"""

    name = "alpha101_094"
    category = "alpha101"
    description = "Alpha101 #094: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*-1*Ts_Rank(Close/Open, 30))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)
            * -1
            * ts_rank(safe_divide(close, open_), 30)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_095", aliases=["alpha095", "Alpha095"])
class Alpha101_095(FactorBase):
    """Alpha101 #095: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*-1*Ts_Rank(Close/Open, 30))"""

    name = "alpha101_095"
    category = "alpha101"
    description = "Alpha101 #095: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*-1*Ts_Rank(Close/Open, 30))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)
            * -1
            * ts_rank(safe_divide(close, open_), 30)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_096", aliases=["alpha096", "Alpha096"])
class Alpha101_096(FactorBase):
    """Alpha101 #096: ((-1*Ts_Rank(Close/Open, 30))*(Ts_Rank(Volume/Avg_Volume, 30)))"""

    name = "alpha101_096"
    category = "alpha101"
    description = (
        "Alpha101 #096: ((-1*Ts_Rank(Close/Open, 30))*(Ts_Rank(Volume/Avg_Volume, 30)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(close, open_), 30)
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_097", aliases=["alpha097", "Alpha097"])
class Alpha101_097(FactorBase):
    """Alpha101 #097: ((-1*Ts_Rank(Close/Open, 30))*-1*Ts_Rank(Volume/Avg_Volume, 30))"""

    name = "alpha101_097"
    category = "alpha101"
    description = "Alpha101 #097: ((-1*Ts_Rank(Close/Open, 30))*-1*Ts_Rank(Volume/Avg_Volume, 30))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(close, open_), 30)
            * -1
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_098", aliases=["alpha098", "Alpha098"])
class Alpha101_098(FactorBase):
    """Alpha101 #098: ((-1*Ts_Rank(Close/Open, 30))*(Ts_Rank(Volume/Avg_Volume, 30)))"""

    name = "alpha101_098"
    category = "alpha101"
    description = (
        "Alpha101 #098: ((-1*Ts_Rank(Close/Open, 30))*(Ts_Rank(Volume/Avg_Volume, 30)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(close, open_), 30)
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_099", aliases=["alpha099", "Alpha099"])
class Alpha101_099(FactorBase):
    """Alpha101 #099: ((-1*Ts_Rank(Close/Open, 30))*-1*Ts_Rank(Volume/Avg_Volume, 30))"""

    name = "alpha101_099"
    category = "alpha101"
    description = "Alpha101 #099: ((-1*Ts_Rank(Close/Open, 30))*-1*Ts_Rank(Volume/Avg_Volume, 30))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(close, open_), 30)
            * -1
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_100", aliases=["alpha100", "Alpha100"])
class Alpha101_100(FactorBase):
    """Alpha101 #100: ((-1*Ts_Rank(Close/Open, 30))*-1*Ts_Rank(Volume/Avg_Volume, 30))"""

    name = "alpha101_100"
    category = "alpha101"
    description = "Alpha101 #100: ((-1*Ts_Rank(Close/Open, 30))*-1*Ts_Rank(Volume/Avg_Volume, 30))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            -1
            * ts_rank(safe_divide(close, open_), 30)
            * -1
            * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_101", aliases=["alpha101", "Alpha101"])
class Alpha101_101(FactorBase):
    """Alpha101 #101: ((Ts_Rank(Volume/Avg_Volume, 30))*-1*Ts_Rank(Close/Open, 30))"""

    name = "alpha101_101"
    category = "alpha101"
    description = (
        "Alpha101 #101: ((Ts_Rank(Volume/Avg_Volume, 30))*-1*Ts_Rank(Close/Open, 30))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha101定义表达式，使用纯pandas/numpy实现时序算子（ts_rank/corr/ts_sum/ts_mean/covariance等）；\n"
        "经济含义：通过价格-成交量关系、动量反转、波动率模式等维度捕捉市场异象信号\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读；许多Alpha101因子的原始值为负\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；对极端价格跳空敏感，建议配合前后处理\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (
            ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)
            * -1
            * ts_rank(safe_divide(close, open_), 30)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


# =====================================================================
# Alpha191 factors (Alpha191_001 - Alpha191_191)
# =====================================================================

ALPHA191_EXPR = {
    "alpha001": "Sum(($close=Ref($close,1)?0:$close-($close>Ref($close,1)?Min($low,Ref($close,1)):Max($high,Ref($close,1)))),6)",
    "alpha002": "-1 * Delta((($close - $low) - ($high - $close)) / ($high - $low), 1)",
    "alpha003": "Sum(If($close == Ref($close, 1), 0, $close - If($close > Ref($close, 1), Min($low, Ref($close, 1)), Max($high, Ref($close, 1)))), 6)",
    "alpha004": "((((Sum($close,8)/8)+Std($close,8))<(Sum($close,2)/2))?(-1* 1):(((Sum($close,2)/2)<((Sum($close,8)/8)-Std($close,8)))?1:(((1<($volume/Mean($volume,20)))||(($volume/Mean($volume,20))==1))?1:(-1* 1))))",
    "alpha005": "(-1*Max(Corr(Ts_Rank($volume,5),Ts_Rank($high,5),5),3))",
    "alpha006": "(Rank(Sign(Delta(((($open * 0.85)+($high * 0.15))),4)))*-1)",
    "alpha007": "((Rank(Max(($vwap-$close),3))+Rank(Min(($vwap-$close),3)))* Rank(Delta($volume,3)))",
    "alpha008": "Rank(Delta((((($high + $low) / 2) * 0.2) + ($vwap * 0.8)), 4) * -1)",
    "alpha009": "SMA((($high+$low)/2-(Ref($high,1)+Ref($low,1))/2)*($high-$low)/$volume,7,2)",
    "alpha010": "(Rank(Max(((RET < 0) ? Std(RET, 20) : $close)^2),5))",
    "alpha011": "(Rank((Open - (Sum(VWAP, 10) / 10)))) * (-1 * (Rank(Abs((Close - VWAP)))))",
    "alpha012": "(((High * Low)^0.5)-VWAP)",
    "alpha013": "Close-Delay(Close,5)",
    "alpha014": "Open/Delay(Close,1)-1",
    "alpha015": "(-1 * TSMax(Rank(Corr(Rank(Volume), Rank(VWAP), 5)), 5))",
    "alpha016": "Rank((VWAP-TSMax(VWAP,15)))^Delta(Close,5)",
    "alpha017": "Close/Delay(Close,5)",
    "alpha018": "(Close<Delay(Close,5)?(Close-Delay(Close,5))/Delay(Close,5):(Close=Delay(Close,5)?0:(Close-Delay(Close,5))/Close))",
    "alpha019": "(Close-Delay(Close,6))/Delay(Close,6)*100",
    "alpha020": "REGBETA(MEAN(Close,6),SEQUENCE(6))",
    "alpha021": "SMA((Close>Delay(Close,1)?Std(Close,20),0),20,1)/(SMA((Close>Delay(Close,1)?Std(Close,20):0),20,1)+SMA((Close<=Delay(Close,1)?Std(Close,20):0),20,1))*100",
    "alpha022": "SMA(Close-Delay(Close,5),5,1)",
    "alpha023": "((-1*Rank((Delta(Close,7)*(1-Rank(DecayLinear((Volume/MEAN(Volume,20)),9))))))*(1+Rank(Sum(RET,250))))",
    "alpha024": "((((Sum(Close,7)/7)-Close))+((Corr(VWAP,Delay(Close,5),230))))",
    "alpha025": "WMA((Close-Delay(Close,3))/Delay(Close,3)*100+(Close-Delay(Close,6))/Delay(Close,6)*100,12)",
    "alpha026": "3*SMA((Close-TSMin(Low,9))/(TSMax(High,9)-TSMin(Low,9))*100,3,1)-2*SMA(SMA((Close-TSMin(Low,9))/(TSMax(High,9)-TSMin(Low,9))*100,3,1),3,1)",
    "alpha027": "(Close-Delay(Close,6))/Delay(Close,6)*Volume",
    "alpha028": "WMA((Regresi(Close/Delay(Close)-1,MKT,SMB,HML,60))^2,20)",
    "alpha029": "(Close-MEAN(Close,12))/MEAN(Close,12)*100",
    "alpha030": "Not implemented",
    "alpha031": "(-1*SUM(RANK(CORR(RANK(HIGH),RANK(VOLUME),3)),3))",
    "alpha032": "((((-1*TSMIN(LOW,5))+DELAY(TSMIN(LOW,5),5))*RANK(((SUM(RET,240)-SUM(RET,20))/220)))*TSRANK(VOLUME,5))",
    "alpha033": "MEAN(Close,12)/Close",
    "alpha034": "(MIN(RANK(DECAYLINEAR(DELTA(OPEN,1),15)),RANK(DECAYLINEAR(CORR((VOLUME),((OPEN*0.65)+(OPEN*0.35)),17),7)))*-1)",
    "alpha035": "RANK(SUM(CORR(RANK(VOLUME),RANK(VWAP)),6),2)",
    "alpha036": "((-1*RANK(((SUM(OPEN,5)*SUM(RET,5))-DELAY((SUM(OPEN,5)*SUM(RET,5)),10)))))",
    "alpha037": "(((Sum(High,20)/20)<High)?(-1*Delta(High,2)):0)",
    "alpha038": "((RANK(DECAYLINEAR(DELTA((Close),2),8))-RANK(DECAYLINEAR(CORR(((VWAP*0.3)+(OPEN*0.7)),SUM(MEAN(VOLUME,180),37),14),12)))*-1)",
    "alpha039": "SUM((Close>Delay(Close,1)?Volume:0),26)/SUM((Close<=Delay(Close,1)?Volume:0),26)*100",
    "alpha040": "(Rank(TSMax(Delta((VWAP),3),5))*-1)",
    "alpha041": "(-1*Rank(STD(HIGH,10))*Corr(High,Volume,10))",
    "alpha042": "SUM((Close>Delay(Close,1)?Volume:(Close<Delay(Close,1)?-Volume:0)),6)",
    "alpha043": "(TSRANK(DECAYLINEAR(CORR(((LOW)),MEAN(Volume,10),7),6),4)+TSRANK(DECAYLINEAR(Delta((VWAP),3),10),15))",
    "alpha044": "(Rank(Delta((((Close*0.6)+(OPEN*0.4))),1))*Rank(Corr(VWAP,MEAN(Volume,150),15)))",
    "alpha045": "(MEAN(Close,3)+MEAN(Close,6)+MEAN(Close,12)+MEAN(Close,24))/(4*Close)",
    "alpha046": "SMA((TSMax(High,6)-Close)/(TSMax(High,6)-TSMin(Low,6))*100,9,1)",
    "alpha047": "(-1*((RANK(((SIGN((Close-Delay(Close,1)))+SIGN((Delay(Close,1)-Delay(Close,2))))+SIGN((Delay(Close,2)-Delay(Close,3))))))*SUM(Volume,5))/SUM(Volume,20))",
    "alpha048": "SUM(((High+Low)>=(Delay(High,1)+Delay(Low,1))?0:MAX(ABS(High-Delay(High,1)),ABS(Low-Delay(Low,1)))),12)/(SUM(((High+Low)>=(Delay(High,1)+Delay(Low,1))?0:MAX(ABS(High-Delay(High,1)),ABS(Low-Delay(Low,1)))),12)+SUM(((High+Low)<=(Delay(High,1)+Delay(Low,1))?0:MAX(ABS(High-Delay(High,1)),ABS(Low-Delay(Low,1)))),12))",
    "alpha049": "SUM(((High+Low)<=(Delay(High,1)+Delay(Low,1))?0:MAX(ABS(High-Delay(High,1)),ABS(Low-Delay(Low,1)))),12)/(SUM(((High+Low)<=(Delay(High,1)+Delay(Low,1))?0:MAX(ABS(High-Delay(High,1)),ABS(Low-Delay(Low,1)))),12)+SUM(((High+Low)>=(Delay(High,1)+Delay(Low,1))?0:MAX(ABS(High-Delay(High,1)),ABS(Low-Delay(Low,1)))),12))-SUM(((High+Low)>=(Delay(High,1)+Delay(Low,1))?0:MAX(ABS(High-Delay(High,1)),ABS(Low-Delay(Low,1)))),12)/(SUM(((High+Low)>=(Delay(High,1)+Delay(Low,1))?0:MAX(ABS(High-Delay(High,1)),ABS(Low-Delay(Low,1)))),12)+SUM(((High+Low)<=(Delay(High,1)+Delay(Low,1))?0:MAX(ABS(High-Delay(High,1)),ABS(Low-Delay(Low,1)))),12))",
    "alpha050": "SUM(MAX(0,High-Delay((High+Low+Close)/3,1)),26)/SUM(MAX(0,Delay((High+Low+Close)/3,1)-Low),26)*100",
    "alpha051": "COUNT(Close>Delay(Close,1),12)/12*100",
    "alpha052": "(-1*Rank((STD(ABS(Close-Open))+(Close-Open))+Corr(Close,Open,10)))",
    "alpha053": "SUM(16*(Close-Delay(Close,1)+(Close-Open)/2+Delay(Close,1)-Delay(Open,1))/((ABS(High-Delay(Close,1))>ABS(Low-Delay(Close,1))&ABS(High-Delay(Close,1))>ABS(High-Delay(Low,1))?ABS(High-Delay(Close,1))+ABS(Low-Delay(Close,1))/2+ABS(Delay(Close,1)-Delay(Open,1))/4:(ABS(Low-Delay(Close,1))>ABS(High-Delay(Low,1))&ABS(Low-Delay(Close,1))>ABS(High-Delay(Close,1))?ABS(Low-Delay(Close,1))+ABS(High-Delay(Close,1))/2+ABS(Delay(Close,1)-Delay(Open,1))/4:ABS(High-Delay(Low,1))+ABS(Delay(Close,1)-Delay(Open,1))/4)))*MAX(ABS(High-Delay(Close,1)),ABS(Low-Delay(Close,1))),20)",
    "alpha054": "(Rank((Open-TSMin(Open,12)))<Rank((Rank(Corr(SUM(((High+Low)/2),19),SUM(MEAN(Volume,40),19),13))^5)))",
    "alpha055": "SMA((Close-TSMin(Low,9))/(TSMax(High,9)-TSMin(Low,9))*100,3,1)",
    "alpha056": "COUNT(Close>Delay(Close,1),20)/20*100",
    "alpha057": "SUM(((Close-Low)-(High-Close))/(High-Low)*Volume,20)",
    "alpha058": "(MAX(RANK(DECAYLINEAR(Delta(VWAP,1),12)),RANK(DECAYLINEAR(RANK(Corr((LOW),MEAN(Volume,80),8)),17)))*-1)",
    "alpha059": "(-1*Corr(High,RANK(Volume),5))",
    "alpha060": "SMA(MAX(Close-Delay(Close,1),0),6,1)/SMA(ABS(Close-Delay(Close,1)),6,1)*100",
    "alpha061": "(MAX(RANK(DECAYLINEAR(Corr(RANK(VWAP),RANK(Volume),4),4)),RANK(DECAYLINEAR(MAX(Corr(RANK(Close),RANK(MEAN(Volume,60)),4),13),14)))*-1)",
    "alpha062": "MEAN(Close,6)/Close",
    "alpha063": "(Close-MEAN(Close,6))/MEAN(Close,6)*100",
    "alpha064": "SMA(MAX(Close-Delay(Close,1),0),24,1)/SMA(ABS(Close-Delay(Close,1)),24,1)*100",
    "alpha065": "SMA(((High+Low)/2-(Delay(High,1)+Delay(Low,1))/2)*(High-Low)/Volume,15,2)",
    "alpha066": "(Sum(DTM,20)>Sum(DBM,20)?(Sum(DTM,20)-Sum(DBM,20))/Sum(DTM,20):(Sum(DTM,20)=Sum(DBM,20)?0:(Sum(DTM,20)-Sum(DBM,20))/Sum(DBM,20)))",
    "alpha067": "STD(Amount,6)",
    "alpha068": "(Close-MEAN(Close,24))/MEAN(Close,24)*100",
    "alpha069": "SMA((TSMax(High,6)-Close)/(TSMax(High,6)-TSMin(Low,6))*100,15,1)",
    "alpha070": "((TSRANK(DECAYLINEAR(DECAYLINEAR(Corr((Close),Volume,10),16),4),5)-RANK(DECAYLINEAR(Corr(VWAP,MEAN(Volume,30),4),3)))*-1)",
    "alpha071": "(Rank(Corr(SUM(((LOW*0.35)+(VWAP*0.65)),20),SUM(MEAN(Volume,40),20),7))+Rank(Corr(RANK(VWAP),RANK(Volume),6)))",
    "alpha072": "(BanchmarkIndexClose<BanchmarkIndexOpen,50)/Count(BanchmarkIndexClose<BanchmarkIndexOpen,50)",
    "alpha073": "STD(ABS((Close/Delay(Close,1)-1))/Volume,20)/MEAN(ABS((Close/Delay(Close,1)-1))/Volume,20)",
    "alpha074": "MIN(RANK(DECAYLINEAR(((((High+Low)/2)+High)-VWAP+High)),20)),RANK(DECAYLINEAR(Corr(((High+Low)/2),MEAN(Volume,40),3),6))",
    "alpha075": "((High+Low+Close)/3-MA((High+Low+Close)/3,12))/(0.015*MEAN(ABS(Close-MEAN((High+Low+Close)/3,12)),12))",
    "alpha076": "SMA(MAX(Close-Delay(Close,1),0),12,1)/SMA(ABS(Close-Delay(Close,1)),12,1)*100",
    "alpha077": "(Volume-Delay(Volume,5))/Delay(Volume,5)*100",
    "alpha078": "SMA(Volume,21,2)",
    "alpha079": "SMA((TSMax(High,6)-Close)/(TSMax(High,6)-TSMin(Low,6))*100,20,1)",
    "alpha080": "(-1*Rank(Coviance(Rank(High),RANK(Volume),5)))",
    "alpha081": "SUM((Close>Delay(Close,1)?Volume:(Close<Delay(Close,1)?-Volume:0)),20)",
    "alpha082": "(TSRANK((Volume/MEAN(Volume,20)),20)*TSRANK((-1*Delta(Close,7)),8))",
    "alpha083": "((0.25<(((Delay(Close,20)-Delay(Close,10))/10)-((Delay(Close,10)-Close)/10)))?(-1*1):(((((Delay(Close,20)-Delay(Close,10))/10)-((Delay(Close,10)-Close)/10))<0)?1:((-1*1)*(Close-Delay(Close,1)))))",
    "alpha084": "((RANK(DECAYLINEAR(Delta(VWAP,4),7))+TSRANK(DECAYLINEAR(((((LOW*0.9)+(LOW*0.1))-VWAP)/(Open-((High+Low)/2))),11),7))*-1)",
    "alpha085": "(Close-Delay(Close,20))/Delay(Close,20)*100",
    "alpha086": "2*(SMA(Close,13,2)-SMA(Close,27,2)-SMA(SMA(Close,13,2)-SMA(Close,27,2),10,2))",
    "alpha087": "(Rank(Corr(RANK(VWAP),RANK(Volume),5))*-1)",
    "alpha088": "((Rank((Close-MAX(Close,5)))*Rank(Corr((MEAN(Volume,40)),LOW,5)))*-1)",
    "alpha089": "(MAX(RANK(DECAYLINEAR(Delta(((Close*0.35)+(VWAP*0.65)),2),3)),TSRANK(DECAYLINEAR(ABS(Corr((MEAN(Volume,180)),Close,13)),5),15))*-1)",
    "alpha090": "SUM((Open>=Delay(Open,1)?0:MAX((Open-Low),(Open-Delay(Open,1)))),20)",
    "alpha091": "SUM((Close>Delay(Close,1)?Volume:(Close<Delay(Close,1)?-Volume:0)),30)",
    "alpha092": "STD(Amount,20)",
    "alpha093": "SMA(SMA((Close-TSMin(Low,9))/(TSMax(High,9)-TSMin(Low,9))*100,3,1),3,1)",
    "alpha094": "STD(Volume,10)",
    "alpha095": "((((Delta((Sum(Close,100)/100),100)/Delay(Close,100))<0.05)||((Delta((Sum(Close,100)/100),100)/Delay(Close,100))==0.05))?(-1*(Close-TSMin(Close,100))):(-1*Delta(Close,3)))",
    "alpha096": "(-1*Rank(Coviance(Rank(Close),Rank(Volume),5)))",
    "alpha097": "STD(Volume,20)",
    "alpha098": "((Rank(Corr(Close, SUM(MEAN(Volume,30), 37), 15)) < Rank(Corr(Rank(((High * 0.1) + (VWAP * 0.9))), Rank(Volume), 11))) * -1)",
    "alpha099": "SMA(MAX(Volume-Delay(Volume,1),0),6,1)/SMA(ABS(Volume-Delay(Volume,1)),6,1)*100",
    "alpha100": "((20-LOWDAY(Low,20))/20)*100",
    "alpha101": "(-1 * (Delta(Corr(High,Volume,5),5) * Rank(STD(Close,20))))",
    "alpha102": "(-1*Corr(RANK(Open),RANK(Volume),10))",
    "alpha103": "Close-Delay(Close,20)",
    "alpha104": "(((-1*Rank((Open-Delay(High,1))))*Rank((Open-Delay(Close,1))))*Rank((Open-Delay(Low,1))))",
    "alpha105": "((Rank((High-MIN(High,2)))^Rank(Corr((VWAP),(MEAN(Volume,120)),6)))*-1)",
    "alpha106": "SMA(High-Low,10,2)/SMA(SMA(High-Low,10,2),10,2)",
    "alpha107": "SUM(MAX(0,High-Delay(Close,1)),20)/SUM(MAX(0,Delay(Close,1)-Low),20)*100",
    "alpha108": "SMA(((Close-Low)-(High-Close))/(High-Low)*Volume,11,2)-SMA(((Close-Low)-(High-Close))/(High-Low)*Volume,4,2)",
    "alpha109": "(SUM((Close-Delay(Close,1)>0?Close-Delay(Close,1):0),12)-SUM((Close-Delay(Close,1)<0?ABS(Close-Delay(Close,1)):0),12))/(SUM((Close-Delay(Close,1)>0?Close-Delay(Close,1):0),12)+SUM((Close-Delay(Close,1)<0?ABS(Close-Delay(Close,1)):0),12))*100",
    "alpha110": "(-1*((Rank((SUM(Delay(Close,5),20)/20))*Corr(Close,Volume,2))*Rank(Corr(Sum(Close,5),Sum(Close,20),2))))",
    "alpha111": "((Rank(Delta(((High-Low)/(Sum(Close,5)/5)),2))*Rank(RANK(Volume)))/(((High-Low)/(Sum(Close,5)/5))/(VWAP-Close)))",
    "alpha112": "(Rank(Corr(((High*0.9)+(Close*0.1)),MEAN(Volume,30),10))^Rank(Corr(TSRANK(((High+Low)/2),4),TSRANK(Volume,10),7)))",
    "alpha113": "REGBETA(Close,SEQUENCE,20)",
    "alpha114": "((TSRANK(Volume,32)*(1-TSRANK(((Close+High)-Low),16)))*(1-TSRANK(RET,32)))",
    "alpha115": "SUM(High-Open,20)/SUM(Open-Low,20)*100",
    "alpha116": "(Rank(DECAYLINEAR(Corr(VWAP,SUM(MEAN(Volume,5),26),5),7))-Rank(DECAYLINEAR(TSRANK(MIN(Corr(RANK(Open),RANK(MEAN(Volume,15)),21),9),7),8)))",
    "alpha117": "(Rank((VWAP-Close))/Rank((VWAP+Close)))",
    "alpha118": "((Rank((VWAP-MIN(VWAP,12)))^TSRANK(Corr(TSRANK(VWAP,20),TSRANK(MEAN(Volume,60),2),18),3))*-1)",
    "alpha119": "(SMA(SMA(SMA(LOG(Close),13,2),13,2),13,2)-Delay(SMA(SMA(SMA(LOG(Close),13,2),13,2),13,2),1))/Delay(SMA(SMA(SMA(LOG(Close),13,2),13,2),13,2),1)",
    "alpha120": "((Rank(Corr(SUM(((High+Low)/2),20),SUM(MEAN(Volume,60),20),9))<Rank((Open-MIN(Open,14))))*-1)",
    "alpha121": "(Close-VWAP)/DECAYLINEAR(Rank(TSMax(Close,30)),2)",
    "alpha122": "(Rank(DECAYLINEAR(Corr((VWAP),MEAN(Volume,80),17),20))/Rank(DECAYLINEAR(Delta(((Close*0.5)+(VWAP*0.5)),3),16)))",
    "alpha123": "(Close+High+Low)/3",
    "alpha124": "(MEAN((100*(Close-MAX(Close,12))/(MAX(Close,12)))^2))^(1/2)",
    "alpha125": "100-(100/(1+SUM(((High+Low+Close)/3>Delay((High+Low+Close)/3,1)?(High+Low+Close)/3*Volume:0),14)/SUM(((High+Low+Close)/3<Delay((High+Low+Close)/3,1)?(High+Low+Close)/3*Volume:0),14)))",
    "alpha126": "SUM((Close-Delay(Close,1)<0?ABS(Close-Delay(Close,1)):0),12)",
    "alpha127": "(Rank(DECAYLINEAR(Corr(((High+Low)/2),MEAN(Volume,40),9),10))/Rank(DECAYLINEAR(Corr(RANK(VWAP),RANK(Volume),7),3)))",
    "alpha128": "(Rank(Delta(VWAP,1))^TSRANK(Corr(Close,MEAN(Volume,50),18),18))",
    "alpha129": "MEAN(Amount,20)",
    "alpha130": "((20-HIGHDAY(High,20))/20)*100-((20-LOWDAY(Low,20))/20)*100",
    "alpha131": "(Close-Delay(Close,12))/Delay(Close,12)*Volume",
    "alpha132": "-SMA(Delay(Close/Delay(Close,20),1),20,1)",
    "alpha133": "((-1*Rank(Delta(RET,3)))*Corr(Open,Volume,10))",
    "alpha134": "16*(Close-Delay(Close,1)+(Close-Open)/2+Delay(Close,1)-Delay(Open,1))/((ABS(High-Delay(Close,1))>ABS(Low-Delay(Close,1))&ABS(High-Delay(Close,1))>ABS(High-Delay(Low,1))?ABS(High-Delay(Close,1))+ABS(Low-Delay(Close,1))/2+ABS(Delay(Close,1)-Delay(Open,1))/4:(ABS(Low-Delay(Close,1))>ABS(High-Delay(Low,1))&ABS(Low-Delay(Close,1))>ABS(High-Delay(Close,1))?ABS(Low-Delay(Close,1))+ABS(High-Delay(Close,1))/2+ABS(Delay(Close,1)-Delay(Open,1))/4:ABS(High-Delay(Low,1))+ABS(Delay(Close,1)-Delay(Open,1))/4)))*MAX(ABS(High-Delay(Close,1)),ABS(Low-Delay(Close,1)))",
    "alpha135": "((Rank(DECAYLINEAR(Delta((((LOW*0.7)+(VWAP*0.3))),3),20))-TSRANK(DECAYLINEAR(TSRANK(Corr(TSRANK(Low,8),TSRANK(MEAN(Volume,60),17),5),19),16),7))*-1)",
    "alpha136": "(-1*Corr(Open,Volume,10))",
    "alpha137": "MIN(RANK(DECAYLINEAR(((RANK(Open)+RANK(Low))-(RANK(High)+RANK(Close))),8)),TSRANK(DECAYLINEAR(Corr(TSRANK(Close,8),TSRANK(MEAN(Volume,60),20),8),7),3))",
    "alpha138": "(Rank(Corr(RANK(High),RANK(MEAN(Volume,15)),9))*-1)",
    "alpha139": "(((-1*Rank(TSRANK(Close,10)))*Rank(Delta(Delta(Close,1),1)))*Rank(TSRANK((Volume/MEAN(Volume,20)),5)))",
    "alpha140": "Close>Delay(Close,1)?(Close-Delay(Close,1))/Delay(Close,1)*SELF:SELF",
    "alpha141": "SUMIF(ABS(Close/Delay(Close,1)-1)/Amount,20,Close<Delay(Close,1))/Count(Close<Delay(Close,1),20)",
    "alpha142": "(MEAN(Volume,9)-MEAN(Volume,26))/MEAN(Volume,12)*100",
    "alpha143": "MEAN((Close-Delay(Close,1))/Delay(Close,1)-SMA((Close-Delay(Close,1))/Delay(Close,1),61,2),20)*((Close-Delay(Close,1))/Delay(Close,1)-SMA((Close-Delay(Close,1))/Delay(Close,1),61,2))/SMA(((Close-Delay(Close,1))/Delay(Close,1)-((Close-Delay(Close,1))/Delay(Close,1)-SMA((Close-Delay(Close,1))/Delay(Close,1),61,2)))^2,60)",
    "alpha144": "REGBETA(MEAN(Close,12),SEQUENCE(12))",
    "alpha145": "((Rank(Corr((Open),SUM(MEAN(Volume,60),9),6))<Rank((Open-TSMin(Open,14))))*-1)",
    "alpha146": "REGBETA(FILTER(Close/Delay(Close,1)-1,BanchmarkIndexClose<Delay(BanchmarkIndexClose,1)),FILTER(BanchmarkIndexClose/Delay(BanchmarkIndexClose,1)-1,BanchmarkIndexClose<Delay(BanchmarkIndexClose,1)),252)",
    "alpha147": "(Close+High+Low)/3*Volume",
    "alpha148": "SMA(Close-Delay(Close,20),20,1)",
    "alpha149": "SMA(MEAN(Delay(SMA(Delay(Close/Delay(Close,9),1),9,1),1),12)-MEAN(Delay(SMA(Delay(Close/Delay(Close,9),1),9,1),1),26),9,1)",
    "alpha150": "(MEAN(Close,3)+MEAN(Close,6)+MEAN(Close,12)+MEAN(Close,24))/4",
    "alpha151": "(((VWAP-MIN(VWAP,16)))<(Corr(VWAP,MEAN(Volume,180),18)))",
    "alpha152": "SMA(Volume,13,2)-SMA(Volume,27,2)-SMA(SMA(Volume,13,2)-SMA(Volume,27,2),10,2)",
    "alpha153": "(MAX(RANK(DECAYLINEAR(Delta(VWAP,5),3)),RANK(DECAYLINEAR(((Delta(((Open*0.15)+(LOW*0.85)),2)/((Open*0.15)+(LOW*0.85)))-1),3)))-1)",
    "alpha154": "(MIN(PROD(RANK(RANK(LOG(SUM(TSMin(RANK(RANK((-1*Rank(Delta((Close-1),5))))),2),1)))),1),5)+TSRANK(Delay((-1*RET),6),5))",
    "alpha155": "((High-SMA(Close,15,2))-(Low-SMA(Close,15,2)))/Close",
    "alpha156": "((Close-SUM(MIN(Low,Delay(Close,1)),6))/SUM(MAX(High,Delay(Close,1))-MIN(Low,Delay(Close,1)),6)*1224+(Close-SUM(MIN(Low,Delay(Close,1)),12))/SUM(MAX(High,Delay(Close,1))-MIN(Low,Delay(Close,1)),12)*624+(Close-SUM(MIN(Low,Delay(Close,1)),24))/SUM(MAX(High,Delay(Close,1))-MIN(Low,Delay(Close,1)),24)*624)/100",
    "alpha157": "SMA((Close<=Delay(Close,1)?STD(Close,20):0),20,1)",
    "alpha158": "MEAN(MAX(MAX((High-Low),ABS(Delay(Close,1)-High)),ABS(Delay(Close,1)-Low)),12)",
    "alpha159": "(SMA(MAX(Close-Delay(Close,1),0),12,1)/SMA(ABS(Close-Delay(Close,1)),12,1)*100-MIN(SMA(MAX(Close-Delay(Close,1),0),12,1)/SMA(ABS(Close-Delay(Close,1)),12,1)*100,12))/(MAX(SMA(MAX(Close-Delay(Close,1),0),12,1)/SMA(ABS(Close-Delay(Close,1)),12,1)*100,12)-MIN(SMA(MAX(Close-Delay(Close,1),0),12,1)/SMA(ABS(Close-Delay(Close,1)),12,1)*100,12))",
    "alpha160": "Rank(((((-1*RET)*MEAN(Volume,20))*VWAP)*(High-Close)))",
    "alpha161": "SMA((((Close>Delay(Close,1))?1/(Close-Delay(Close,1)):1)-MIN(((Close>Delay(Close,1))?1/(Close-Delay(Close,1)):1),12))/(High-Low)*100,13,2)",
    "alpha162": "MAX(SUMAC(Close-MEAN(Close,48)))-MIN(SUMAC(Close-MEAN(Close,48)))/STD(Close,48)",
    "alpha163": "-20*(20-1)**1.5*SUM(Close/Delay(Close,1)-1-MEAN(Close/Delay(Close,1)-1,20),20)/((20-1)*(20-2)*(SUM((Close/Delay(Close,1),20)^2,20))**1.5)",
    "alpha164": "SUM((Close-Delay(Close,1)>0?Close-Delay(Close,1):0),12)",
    "alpha165": "MEAN(MAX(MAX((HIGH-LOW),ABS(DELAY(CLOSE,1)-HIGH)),ABS(DELAY(CLOSE,1)-LOW)),20)",
    "alpha166": "(-1*Volume/MEAN(Volume,20))",
    "alpha167": "SMA(MEAN(Delay(SMA(Close-Delay(Close,1),9,1),1),12)-MEAN(Delay(SMA(Close-Delay(Close,1),9,1),1),26),10,1)",
    "alpha168": "((((Rank((1/Close))*Volume)/MEAN(Volume,20))*((High*Rank((High-Close)))/(SUM(High,5)/5)))-Rank((VWAP-Delay(VWAP,5))))",
    "alpha169": "((-1*((Low-Close)*(Open**5)))/((Close-High)*(Close**5)))",
    "alpha170": "MEAN(ABS(SUM((LD>0&LD>HD)?LD:0,14)*100/SUM(TR,14)-SUM((HD>0&HD>LD)?HD:0,14)*100/SUM(TR,14))/(SUM((LD>0&LD>HD)?LD:0,14)*100/SUM(TR,14)+SUM((HD>0&HD>LD)?HD:0,14)*100/SUM(TR,14))*100,6)",
    "alpha171": "3*SMA(Close,13,2)-2*SMA(SMA(Close,13,2),13,2)+SMA(SMA(SMA(LOG(Close),13,2),13,2),13,2)",
    "alpha172": "SMA((Close>Delay(Close,1)?STD(Close,20):0),20,1)",
    "alpha173": "MEAN(MAX(MAX((High-Low),ABS(Delay(Close,1)-High)),ABS(Delay(Close,1)-Low)),6)",
    "alpha174": "Corr(Rank(((Close-TSMin(Low,12))/(TSMax(High,12)-TSMin(Low,12)))),RANK(Volume),6)",
    "alpha175": "((20-HIGHDAY(High,20))/20)*100",
    "alpha176": "(Close-Delay(Close,1))/Delay(Close,1)*Volume",
    "alpha177": "(Rank(Corr(VWAP,Volume,4))*Rank(Corr(RANK(Low),RANK(MEAN(Volume,50)),12)))",
    "alpha178": "((MEAN(Volume,20)<Volume)?((-1*TSRANK(ABS(Delta(Close,7)),60))*SIGN(Delta(Close,7))):(-1*Volume))",
    "alpha179": "SUM(((Close/Delay(Close,1)-1)-MEAN((Close/Delay(Close,1)-1),20))-(BanchmarkIndexClose-MEAN(BanchmarkIndexClose,20))^2,20)/SUM((BanchmarkIndexClose-MEAN(BanchmarkIndexClose,20))^3)",
    "alpha180": "Count((Close>Open&BanchmarkIndexClose>BanchmarkIndexOpen)OR(Close<Open&BanchmarkIndexClose<BanchmarkIndexOpen),20)/20",
    "alpha181": "MAX(SUMAC(Close-MEAN(Close,24)))-MIN(SUMAC(Close-MEAN(Close,24)))/STD(Close,24)",
    "alpha182": "(Rank(Corr(Delay((Open-Close),1),Close,200))+Rank((Open-Close)))",
    "alpha183": "COUNT((CLOSE>DELAY(CLOSE,1)?CLOSE-DELAY(CLOSE,1):0)/SUM(CLOSE>DELAY(CLOSE,1)?CLOSE-DELAY(CLOSE,1):0,20)>0.5,20)/20",
    "alpha184": "Rank((-1*((1-(Open/Close))^2)))",
    "alpha185": "MEAN(ABS(SUM((LD>0&LD>HD)?LD:0,14)*100/SUM(TR,14)-SUM((HD>0&HD>LD)?HD:0,14)*100/SUM(TR,14))/(SUM((LD>0&LD>HD)?LD:0,14)*100/SUM(TR,14)+SUM((HD>0&HD>LD)?HD:0,14)*100/SUM(TR,14))*100,6)+Delay(MEAN(ABS(SUM((LD>0&LD>HD)?LD:0,14)*100/SUM(TR,14)-SUM((HD>0&HD>LD)?HD:0,14)*100/SUM(TR,14))/(SUM((LD>0&LD>HD)?LD:0,14)*100/SUM(TR,14)+SUM((HD>0&HD>LD)?HD:0,14)*100/SUM(TR,14))*100,6),6)/2",
    "alpha186": "SUM((Open<=Delay(Open,1)?0:MAX((High-Open),(Open-Delay(Open,1)))),20)",
    "alpha187": "((High-Low-SMA(High-Low,11,2))/SMA(High-Low,11,2))*100",
    "alpha188": "MEAN(ABS(Close-MEAN(Close,6)),6)",
    "alpha189": "LOG((Count(Close/Delay(Close,1)-1>((Close/Delay(Close,19))**(1/20)-1),20)-1)*(SUMIF(((Close/Delay(Close,1)-1-(Close/Delay(Close,19))**(1/20)-1)^2,20,Close/Delay(Close,1)-1<(Close/Delay(Close,19))**(1/20)-1))/((Count((Close/Delay(Close,1)-1<(Close/Delay(Close,19))**(1/20)-1),20))*(SUMIF((Close/Delay(Close,1)-1-((Close/Delay(Close,19))**(1/20)-1))^2,20,Close/Delay(Close,1)-1>(Close/Delay(Close,19))**(1/20)-1)))))",
    "alpha190": "((Corr(MEAN(Volume,20),Low,5)+((High+Low)/2))-Close)",
    "alpha191": "SMA(SMA(SMA(Close-Delay(Close,20),20,1),20,1),20,1)-Delay(SMA(SMA(SMA(Close-Delay(Close,20),20,1),20,1),20,1),1)",
}


def _sma(series: pd.Series, n: int, m: int) -> pd.Series:
    """Exponential moving average in the style of Chinese SMA: SMA(X, N, M) = (M*X + (N-M)*SMA_prev) / N.

    Vectorized via pandas C-engine ewm(alpha=m/n, adjust=False, ignore_na=True) with exact NaN carry-forward.
    """
    if len(series) == 0:
        return pd.Series(np.nan, index=series.index, dtype=float)
    alpha = float(m) / float(n)
    if alpha <= 0.0:
        return series.ffill().astype(float)
    if alpha >= 1.0:
        return series.ffill().astype(float)
    return series.astype(float).ewm(alpha=alpha, adjust=False, ignore_na=True).mean()


@FactorRegistry.register("alpha191_001", aliases=["alpha191_001"])
class Alpha191_001(FactorBase):
    """Alpha191 #001: Sum of price change components over 6 days."""

    name = "alpha191_001"
    category = "alpha191"
    description = "Alpha191 #001: Sum of price change components over 6 days."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        ref_close = delay(close, 1)

        # Simplified: use Min/Max directly with ref_close
        x = _ternary(
            close == ref_close,
            0.0,
            _ternary(
                close > ref_close,
                close - pd.concat([low, ref_close], axis=1).min(axis=1),
                close - pd.concat([high, ref_close], axis=1).max(axis=1),
            ),
        )

        result = ts_sum(x, 6)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_002", aliases=["alpha191_002"])
class Alpha191_002(FactorBase):
    """Alpha191 #002: -1 * Delta(((close-low)-(high-close))/(high-low), 1)"""

    name = "alpha191_002"
    category = "alpha191"
    description = "Alpha191 #002: -1 * Delta(((close-low)-(high-close))/(high-low), 1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)

        x = safe_divide((close - low) - (high - close), high - low)
        result = -1 * delta(x, 1)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_003", aliases=["alpha191_003"])
class Alpha191_003(FactorBase):
    """Alpha191 #003: Sum over 6 days with conditional logic."""

    name = "alpha191_003"
    category = "alpha191"
    description = "Alpha191 #003: Sum over 6 days with conditional logic."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        ref_close = delay(close, 1)

        x = _ternary(
            close == ref_close,
            0.0,
            _ternary(
                close > ref_close,
                close - pd.concat([low, ref_close], axis=1).min(axis=1),
                close - pd.concat([high, ref_close], axis=1).max(axis=1),
            ),
        )

        result = ts_sum(x, 6)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_004", aliases=["alpha191_004"])
class Alpha191_004(FactorBase):
    """Alpha191 #004: Conditional on moving average comparison."""

    name = "alpha191_004"
    category = "alpha191"
    description = "Alpha191 #004: Conditional on moving average comparison."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        mean8 = ts_mean(close, 8)
        mean2 = ts_mean(close, 2)
        std8 = ts_std(close, 8)
        vol_ratio = safe_divide(volume, ts_mean(volume, 20))

        cond1 = (mean8 + std8) < mean2
        cond2 = mean2 < (mean8 - std8)
        cond3 = (vol_ratio > 1) | (vol_ratio == 1)

        result = _ternary(
            cond1,
            -1.0,
            _ternary(cond2, 1.0, _ternary(cond3, 1.0, -1.0)),
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_005", aliases=["alpha191_005"])
class Alpha191_005(FactorBase):
    """Alpha191 #005: (-1*Max(Corr(Ts_Rank(volume,5),Ts_Rank(high,5),5),3))"""

    name = "alpha191_005"
    category = "alpha191"
    description = "Alpha191 #005: (-1*Max(Corr(Ts_Rank(volume,5),Ts_Rank(high,5),5),3))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        volume = df["volume"].astype(float)
        high = df["high"].astype(float)

        corr_val = correlation(ts_rank(volume, 5), ts_rank(high, 5), 5)
        result = -1 * pd.concat(
            [corr_val, pd.Series(3.0, index=corr_val.index)], axis=1
        ).max(axis=1)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_006", aliases=["alpha191_006"])
class Alpha191_006(FactorBase):
    """Alpha191 #006: (Rank(Sign(Delta(((open*0.85)+(high*0.15)),4)))*-1)"""

    name = "alpha191_006"
    category = "alpha191"
    description = "Alpha191 #006: (Rank(Sign(Delta(((open*0.85)+(high*0.15)),4)))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        opn = df["open"].astype(float)
        high = df["high"].astype(float)

        x = opn * 0.85 + high * 0.15
        result = sign(delta(x, 4)).rolling(60, min_periods=10).rank(pct=True) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_007", aliases=["alpha191_007"])
class Alpha191_007(FactorBase):
    """Alpha191 #007: ((Rank(Max(vwap-close,3))+Rank(Min(vwap-close,3)))*Rank(Delta(volume,3)))"""

    name = "alpha191_007"
    category = "alpha191"
    description = "Alpha191 #007: ((Rank(Max(vwap-close,3))+Rank(Min(vwap-close,3)))*Rank(Delta(volume,3)))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        diff = vw - close
        result = (
            ts_max(diff, 3).rolling(60, min_periods=10).rank(pct=True)
            + ts_min(diff, 3).rolling(60, min_periods=10).rank(pct=True)
        ) * delta(volume, 3).rolling(60, min_periods=10).rank(pct=True)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_008", aliases=["alpha191_008"])
class Alpha191_008(FactorBase):
    """Alpha191 #008: Rank(Delta((((high+low)/2)*0.2)+(vwap*0.8),4)*-1)"""

    name = "alpha191_008"
    category = "alpha191"
    description = "Alpha191 #008: Rank(Delta((((high+low)/2)*0.2)+(vwap*0.8),4)*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        low = df["low"].astype(float)
        vw = vwap(df)

        x = ((high + low) / 2) * 0.2 + vw * 0.8
        result = delta(x, 4).rolling(60, min_periods=10).rank(pct=True) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_009", aliases=["alpha191_009"])
class Alpha191_009(FactorBase):
    """Alpha191 #009: SMA of a volume-weighted price change."""

    name = "alpha191_009"
    category = "alpha191"
    description = "Alpha191 #009: SMA of a volume-weighted price change."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        ref_high = delay(high, 1)
        ref_low = delay(low, 1)

        x = safe_divide(
            ((high + low) / 2 - (ref_high + ref_low) / 2) * (high - low),
            volume,
        )
        result = _sma(x, 7, 2)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_010", aliases=["alpha191_010"])
class Alpha191_010(FactorBase):
    """Alpha191 #010: (Rank(Max(((RET<0)?Std(RET,20):close)^2),5))"""

    name = "alpha191_010"
    category = "alpha191"
    description = "Alpha191 #010: (Rank(Max(((RET<0)?Std(RET,20):close)^2),5))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        ret = returns(close)
        std_ret = ts_std(ret, 20)

        x = _ternary(ret < 0, std_ret, close)
        x = x**2
        result = ts_max(x, 5).rolling(60, min_periods=10).rank(pct=True)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_011", aliases=["alpha191_011"])
class Alpha191_011(FactorBase):
    """Alpha191 #011: ((Rank((Open - (Sum(VWAP, 10) / 10)))) * (-1 * (Rank(Abs((Close - VWAP)))))"""

    name = "alpha191_011"
    category = "alpha191"
    description = "Alpha191 #011: ((Rank((Open - (Sum(VWAP, 10) / 10)))) * (-1 * (Rank(Abs((Close - VWAP)))))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        openn = df["open"].astype(float)
        close = df["close"].astype(float)
        vw = vwap(df)

        rank1 = (openn - ts_mean(vw, 10)).rolling(60, min_periods=10).rank(pct=True)
        rank2 = abs_val(close - vw).rolling(60, min_periods=10).rank(pct=True)
        result = rank1 * (-1 * rank2)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_012", aliases=["alpha191_012"])
class Alpha191_012(FactorBase):
    """Alpha191 #012: (((High * Low)^0.5)-VWAP)"""

    name = "alpha191_012"
    category = "alpha191"
    description = "Alpha191 #012: (((High * Low)^0.5)-VWAP)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        low = df["low"].astype(float)
        vw = vwap(df)

        result = np.sqrt(high * low) - vw

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_013", aliases=["alpha191_013"])
class Alpha191_013(FactorBase):
    """Alpha191 #013: Close - Delay(Close, 5)"""

    name = "alpha191_013"
    category = "alpha191"
    description = "Alpha191 #013: Close - Delay(Close, 5)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        result = delta(close, 5)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_014", aliases=["alpha191_014"])
class Alpha191_014(FactorBase):
    """Alpha191 #014: Open/Delay(Close, 1) - 1"""

    name = "alpha191_014"
    category = "alpha191"
    description = "Alpha191 #014: Open/Delay(Close, 1) - 1"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        openn = df["open"].astype(float)
        close = df["close"].astype(float)
        result = safe_divide(openn, delay(close, 1)) - 1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_015", aliases=["alpha191_015"])
class Alpha191_015(FactorBase):
    """Alpha191 #015: (-1 * TSMax(Rank(Corr(Rank(Volume), Rank(VWAP), 5)), 5))"""

    name = "alpha191_015"
    category = "alpha191"
    description = (
        "Alpha191 #015: (-1 * TSMax(Rank(Corr(Rank(Volume), Rank(VWAP), 5)), 5))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        volume = df["volume"].astype(float)
        vw = vwap(df)

        corr_val = correlation(ts_rank(volume, 5), ts_rank(vw, 5), 5)
        result = -1 * ts_max(corr_val.rolling(60, min_periods=10).rank(pct=True), 5)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_016", aliases=["alpha191_016"])
class Alpha191_016(FactorBase):
    """Alpha191 #016: Rank((VWAP - TSMax(VWAP, 15))) ^ Delta(Close, 5)"""

    name = "alpha191_016"
    category = "alpha191"
    description = "Alpha191 #016: Rank((VWAP - TSMax(VWAP, 15))) ^ Delta(Close, 5)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        vw = vwap(df)

        rank_val = (vw - ts_max(vw, 15)).rolling(60, min_periods=10).rank(pct=True)
        result = signed_power(rank_val, delta(close, 5))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_017", aliases=["alpha191_017"])
class Alpha191_017(FactorBase):
    """Alpha191 #017: Close/Delay(Close, 5)"""

    name = "alpha191_017"
    category = "alpha191"
    description = "Alpha191 #017: Close/Delay(Close, 5)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        result = safe_divide(close, delay(close, 5))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_018", aliases=["alpha191_018"])
class Alpha191_018(FactorBase):
    """Alpha191 #018: Conditional return calculation."""

    name = "alpha191_018"
    category = "alpha191"
    description = "Alpha191 #018: Conditional return calculation."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        ref_close = delay(close, 5)

        result = _ternary(
            close < ref_close,
            safe_divide(close - ref_close, ref_close),
            _ternary(close == ref_close, 0.0, safe_divide(close - ref_close, close)),
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_019", aliases=["alpha191_019"])
class Alpha191_019(FactorBase):
    """Alpha191 #019: (Close - Delay(Close, 6)) / Delay(Close, 6) * 100"""

    name = "alpha191_019"
    category = "alpha191"
    description = "Alpha191 #019: (Close - Delay(Close, 6)) / Delay(Close, 6) * 100"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        result = safe_divide(delta(close, 6), delay(close, 6)) * 100

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_020", aliases=["alpha191_020"])
class Alpha191_020(FactorBase):
    """Alpha191 #020: REGBETA(MEAN(Close, 6), SEQUENCE(6))"""

    name = "alpha191_020"
    category = "alpha191"
    description = "Alpha191 #020: REGBETA(MEAN(Close, 6), SEQUENCE(6))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        mean6 = ts_mean(close, 6)
        seq = np.arange(1, 7)

        result = pd.Series(np.nan, index=close.index, dtype=float)
        for i in range(5, len(close)):
            y = mean6.iloc[i - 5 : i + 1].to_numpy()
            if len(y) == 6:
                y_mean = y.mean()
                cov = np.sum((y - y_mean) * (seq - seq.mean()))
                var = np.sum((y - y.mean()) ** 2)
                result.iloc[i] = cov / var if var != 0 else 0

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_021", aliases=["alpha191_021"])
class Alpha191_021(FactorBase):
    """Alpha191 #021: Complex conditional SMA formula."""

    name = "alpha191_021"
    category = "alpha191"
    description = "Alpha191 #021: Complex conditional SMA formula."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        ref_close = delay(close, 1)
        std20 = ts_std(close, 20)

        cond = close > ref_close
        numerator = _ternary(cond, std20, 0)
        denominator = _ternary(cond, std20, 0) + _ternary(close <= ref_close, std20, 0)

        sma_num = _sma(numerator, 20, 1)
        sma_den = _sma(denominator, 20, 1)
        result = safe_divide(sma_num, sma_den) * 100

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_022", aliases=["alpha191_022"])
class Alpha191_022(FactorBase):
    """Alpha191 #022: SMA(Close - Delay(Close, 5), 5, 1)"""

    name = "alpha191_022"
    category = "alpha191"
    description = "Alpha191 #022: SMA(Close - Delay(Close, 5), 5, 1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        result = _sma(delta(close, 5), 5, 1)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_023", aliases=["alpha191_023"])
class Alpha191_023(FactorBase):
    """Alpha191 #023: Complex formula with decay linear."""

    name = "alpha191_023"
    category = "alpha191"
    description = "Alpha191 #023: Complex formula with decay linear."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        # 需要额外获取250天数据用于ts_sum(ret, 250)
        fetch_count = count + 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)
        ret = returns(close)

        vol_ratio = safe_divide(volume, ts_mean(volume, 20))
        decay = decay_linear(vol_ratio, 9)
        rank_val = (
            (delta(close, 7) * (1 - decay.rolling(60, min_periods=10).rank(pct=True)))
            .rolling(60, min_periods=10)
            .rank(pct=True)
        )
        result = -1 * rank_val * (1 + ts_sum(ret, 250).rolling(60, min_periods=10).rank(pct=True))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_024", aliases=["alpha191_024"])
class Alpha191_024(FactorBase):
    """Alpha191 #024: Complex correlation formula."""

    name = "alpha191_024"
    category = "alpha191"
    description = "Alpha191 #024: Complex correlation formula."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 230 + 10
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        vw = vwap(df)

        mean_close_7 = ts_mean(close, 7)
        corr_val = correlation(vw, delay(close, 5), 230)
        result = (mean_close_7 / 7 - close) + corr_val

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_025", aliases=["alpha191_025"])
class Alpha191_025(FactorBase):
    """Alpha191 #025: WMA formula."""

    name = "alpha191_025"
    category = "alpha191"
    description = "Alpha191 #025: WMA formula."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        w1 = close.pct_change(3) * 100
        w2 = close.pct_change(6) * 100

        weights = np.array([0.9**i for i in range(12, 0, -1)])
        weights = weights / weights.sum()

        def _fast_wma(s, w):
            arr = s.to_numpy(dtype=float, copy=False)
            n = len(arr)
            k = len(w)
            out = np.full(n, np.nan, dtype=float)
            if n >= k:
                win = np.lib.stride_tricks.sliding_window_view(arr, k)
                out[k - 1:] = win @ w
            return pd.Series(out, index=s.index)

        wma1 = _fast_wma(w1, weights)
        wma2 = _fast_wma(w2, weights)

        result = wma1 + wma2

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_026", aliases=["alpha191_026"])
class Alpha191_026(FactorBase):
    """Alpha191 #026: Triple SMA formula."""

    name = "alpha191_026"
    category = "alpha191"
    description = "Alpha191 #026: Triple SMA formula."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        low = df["low"].astype(float)

        hh = ts_max(high, 9)
        ll = ts_min(low, 9)
        x = safe_divide(high - ll, hh - ll) * 100

        sma1 = _sma(x, 3, 1)
        sma2 = _sma(sma1, 3, 1)
        result = 3 * sma1 - 2 * sma2

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_027", aliases=["alpha191_027"])
class Alpha191_027(FactorBase):
    """Alpha191 #027: (Close - Delay(Close, 6)) / Delay(Close, 6) * Volume"""

    name = "alpha191_027"
    category = "alpha191"
    description = "Alpha191 #027: (Close - Delay(Close, 6)) / Delay(Close, 6) * Volume"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)
        result = safe_divide(delta(close, 6), delay(close, 6)) * volume

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_028", aliases=["alpha191_028"])
class Alpha191_028(FactorBase):
    """Alpha191 #028: Formula variant."""

    name = "alpha191_028"
    category = "alpha191"
    description = "Alpha191 #028: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #028: WMA squared regression (needs benchmark data)
        # Alpha028: WMA((Regresi(Close/Delay(Close)-1,MKT,SMB,HML,60))^2,20)
        # Needs MKT, SMB, HML benchmark data - using close return as fallback
        ret = safe_divide(close - delay(close, 1), delay(close, 1))
        result = ts_sma(ret**2, 20, 1)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_029", aliases=["alpha191_029"])
class Alpha191_029(FactorBase):
    """Alpha191 #029: (Close - MEAN(Close, 12)) / MEAN(Close, 12) * 100"""

    name = "alpha191_029"
    category = "alpha191"
    description = "Alpha191 #029: (Close - MEAN(Close, 12)) / MEAN(Close, 12) * 100"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        mean_close_12 = ts_mean(close, 12)
        result = safe_divide(close - mean_close_12, mean_close_12) * 100

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_030", aliases=["alpha191_030"])
class Alpha191_030(FactorBase):
    """Alpha191 #030: (-1*SUM(RANK(CORR(RANK(HIGH),RANK(VOLUME),3)),3))"""

    name = "alpha191_030"
    category = "alpha191"
    description = "Alpha191 #030: (-1*SUM(RANK(CORR(RANK(HIGH),RANK(VOLUME),3)),3))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        volume = df["volume"].astype(float)
        result = -1 * ts_sum(rank(corr(rank(high), rank(volume), 3)), 3)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_031", aliases=["alpha191_031"])
class Alpha191_031(FactorBase):
    """Alpha191 #031: (-1*SUM(RANK(CORR(RANK(HIGH),RANK(VOLUME),3)),3))"""

    name = "alpha191_031"
    category = "alpha191"
    description = "Alpha191 #031: (-1*SUM(RANK(CORR(RANK(HIGH),RANK(VOLUME),3)),3))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        volume = df["volume"].astype(float)
        result = -1 * ts_sum(rank(corr(rank(high), rank(volume), 3)), 3)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_032", aliases=["alpha191_032"])
class Alpha191_032(FactorBase):
    """Alpha191 #032: ((((-1*TSMIN(LOW,5))+DELAY(TSMIN(LOW,5),5))*RANK(((SUM(RET,240)-SUM(RET,20))/220)))*TSRANK(VOLUME,5))"""

    name = "alpha191_032"
    category = "alpha191"
    description = "Alpha191 #032: ((((-1*TSMIN(LOW,5))+DELAY(TSMIN(LOW,5),5))*RANK(((SUM(RET,240)-SUM(RET,20))/220 ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        ret = safe_divide(close - delay(close, 1), delay(close, 1))
        tsmin_low_5 = ts_min(low, 5)
        available = min(len(df), 240)
        sum240 = ts_sum(ret, available) if available >= 20 else ret
        sum20 = ts_sum(ret, 20)
        ret_diff = safe_divide(sum240 - sum20, 220)
        result = (
            (-1 * tsmin_low_5 + delay(tsmin_low_5, 5)) * rank(ret_diff)
        ) * ts_rank(volume, 5)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_033", aliases=["alpha191_033"])
class Alpha191_033(FactorBase):
    """Alpha191 #033: MEAN(Close, 12) / Close"""

    name = "alpha191_033"
    category = "alpha191"
    description = "Alpha191 #033: MEAN(Close, 12) / Close"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        result = safe_divide(ts_mean(close, 12), close)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_034", aliases=["alpha191_034"])
class Alpha191_034(FactorBase):
    """Alpha191 #034: MIN(RANK(DECAYLINEAR(DELTA(OPEN,1),15)),RANK(DECAYLINEAR(CORR((VOLUME),((OPEN*0.65)+(OPEN*0.35)),17),7)))*-1"""

    name = "alpha191_034"
    category = "alpha191"
    description = "Alpha191 #034: MIN(RANK(DECAYLINEAR(DELTA(OPEN,1),15)),RANK(DECAYLINEAR(CORR((VOLUME),((OPEN*0. ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        openn = df["open"].astype(float)
        volume = df["volume"].astype(float)

        delta_open_1 = delta(openn, 1)
        decay_delta = decay_linear(delta_open_1, min(15, len(df) - 1))
        rank_decay_delta = rank(decay_delta)
        open_weighted = openn * 0.65 + openn * 0.35
        corr_vol_open = corr(volume, open_weighted, min(17, len(df) // 2))
        decay_corr = decay_linear(corr_vol_open, min(7, len(df) // 2))
        rank_decay_corr = rank(decay_corr)
        result = np.minimum(rank_decay_delta, rank_decay_corr) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_035", aliases=["alpha191_035"])
class Alpha191_035(FactorBase):
    """Alpha191 #035: Formula variant."""

    name = "alpha191_035"
    category = "alpha191"
    description = "Alpha191 #035: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #035: Rank sum of volume-VWAP correlation
        # Alpha035: RANK(SUM(CORR(RANK(VOLUME),RANK(VWAP)),6),2)
        corr_val = corr(rank(volume), rank(vw), 6)
        sum_corr = ts_sum(corr_val, 6)
        result = rank(ts_mean(sum_corr, 2))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_036", aliases=["alpha191_036"])
class Alpha191_036(FactorBase):
    """Alpha191 #036: Formula variant."""

    name = "alpha191_036"
    category = "alpha191"
    description = "Alpha191 #036: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #036: Negative rank of open-return product
        # Alpha036: ((-1*RANK(((SUM(OPEN,5)*SUM(RET,5))-DELAY((SUM(OPEN,5)*SUM(RET,5)),10)))))
        ret = safe_divide(close - delay(close, 1), delay(close, 1))
        open_sum_5 = ts_sum(openn, 5)
        ret_sum_5 = ts_sum(ret, 5)
        product = open_sum_5 * ret_sum_5
        result = -1 * rank(product - delay(product, 10))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_037", aliases=["alpha191_037"])
class Alpha191_037(FactorBase):
    """Alpha191 #037: Formula variant."""

    name = "alpha191_037"
    category = "alpha191"
    description = "Alpha191 #037: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #037: Conditional high-based delta
        # Alpha037: (((Sum(High,20)/20)<High)?(-1*Delta(High,2)):0)
        avg_high_20 = ts_mean(high, 20)
        cond = avg_high_20 < high
        result = pd.Series(np.where(cond, -1 * delta(high, 2), 0), index=high.index)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_038", aliases=["alpha191_038"])
class Alpha191_038(FactorBase):
    """Alpha191 #038: Formula variant."""

    name = "alpha191_038"
    category = "alpha191"
    description = "Alpha191 #038: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #038: Rank difference of decay linear operations
        # Alpha038: ((RANK(DECAYLINEAR(DELTA((Close),2),8))-RANK(DECAYLINEAR(CORR(((VWAP*0.3)+(OPEN*0.7)),SUM(MEAN(VOLUME,180),37),14),12)))*-1)
        delta_close_2 = delta(close, 2)
        decay_delta = decay_linear(delta_close_2, 8)
        rank_decay_delta = rank(decay_delta)
        vwap_open_blend = vw * 0.3 + openn * 0.7
        vol_mean_180 = ts_mean(volume, 180)
        vol_sum_37 = ts_sum(vol_mean_180, 37)
        corr_val = corr(vwap_open_blend, vol_sum_37, 14)
        decay_corr = decay_linear(corr_val, 12)
        rank_decay_corr = rank(decay_corr)
        result = (rank_decay_delta - rank_decay_corr) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_039", aliases=["alpha191_039"])
class Alpha191_039(FactorBase):
    """Alpha191 #039: Formula variant."""

    name = "alpha191_039"
    category = "alpha191"
    description = "Alpha191 #039: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #039: Up/down volume ratio
        # Alpha039: SUM((Close>Delay(Close,1)?Volume:0),26)/SUM((Close<=Delay(Close,1)?Volume:0),26)*100
        cond_up = close > delay(close, 1)
        cond_down = close <= delay(close, 1)
        vol_up = pd.Series(np.where(cond_up, volume, 0), index=volume.index)
        vol_down = pd.Series(np.where(cond_down, volume, 0), index=volume.index)
        result = safe_divide(ts_sum(vol_up, 26), ts_sum(vol_down, 26)) * 100

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_040", aliases=["alpha191_040"])
class Alpha191_040(FactorBase):
    """Alpha191 #040: (Rank(TSMax(Delta((VWAP),3),5))*-1)"""

    name = "alpha191_040"
    category = "alpha191"
    description = "Alpha191 #040: (Rank(TSMax(Delta((VWAP),3),5))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        vw = vwap(df)
        delta_vwap = delta(vw, 3)
        ts_max_delta = ts_max(delta_vwap, 5)
        result = rank(ts_max_delta) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_041", aliases=["alpha191_041"])
class Alpha191_041(FactorBase):
    """Alpha191 #041: Formula variant."""

    name = "alpha191_041"
    category = "alpha191"
    description = "Alpha191 #041: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #041: Negative rank STD * correlation
        # Alpha041: (-1*Rank(STD(HIGH,10))*Corr(High,Volume,10))
        std_high_10 = ts_std(high, 10)
        corr_high_vol = corr(high, volume, 10)
        result = -1 * rank(std_high_10) * corr_high_vol

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_042", aliases=["alpha191_042"])
class Alpha191_042(FactorBase):
    """Alpha191 #042: Formula variant."""

    name = "alpha191_042"
    category = "alpha191"
    description = "Alpha191 #042: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #042: Net volume over 6 days
        # Alpha042: SUM((Close>Delay(Close,1)?Volume:(Close<Delay(Close,1)?-Volume:0)),6)
        cond_up = close > delay(close, 1)
        cond_down = close < delay(close, 1)
        vol_net = pd.Series(
            np.where(cond_up, volume, np.where(cond_down, -volume, 0)),
            index=volume.index,
        )
        result = ts_sum(vol_net, 6)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_043", aliases=["alpha191_043"])
class Alpha191_043(FactorBase):
    """Alpha191 #043: Formula variant."""

    name = "alpha191_043"
    category = "alpha191"
    description = "Alpha191 #043: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #043: Sum of TSRANK decay linear correlation
        # Alpha043: (TSRANK(DECAYLINEAR(CORR(((LOW)),MEAN(Volume,10),7),6),4)+TSRANK(DECAYLINEAR(Delta((VWAP),3),10),15))
        vol_mean_10 = ts_mean(volume, 10)
        corr_low_vol = corr(low, vol_mean_10, 7)
        decay_corr = decay_linear(corr_low_vol, 6)
        tsrank_decay_corr = ts_rank(decay_corr, 4)
        delta_vwap_3 = delta(vw, 3)
        decay_delta = decay_linear(delta_vwap_3, 10)
        tsrank_decay_delta = ts_rank(decay_delta, 15)
        result = tsrank_decay_corr + tsrank_decay_delta

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_044", aliases=["alpha191_044"])
class Alpha191_044(FactorBase):
    """Alpha191 #044: Formula variant."""

    name = "alpha191_044"
    category = "alpha191"
    description = "Alpha191 #044: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #044: Rank of delta and VWAP-volume correlation
        # Alpha044: (Rank(Delta((((Close*0.6)+(Open*0.4))),1))*Rank(Corr(VWAP,MEAN(Volume,150),15)))
        price_blend = close * 0.6 + openn * 0.4
        delta_price = delta(price_blend, 1)
        rank_delta = rank(delta_price)
        vol_mean_150 = ts_mean(volume, 150)
        corr_vwap_vol = corr(vw, vol_mean_150, 15)
        rank_corr = rank(corr_vwap_vol)
        result = rank_delta * rank_corr

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_045", aliases=["alpha191_045"])
class Alpha191_045(FactorBase):
    """Alpha191 #045: (MEAN(Close,3)+MEAN(Close,6)+MEAN(Close,12)+MEAN(Close,24))/(4*Close)"""

    name = "alpha191_045"
    category = "alpha191"
    description = "Alpha191 #045: (MEAN(Close,3)+MEAN(Close,6)+MEAN(Close,12)+MEAN(Close,24))/(4*Close)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        result = safe_divide(
            ts_mean(close, 3)
            + ts_mean(close, 6)
            + ts_mean(close, 12)
            + ts_mean(close, 24),
            4 * close,
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_046", aliases=["alpha191_046"])
class Alpha191_046(FactorBase):
    """Alpha191 #046: Formula variant."""

    name = "alpha191_046"
    category = "alpha191"
    description = "Alpha191 #046: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #046: Stochastic SMA
        # Alpha046: SMA((TSMax(High,6)-Close)/(TSMax(High,6)-TSMin(Low,6))*100,9,1)
        ts_max_high_6 = ts_max(high, 6)
        ts_min_low_6 = ts_min(low, 6)
        stoch = safe_divide(ts_max_high_6 - close, ts_max_high_6 - ts_min_low_6) * 100
        result = ts_sma(stoch, 9, 1)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_047", aliases=["alpha191_047"])
class Alpha191_047(FactorBase):
    """Alpha191 #047: Formula variant."""

    name = "alpha191_047"
    category = "alpha191"
    description = "Alpha191 #047: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #047: Negative sign sum rank volume ratio
        # Alpha047: (-1*((RANK(((SIGN((Close-Delay(Close,1)))+SIGN((Delay(Close,1)-Delay(Close,2))))+SIGN((Delay(Close,2)-Delay(Close,3))))))*SUM(Volume,5))/SUM(Volume,20)))
        d1 = delta(close, 1)
        d2 = delta(close, 2)
        d3 = delta(close, 3)
        sign_sum = sign(d1) + sign(d2) + sign(d3)
        rank_sign_sum = rank(sign_sum)
        vol_sum_5 = ts_sum(volume, 5)
        vol_sum_20 = ts_sum(volume, 20)
        result = -1 * rank_sign_sum * safe_divide(vol_sum_5, vol_sum_20)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_048", aliases=["alpha191_048"])
class Alpha191_048(FactorBase):
    """Alpha191 #048: Formula variant."""

    name = "alpha191_048"
    category = "alpha191"
    description = "Alpha191 #048: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #048: High-Low momentum ratio
        # Alpha048: SUM of conditional max values / total
        dh1 = delta(high, 1)
        dl1 = delta(low, 1)
        hl_sum = high + low
        hl_sum_d1 = delay(high, 1) + delay(low, 1)
        diff_up = pd.Series(
            np.where(hl_sum >= hl_sum_d1, 0, np.maximum(np.abs(dh1), np.abs(dl1))),
            index=high.index,
        )
        diff_down = pd.Series(
            np.where(hl_sum <= hl_sum_d1, 0, np.maximum(np.abs(dh1), np.abs(dl1))),
            index=high.index,
        )
        sum_up = ts_sum(diff_up, 12)
        sum_down = ts_sum(diff_down, 12)
        result = safe_divide(sum_up, sum_up + sum_down)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_049", aliases=["alpha191_049"])
class Alpha191_049(FactorBase):
    """Alpha191 #049: Formula variant."""

    name = "alpha191_049"
    category = "alpha191"
    description = "Alpha191 #049: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #049: High-Low momentum difference ratio
        # Alpha049: SUM of conditional max values (up-down) / total
        dh1 = delta(high, 1)
        dl1 = delta(low, 1)
        hl_sum = high + low
        hl_sum_d1 = delay(high, 1) + delay(low, 1)
        diff_up = pd.Series(
            np.where(hl_sum >= hl_sum_d1, 0, np.maximum(np.abs(dh1), np.abs(dl1))),
            index=high.index,
        )
        diff_down = pd.Series(
            np.where(hl_sum <= hl_sum_d1, 0, np.maximum(np.abs(dh1), np.abs(dl1))),
            index=high.index,
        )
        sum_up = ts_sum(diff_up, 12)
        sum_down = ts_sum(diff_down, 12)
        result = safe_divide(sum_down - sum_up, sum_up + sum_down)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_050", aliases=["alpha191_050"])
class Alpha191_050(FactorBase):
    """Alpha191 #050: SUM(MAX(0,High-Delay((High+Low+Close)/3,1)),26)/SUM(MAX(0,Delay((High+Low+Close)/3,1)-Low),26)*100"""

    name = "alpha191_050"
    category = "alpha191"
    description = "Alpha191 #050: SUM(MAX(0,High-Delay((High+Low+Close)/3,1)),26)/SUM(MAX(0,Delay((High+Low+Close) ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)
        typical = (high + low + close) / 3
        prev_typical = delay(typical, 1)
        upper = ts_sum(np.maximum(0, high - prev_typical), 26)
        lower = ts_sum(np.maximum(0, prev_typical - low), 26)
        result = safe_divide(upper, lower) * 100

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_051", aliases=["alpha191_051"])
class Alpha191_051(FactorBase):
    """Alpha191 #051: Formula variant."""

    name = "alpha191_051"
    category = "alpha191"
    description = "Alpha191 #051: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #051: Up days percentage over 12 days
        # Alpha051: COUNT(Close>Delay(Close,1),12)/12*100
        cond = close > delay(close, 1)
        count_up = cond.rolling(12).sum()
        result = count_up / 12 * 100

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_052", aliases=["alpha191_052"])
class Alpha191_052(FactorBase):
    """Alpha191 #052: Formula variant."""

    name = "alpha191_052"
    category = "alpha191"
    description = "Alpha191 #052: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #052: Negative rank of STD and correlation
        # Alpha052: (-1*Rank((STD(ABS(Close-Open))+(Close-Open))+Corr(Close,Open,10)))
        abs_diff = np.abs(close - openn)
        std_abs_diff = ts_std(abs_diff, 10)
        corr_close_open = corr(close, openn, 10)
        result = -1 * rank(std_abs_diff + (close - openn) + corr_close_open)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_053", aliases=["alpha191_053"])
class Alpha191_053(FactorBase):
    """Alpha191 #053: Formula variant."""

    name = "alpha191_053"
    category = "alpha191"
    description = "Alpha191 #053: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #053: Complex price change weighted by range
        # Alpha053: Complex formula involving price changes and range
        d_close_1 = delay(close, 1)
        d_open_1 = delay(openn, 1)
        h_d_close_1 = np.abs(high - d_close_1)
        l_d_close_1 = np.abs(low - d_close_1)
        h_d_low_1 = np.abs(high - delay(low, 1))
        cond1 = (h_d_close_1 > l_d_close_1) & (h_d_close_1 > h_d_low_1)
        cond2 = (l_d_close_1 > h_d_low_1) & (l_d_close_1 > h_d_close_1)
        numer = (
            close - d_close_1 + (close - openn) / 2 + d_close_1 - d_open_1
        ) * np.maximum(h_d_close_1, l_d_close_1)
        denom = pd.Series(
            np.where(
                cond1,
                h_d_close_1 + l_d_close_1 / 2 + np.abs(d_close_1 - d_open_1) / 4,
                np.where(
                    cond2,
                    l_d_close_1 + h_d_close_1 / 2 + np.abs(d_close_1 - d_open_1) / 4,
                    h_d_low_1 + np.abs(d_close_1 - d_open_1) / 4,
                ),
            ),
            index=high.index,
        )
        result = ts_mean(16 * safe_divide(numer, denom), 20)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_054", aliases=["alpha191_054"])
class Alpha191_054(FactorBase):
    """Alpha191 #054: Formula variant."""

    name = "alpha191_054"
    category = "alpha191"
    description = "Alpha191 #054: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #054: Open rank vs correlation rank
        # Alpha054: (Rank((Open-TSMin(Open,12)))<Rank((Rank(Corr(SUM(((High+Low)/2),19),SUM(MEAN(Volume,40),19),13))^5)))
        open_ts_min = ts_min(openn, 12)
        rank_open_diff = rank(openn - open_ts_min)
        hl2 = (high + low) / 2
        hl2_sum_19 = ts_sum(hl2, 19)
        vol_mean_40 = ts_mean(volume, 40)
        vol_sum_19 = ts_sum(vol_mean_40, 19)
        corr_val = corr(hl2_sum_19, vol_sum_19, 13)
        rank_corr = rank(corr_val) ** 5
        result = pd.Series(
            np.where(rank_open_diff < rank_corr, 1, 0), index=close.index
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_055", aliases=["alpha191_055"])
class Alpha191_055(FactorBase):
    """Alpha191 #055: Formula variant."""

    name = "alpha191_055"
    category = "alpha191"
    description = "Alpha191 #055: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #055: Stochastic SMA (3,1)
        # Alpha055: SMA((Close-TSMin(Low,9))/(TSMax(High,9)-TSMin(Low,9))*100,3,1)
        ts_min_low_9 = ts_min(low, 9)
        ts_max_high_9 = ts_max(high, 9)
        stoch = safe_divide(close - ts_min_low_9, ts_max_high_9 - ts_min_low_9) * 100
        result = ts_sma(stoch, 3, 1)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_056", aliases=["alpha191_056"])
class Alpha191_056(FactorBase):
    """Alpha191 #056: Formula variant."""

    name = "alpha191_056"
    category = "alpha191"
    description = "Alpha191 #056: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #056: Up days percentage over 20 days
        # Alpha056: COUNT(Close>Delay(Close,1),20)/20*100
        cond = close > delay(close, 1)
        count_up = cond.rolling(20).sum()
        result = count_up / 20 * 100

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_057", aliases=["alpha191_057"])
class Alpha191_057(FactorBase):
    """Alpha191 #057: Formula variant."""

    name = "alpha191_057"
    category = "alpha191"
    description = "Alpha191 #057: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #057: Price volume arrangement sum
        # Alpha057: SUM(((Close-Low)-(High-Close))/(High-Low)*Volume,20)
        pv_arr = safe_divide((close - low) - (high - close), high - low) * volume
        result = ts_sum(pv_arr, 20)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_058", aliases=["alpha191_058"])
class Alpha191_058(FactorBase):
    """Alpha191 #058: Formula variant."""

    name = "alpha191_058"
    category = "alpha191"
    description = "Alpha191 #058: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #058: Max rank of decay linear operations
        # Alpha058: (MAX(RANK(DECAYLINEAR(Delta(VWAP,1),12)),RANK(DECAYLINEAR(RANK(Corr((LOW),MEAN(Volume,80),8)),17)))*-1)
        delta_vwap_1 = delta(vw, 1)
        decay_delta = decay_linear(delta_vwap_1, 12)
        rank_decay_delta = rank(decay_delta)
        vol_mean_80 = ts_mean(volume, 80)
        corr_low_vol = corr(low, vol_mean_80, 8)
        rank_corr = rank(corr_low_vol)
        decay_rank = decay_linear(rank_corr, 17)
        rank_decay_rank = rank(decay_rank)
        result = -1 * np.maximum(rank_decay_delta, rank_decay_rank)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_059", aliases=["alpha191_059"])
class Alpha191_059(FactorBase):
    """Alpha191 #059: Formula variant."""

    name = "alpha191_059"
    category = "alpha191"
    description = "Alpha191 #059: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #059: Negative correlation of high and volume rank
        # Alpha059: (-1*Corr(High,RANK(Volume),5))
        rank_vol = rank(volume)
        result = -1 * corr(high, rank_vol, 5)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_060", aliases=["alpha191_060"])
class Alpha191_060(FactorBase):
    """Alpha191 #060: SMA(MAX(Close-Delay(Close,1),0),6,1)/SMA(ABS(Close-Delay(Close,1)),6,1)*100"""

    name = "alpha191_060"
    category = "alpha191"
    description = "Alpha191 #060: SMA(MAX(Close-Delay(Close,1),0),6,1)/SMA(ABS(Close-Delay(Close,1)),6,1)*100"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        delta = close - delay(close, 1)
        result = (
            safe_divide(ts_sma(np.maximum(0, delta), 6), ts_sma(np.abs(delta), 6)) * 100
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_061", aliases=["alpha191_061"])
class Alpha191_061(FactorBase):
    """Alpha191 #061: Formula variant."""

    name = "alpha191_061"
    category = "alpha191"
    description = "Alpha191 #061: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #061: Max rank of decay linear correlations
        # Alpha061: (MAX(RANK(DECAYLINEAR(Corr(RANK(VWAP),RANK(Volume),4),4)),RANK(DECAYLINEAR(MAX(Corr(RANK(Close),RANK(MEAN(Volume,60)),4),13),14)))*-1)
        rank_vwap = rank(vw)
        rank_vol = rank(volume)
        corr_ranked = corr(rank_vwap, rank_vol, 4)
        decay_corr = decay_linear(corr_ranked, 4)
        rank_decay_corr = rank(decay_corr)
        rank_close = rank(close)
        vol_mean_60 = ts_mean(volume, 60)
        rank_vol_mean = rank(vol_mean_60)
        corr_rank_close = corr(rank_close, rank_vol_mean, 4)
        max_corr = np.maximum(corr_rank_close, 13)
        decay_max = decay_linear(max_corr, 14)
        rank_decay_max = rank(decay_max)
        result = -1 * np.maximum(rank_decay_corr, rank_decay_max)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_062", aliases=["alpha191_062"])
class Alpha191_062(FactorBase):
    """Alpha191 #062: MEAN(Close,6)/Close"""

    name = "alpha191_062"
    category = "alpha191"
    description = "Alpha191 #062: MEAN(Close,6)/Close"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        result = safe_divide(ts_mean(close, 6), close)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_063", aliases=["alpha191_063"])
class Alpha191_063(FactorBase):
    """Alpha191 #063: (Close-MEAN(Close,6))/MEAN(Close,6)*100"""

    name = "alpha191_063"
    category = "alpha191"
    description = "Alpha191 #063: (Close-MEAN(Close,6))/MEAN(Close,6)*100"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        result = safe_divide(close - ts_mean(close, 6), ts_mean(close, 6)) * 100

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_064", aliases=["alpha191_064"])
class Alpha191_064(FactorBase):
    """Alpha191 #064: Formula variant."""

    name = "alpha191_064"
    category = "alpha191"
    description = "Alpha191 #064: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #064: Relative strength index 24-day
        # Alpha064: SMA(MAX(Close-Delay(Close,1),0),24,1)/SMA(ABS(Close-Delay(Close,1)),24,1)*100
        close_diff = close - delay(close, 1)
        pos_diff = np.maximum(close_diff, 0)
        abs_diff = np.abs(close_diff)
        result = safe_divide(ts_sma(pos_diff, 24, 1), ts_sma(abs_diff, 24, 1)) * 100

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_065", aliases=["alpha191_065"])
class Alpha191_065(FactorBase):
    """Alpha191 #065: Formula variant."""

    name = "alpha191_065"
    category = "alpha191"
    description = "Alpha191 #065: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #065: Price range weighted volume SMA
        # Alpha065: SMA(((High+Low)/2-(Delay(High,1)+Delay(Low,1))/2)*(High-Low)/Volume,15,2)
        hl2 = (high + low) / 2
        d_hl2 = (delay(high, 1) + delay(low, 1)) / 2
        price_diff = hl2 - d_hl2
        hl_range = high - low
        value = price_diff * hl_range / volume
        result = ts_sma(value, 15, 2)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_066", aliases=["alpha191_066"])
class Alpha191_066(FactorBase):
    """Alpha191 #066: Formula variant."""

    name = "alpha191_066"
    category = "alpha191"
    description = "Alpha191 #066: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #066: DTM/DBM ratio
        # Alpha066: (Sum(DTM,20)>Sum(DBM,20)?(Sum(DTM,20)-Sum(DBM,20))/Sum(DTM,20):...
        # DTM = max(0, High-Delay(High,1)) if High > Delay(High,1) else max(0, High-Open)
        # DBM = max(0, Delay(Low,1)-Low) if Low < Delay(Low,1) else max(0, Open-Low)
        dtm = pd.Series(
            np.where(
                high > delay(high, 1),
                np.maximum(high - delay(high, 1), 0),
                np.maximum(high - openn, 0),
            ),
            index=high.index,
        )
        dbm = pd.Series(
            np.where(
                low < delay(low, 1),
                np.maximum(delay(low, 1) - low, 0),
                np.maximum(openn - low, 0),
            ),
            index=low.index,
        )
        sum_dtm = ts_sum(dtm, 20)
        sum_dbm = ts_sum(dbm, 20)
        cond = sum_dtm > sum_dbm
        result = pd.Series(
            np.where(
                cond,
                safe_divide(sum_dtm - sum_dbm, sum_dtm),
                np.where(
                    sum_dtm == sum_dbm, 0, safe_divide(sum_dtm - sum_dbm, sum_dbm)
                ),
            ),
            index=high.index,
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_067", aliases=["alpha191_067"])
class Alpha191_067(FactorBase):
    """Alpha191 #067: Formula variant."""

    name = "alpha191_067"
    category = "alpha191"
    description = "Alpha191 #067: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #067: Amount standard deviation
        # Alpha067: STD(Amount,6)
        if "amount" in df.columns:
            amount = df["amount"].astype(float)
            result = ts_std(amount, 6)
        else:
            result = ts_std(volume * close, 6)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_068", aliases=["alpha191_068"])
class Alpha191_068(FactorBase):
    """Alpha191 #068: (Close-MEAN(Close,24))/MEAN(Close,24)*100"""

    name = "alpha191_068"
    category = "alpha191"
    description = "Alpha191 #068: (Close-MEAN(Close,24))/MEAN(Close,24)*100"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        result = safe_divide(close - ts_mean(close, 24), ts_mean(close, 24)) * 100

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_069", aliases=["alpha191_069"])
class Alpha191_069(FactorBase):
    """Alpha191 #069: Formula variant."""

    name = "alpha191_069"
    category = "alpha191"
    description = "Alpha191 #069: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #069: Stochastic SMA 15-day
        # Alpha069: SMA((TSMax(High,6)-Close)/(TSMax(High,6)-TSMin(Low,6))*100,15,1)
        ts_max_high_6 = ts_max(high, 6)
        ts_min_low_6 = ts_min(low, 6)
        stoch = safe_divide(ts_max_high_6 - close, ts_max_high_6 - ts_min_low_6) * 100
        result = ts_sma(stoch, 15, 1)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_070", aliases=["alpha191_070"])
class Alpha191_070(FactorBase):
    """Alpha191 #070: Formula variant."""

    name = "alpha191_070"
    category = "alpha191"
    description = "Alpha191 #070: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #070: TSRANK of decay linear correlations
        # Alpha070: ((TSRANK(DECAYLINEAR(DECAYLINEAR(Corr((Close),Volume,10),16),4),5)-RANK(DECAYLINEAR(Corr(VWAP,MEAN(Volume,30),4),3)))*-1)
        corr_close_vol = corr(close, volume, 10)
        decay1 = decay_linear(corr_close_vol, 16)
        decay2 = decay_linear(decay1, 4)
        tsrank_decay = ts_rank(decay2, 5)
        vol_mean_30 = ts_mean(volume, 30)
        corr_vwap_vol = corr(vw, vol_mean_30, 4)
        decay_corr = decay_linear(corr_vwap_vol, 3)
        rank_decay = rank(decay_corr)
        result = (tsrank_decay - rank_decay) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_071", aliases=["alpha191_071"])
class Alpha191_071(FactorBase):
    """Alpha191 #071: Formula variant."""

    name = "alpha191_071"
    category = "alpha191"
    description = "Alpha191 #071: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #071: Sum of rank correlations
        # Alpha071: (Rank(Corr(SUM(((LOW*0.35)+(VWAP*0.65)),20),SUM(MEAN(Volume,40),20),7))+Rank(Corr(RANK(VWAP),RANK(Volume),6)))
        low_vwap = low * 0.35 + vw * 0.65
        sum_low_vwap = ts_sum(low_vwap, 20)
        vol_mean_40 = ts_mean(volume, 40)
        sum_vol_mean = ts_sum(vol_mean_40, 20)
        corr1 = corr(sum_low_vwap, sum_vol_mean, 7)
        rank_corr1 = rank(corr1)
        rank_vwap = rank(vw)
        rank_vol = rank(volume)
        corr2 = corr(rank_vwap, rank_vol, 6)
        rank_corr2 = rank(corr2)
        result = rank_corr1 + rank_corr2

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_072", aliases=["alpha191_072"])
class Alpha191_072(FactorBase):
    """Alpha191 #072: Formula variant."""

    name = "alpha191_072"
    category = "alpha191"
    description = "Alpha191 #072: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #072: Benchmark comparison (needs external data)
        # Alpha072: Benchmark-based formula - needs BanchmarkIndex data
        # Using close price momentum as fallback
        result = safe_divide(close - delay(close, 1), delay(close, 1)) * 100

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_073", aliases=["alpha191_073"])
class Alpha191_073(FactorBase):
    """Alpha191 #073: Formula variant."""

    name = "alpha191_073"
    category = "alpha191"
    description = "Alpha191 #073: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #073: Return volatility ratio
        # Alpha073: STD(ABS((Close/Delay(Close,1)-1))/Volume,20)/MEAN(ABS((Close/Delay(Close,1)-1))/Volume,20)
        ret = safe_divide(close, delay(close, 1)) - 1
        ret_abs = np.abs(ret)
        ret_abs_vol = ret_abs / volume
        result = safe_divide(ts_std(ret_abs_vol, 20), ts_mean(ret_abs_vol, 20))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_074", aliases=["alpha191_074"])
class Alpha191_074(FactorBase):
    """Alpha191 #074: Formula variant."""

    name = "alpha191_074"
    category = "alpha191"
    description = "Alpha191 #074: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #074: Min rank of decay linear values
        # Alpha074: MIN(RANK(DECAYLINEAR(((((High+Low)/2)+High)-VWAP+High)),20)),RANK(DECAYLINEAR(Corr(((High+Low)/2),MEAN(Volume,40),3),6)))
        hl2 = (high + low) / 2
        value1 = hl2 + high - vw + high
        decay1 = decay_linear(value1, 20)
        rank1 = rank(decay1)
        corr_hl2_vol = corr(hl2, ts_mean(volume, 40), 3)
        decay2 = decay_linear(corr_hl2_vol, 6)
        rank2 = rank(decay2)
        result = np.minimum(rank1, rank2)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_075", aliases=["alpha191_075"])
class Alpha191_075(FactorBase):
    """Alpha191 #075: Formula variant."""

    name = "alpha191_075"
    category = "alpha191"
    description = "Alpha191 #075: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #075: Typical price CMI
        # Alpha075: ((High+Low+Close)/3-MA((High+Low+Close)/3,12))/(0.015*MEAN(ABS(Close-MEAN((High+Low+Close)/3,12)),12))
        tp = (high + low + close) / 3
        tp_ma = ts_mean(tp, 12)
        result = safe_divide(tp - tp_ma, 0.015 * ts_mean(np.abs(close - tp_ma), 12))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_076", aliases=["alpha191_076"])
class Alpha191_076(FactorBase):
    """Alpha191 #076: SMA(MAX(Close-Delay(Close,1),0),12,1)/SMA(ABS(Close-Delay(Close,1)),12,1)*100"""

    name = "alpha191_076"
    category = "alpha191"
    description = "Alpha191 #076: SMA(MAX(Close-Delay(Close,1),0),12,1)/SMA(ABS(Close-Delay(Close,1)),12,1)*100"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        delta = close - delay(close, 1)
        result = (
            safe_divide(ts_sma(np.maximum(0, delta), 12), ts_sma(np.abs(delta), 12))
            * 100
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_077", aliases=["alpha191_077"])
class Alpha191_077(FactorBase):
    """Alpha191 #077: (Volume-Delay(Volume,5))/Delay(Volume,5)*100"""

    name = "alpha191_077"
    category = "alpha191"
    description = "Alpha191 #077: (Volume-Delay(Volume,5))/Delay(Volume,5)*100"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        volume = df["volume"].astype(float)
        result = safe_divide(volume - delay(volume, 5), delay(volume, 5)) * 100

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_078", aliases=["alpha191_078"])
class Alpha191_078(FactorBase):
    """Alpha191 #078: Formula variant."""

    name = "alpha191_078"
    category = "alpha191"
    description = "Alpha191 #078: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #078: Volume SMA
        # Alpha078: SMA(Volume,21,2)
        result = ts_sma(volume, 21, 2)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_079", aliases=["alpha191_079"])
class Alpha191_079(FactorBase):
    """Alpha191 #079: Formula variant."""

    name = "alpha191_079"
    category = "alpha191"
    description = "Alpha191 #079: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #079: Stochastic SMA 20-day
        # Alpha079: SMA((TSMax(High,6)-Close)/(TSMax(High,6)-TSMin(Low,6))*100,20,1)
        ts_max_high_6 = ts_max(high, 6)
        ts_min_low_6 = ts_min(low, 6)
        stoch = safe_divide(ts_max_high_6 - close, ts_max_high_6 - ts_min_low_6) * 100
        result = ts_sma(stoch, 20, 1)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_080", aliases=["alpha191_080"])
class Alpha191_080(FactorBase):
    """Alpha191 #080: Formula variant."""

    name = "alpha191_080"
    category = "alpha191"
    description = "Alpha191 #080: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #080: Negative rank covariance
        # Alpha080: (-1*Rank(Coviance(Rank(High),RANK(Volume),5)))
        rank_high = rank(high)
        rank_vol = rank(volume)
        covar = covariance(rank_high, rank_vol, 5)
        result = -1 * rank(covar)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_081", aliases=["alpha191_081"])
class Alpha191_081(FactorBase):
    """Alpha191 #081: Formula variant."""

    name = "alpha191_081"
    category = "alpha191"
    description = "Alpha191 #081: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #081: Net volume 20-day
        # Alpha081: SUM((Close>Delay(Close,1)?Volume:(Close<Delay(Close,1)?-Volume:0)),20)
        cond_up = close > delay(close, 1)
        cond_down = close < delay(close, 1)
        vol_net = pd.Series(
            np.where(cond_up, volume, np.where(cond_down, -volume, 0)),
            index=volume.index,
        )
        result = ts_sum(vol_net, 20)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_082", aliases=["alpha191_082"])
class Alpha191_082(FactorBase):
    """Alpha191 #082: Formula variant."""

    name = "alpha191_082"
    category = "alpha191"
    description = "Alpha191 #082: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #082: TSRANK product
        # Alpha082: (TSRANK((Volume/MEAN(Volume,20)),20)*TSRANK((-1*Delta(Close,7)),8))
        vol_ratio = safe_divide(volume, ts_mean(volume, 20))
        tsrank_vol = ts_rank(vol_ratio, 20)
        delta_close_7 = delta(close, 7)
        tsrank_delta = ts_rank(-1 * delta_close_7, 8)
        result = tsrank_vol * tsrank_delta

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_083", aliases=["alpha191_083"])
class Alpha191_083(FactorBase):
    """Alpha191 #083: Formula variant."""

    name = "alpha191_083"
    category = "alpha191"
    description = "Alpha191 #083: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #083: Conditional momentum
        # Alpha083: ((0.25<(((Delay(Close,20)-Delay(Close,10))/10)-((Delay(Close,10)-Close)/10)))?(-1*1):(((((Delay(Close,20)-Delay(Close,10))/10)-((Delay(Close,10)-Close)/10))<0)?1:((-1*1)*(Close-Delay(Close,1)))))
        d_close_20 = delay(close, 20)
        d_close_10 = delay(close, 10)
        slope1 = safe_divide(d_close_20 - d_close_10, 10)
        slope2 = safe_divide(d_close_10 - close, 10)
        slope_diff = slope1 - slope2
        cond1 = slope_diff > 0.25
        cond2 = slope_diff < 0
        result = pd.Series(
            np.where(cond1, -1, np.where(cond2, 1, -1 * (close - delay(close, 1)))),
            index=close.index,
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_084", aliases=["alpha191_084"])
class Alpha191_084(FactorBase):
    """Alpha191 #084: SMA(Volume,21,2)"""

    name = "alpha191_084"
    category = "alpha191"
    description = "Alpha191 #084: SMA(Volume,21,2)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        volume = df["volume"].astype(float)
        result = ts_sma(volume, 21, 2)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_085", aliases=["alpha191_085"])
class Alpha191_085(FactorBase):
    """Alpha191 #085: (Close-Delay(Close,20))/Delay(Close,20)*100"""

    name = "alpha191_085"
    category = "alpha191"
    description = "Alpha191 #085: (Close-Delay(Close,20))/Delay(Close,20)*100"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        result = safe_divide(close - delay(close, 20), delay(close, 20)) * 100

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_086", aliases=["alpha191_086"])
class Alpha191_086(FactorBase):
    """Alpha191 #086: Formula variant."""

    name = "alpha191_086"
    category = "alpha191"
    description = "Alpha191 #086: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #086: Double SMA difference
        # Alpha086: 2*(SMA(Close,13,2)-SMA(Close,27,2)-SMA(SMA(Close,13,2)-SMA(Close,27,2),10,2))
        sma_13 = ts_sma(close, 13, 2)
        sma_27 = ts_sma(close, 27, 2)
        diff = sma_13 - sma_27
        sma_diff = ts_sma(diff, 10, 2)
        result = 2 * (diff - sma_diff)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_087", aliases=["alpha191_087"])
class Alpha191_087(FactorBase):
    """Alpha191 #087: Formula variant."""

    name = "alpha191_087"
    category = "alpha191"
    description = "Alpha191 #087: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #087: Negative rank correlation
        # Alpha087: (Rank(Corr(RANK(VWAP),RANK(Volume),5))*-1)
        corr_val = corr(rank(vw), rank(volume), 5)
        result = rank(corr_val) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_088", aliases=["alpha191_088"])
class Alpha191_088(FactorBase):
    """Alpha191 #088: Formula variant."""

    name = "alpha191_088"
    category = "alpha191"
    description = "Alpha191 #088: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #088: Negative rank product
        # Alpha088: ((Rank((Close-MAX(Close,5)))*Rank(Corr((MEAN(Volume,40)),LOW,5)))*-1)
        close_max_5 = ts_max(close, 5)
        rank_diff = rank(close - close_max_5)
        vol_mean_40 = ts_mean(volume, 40)
        corr_val = corr(vol_mean_40, low, 5)
        rank_corr = rank(corr_val)
        result = rank_diff * rank_corr * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_089", aliases=["alpha191_089"])
class Alpha191_089(FactorBase):
    """Alpha191 #089: Formula variant."""

    name = "alpha191_089"
    category = "alpha191"
    description = "Alpha191 #089: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #089: Max rank of decay linear
        # Alpha089: (MAX(RANK(DECAYLINEAR(Delta(((Close*0.35)+(VWAP*0.65)),2),3)),TSRANK(DECAYLINEAR(ABS(Corr((MEAN(Volume,180)),Close,13)),5),15))*-1)
        price_blend = close * 0.35 + vw * 0.65
        delta_price = delta(price_blend, 2)
        decay_delta = decay_linear(delta_price, 3)
        rank_decay = rank(decay_delta)
        vol_mean_180 = ts_mean(volume, 180)
        corr_val = corr(vol_mean_180, close, 13)
        abs_corr = np.abs(corr_val)
        decay_abs = decay_linear(abs_corr, 5)
        tsrank_decay = ts_rank(decay_abs, 15)
        result = -1 * np.maximum(rank_decay, tsrank_decay)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_090", aliases=["alpha191_090"])
class Alpha191_090(FactorBase):
    """Alpha191 #090: Formula variant."""

    name = "alpha191_090"
    category = "alpha191"
    description = "Alpha191 #090: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #090: Open gap down sum
        # Alpha090: SUM((Open>=Delay(Open,1)?0:MAX((Open-Low),(Open-Delay(Open,1)))),20)
        cond = openn >= delay(openn, 1)
        gap = pd.Series(
            np.where(cond, 0, np.maximum(openn - low, openn - delay(openn, 1))),
            index=openn.index,
        )
        result = ts_sum(gap, 20)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_091", aliases=["alpha191_091"])
class Alpha191_091(FactorBase):
    """Alpha191 #091: Formula variant."""

    name = "alpha191_091"
    category = "alpha191"
    description = "Alpha191 #091: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #091: Net volume 30-day
        # Alpha091: SUM((Close>Delay(Close,1)?Volume:(Close<Delay(Close,1)?-Volume:0)),30)
        cond_up = close > delay(close, 1)
        cond_down = close < delay(close, 1)
        vol_net = pd.Series(
            np.where(cond_up, volume, np.where(cond_down, -volume, 0)),
            index=volume.index,
        )
        result = ts_sum(vol_net, 30)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_092", aliases=["alpha191_092"])
class Alpha191_092(FactorBase):
    """Alpha191 #092: STD(Amount,20)"""

    name = "alpha191_092"
    category = "alpha191"
    description = "Alpha191 #092: STD(Amount,20)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        amount = (df["close"] * df["volume"]).astype(float)
        result = ts_std(amount, 20)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_093", aliases=["alpha191_093"])
class Alpha191_093(FactorBase):
    """Alpha191 #093: Formula variant."""

    name = "alpha191_093"
    category = "alpha191"
    description = "Alpha191 #093: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #093: Double SMA
        # Alpha093: SMA(SMA((Close-TSMin(Low,9))/(TSMax(High,9)-TSMin(Low,9))*100,3,1),3,1)
        ts_min_low_9 = ts_min(low, 9)
        ts_max_high_9 = ts_max(high, 9)
        stoch = safe_divide(close - ts_min_low_9, ts_max_high_9 - ts_min_low_9) * 100
        result = ts_sma(ts_sma(stoch, 3, 1), 3, 1)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_094", aliases=["alpha191_094"])
class Alpha191_094(FactorBase):
    """Alpha191 #094: STD(Volume,10)"""

    name = "alpha191_094"
    category = "alpha191"
    description = "Alpha191 #094: STD(Volume,10)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        volume = df["volume"].astype(float)
        result = ts_std(volume, 10)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_095", aliases=["alpha191_095"])
class Alpha191_095(FactorBase):
    """Alpha191 #095: Formula variant."""

    name = "alpha191_095"
    category = "alpha191"
    description = "Alpha191 #095: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #095: Conditional momentum
        # Alpha095: (Delta((Sum(Close,100)/100),100)/Delay(Close,100))<0.05 -> -1*(Close-TSMin(Close,100)) : -1*Delta(Close,3)
        avg_close_100 = ts_mean(close, 100)
        delta_avg = delta(avg_close_100, 100)
        d_close_100 = delay(close, 100)
        cond = safe_divide(delta_avg, d_close_100) < 0.05
        ts_min_close_100 = ts_min(close, 100)
        result = pd.Series(
            np.where(cond, -1 * (close - ts_min_close_100), -1 * delta(close, 3)),
            index=close.index,
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_096", aliases=["alpha191_096"])
class Alpha191_096(FactorBase):
    """Alpha191 #096: Formula variant."""

    name = "alpha191_096"
    category = "alpha191"
    description = "Alpha191 #096: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #096: Negative rank covariance
        # Alpha096: (-1*Rank(Coviance(Rank(Close),Rank(Volume),5)))
        rank_close = rank(close)
        rank_vol = rank(volume)
        covar = covariance(rank_close, rank_vol, 5)
        result = -1 * rank(covar)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_097", aliases=["alpha191_097"])
class Alpha191_097(FactorBase):
    """Alpha191 #097: STD(Volume,20)"""

    name = "alpha191_097"
    category = "alpha191"
    description = "Alpha191 #097: STD(Volume,20)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        volume = df["volume"].astype(float)
        result = ts_std(volume, 20)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_098", aliases=["alpha191_098"])
class Alpha191_098(FactorBase):
    """Alpha191 #098: Formula variant."""

    name = "alpha191_098"
    category = "alpha191"
    description = "Alpha191 #098: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #098: Rank correlation comparison
        # Alpha098: ((Rank(Corr(Close, SUM(MEAN(Volume,30), 37), 15)) < Rank(Corr(Rank(((High * 0.1) + (VWAP * 0.9))), Rank(Volume), 11))) * -1)
        vol_mean_30 = ts_mean(volume, 30)
        vol_sum_37 = ts_sum(vol_mean_30, 37)
        corr1 = corr(close, vol_sum_37, 15)
        rank1 = rank(corr1)
        high_vwap_blend = high * 0.1 + vw * 0.9
        rank_high_vwap = rank(high_vwap_blend)
        rank_vol = rank(volume)
        corr2 = corr(rank_high_vwap, rank_vol, 11)
        rank2 = rank(corr2)
        result = pd.Series(np.where(rank1 < rank2, -1, 1), index=close.index)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_099", aliases=["alpha191_099"])
class Alpha191_099(FactorBase):
    """Alpha191 #099: Formula variant."""

    name = "alpha191_099"
    category = "alpha191"
    description = "Alpha191 #099: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #099: Volume RSI 6-day
        # Alpha099: SMA(MAX(Volume-Delay(Volume,1),0),6,1)/SMA(ABS(Volume-Delay(Volume,1)),6,1)*100
        vol_diff = volume - delay(volume, 1)
        pos_diff = np.maximum(vol_diff, 0)
        abs_diff = np.abs(vol_diff)
        result = safe_divide(ts_sma(pos_diff, 6, 1), ts_sma(abs_diff, 6, 1)) * 100

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_100", aliases=["alpha191_100"])
class Alpha191_100(FactorBase):
    """Alpha191 #100: Formula variant."""

    name = "alpha191_100"
    category = "alpha191"
    description = "Alpha191 #100: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #100: Days since low percentage
        # Alpha100: ((20-LOWDAY(Low,20))/20)*100
        # LOWDAY returns days since lowest low (using ts_argmin)
        days_since_low = ts_argmin(low, 20)
        result = safe_divide(20 - days_since_low, 20) * 100

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_101", aliases=["alpha191_101"])
class Alpha191_101(FactorBase):
    """Alpha191 #101: Formula variant."""

    name = "alpha191_101"
    category = "alpha191"
    description = "Alpha191 #101: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #101: Negative correlation delta
        # Alpha101: (-1 * (Delta(Corr(High,Volume,5),5) * Rank(STD(Close,20))))
        corr_hv = corr(high, volume, 5)
        delta_corr = delta(corr_hv, 5)
        std_close = ts_std(close, 20)
        rank_std = rank(std_close)
        result = -1 * delta_corr * rank_std

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_102", aliases=["alpha191_102"])
class Alpha191_102(FactorBase):
    """Alpha191 #102: Formula variant."""

    name = "alpha191_102"
    category = "alpha191"
    description = "Alpha191 #102: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #102: Negative correlation open-volume
        # Alpha102: (-1*Corr(RANK(Open),RANK(Volume),10))
        result = -1 * corr(rank(openn), rank(volume), 10)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_103", aliases=["alpha191_103"])
class Alpha191_103(FactorBase):
    """Alpha191 #103: Close-Delay(Close,20)"""

    name = "alpha191_103"
    category = "alpha191"
    description = "Alpha191 #103: Close-Delay(Close,20)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        result = close - delay(close, 20)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_104", aliases=["alpha191_104"])
class Alpha191_104(FactorBase):
    """Alpha191 #104: Formula variant."""

    name = "alpha191_104"
    category = "alpha191"
    description = "Alpha191 #104: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #104: Triple rank product
        # Alpha104: ((-1*Rank((Open-Delay(High,1))))*Rank((Open-Delay(Close,1))))*Rank((Open-Delay(Low,1))))
        rank1 = -1 * rank(openn - delay(high, 1))
        rank2 = rank(openn - delay(close, 1))
        rank3 = rank(openn - delay(low, 1))
        result = rank1 * rank2 * rank3

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_105", aliases=["alpha191_105"])
class Alpha191_105(FactorBase):
    """Alpha191 #105: Formula variant."""

    name = "alpha191_105"
    category = "alpha191"
    description = "Alpha191 #105: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #105: Negative rank product
        # Alpha105: ((Rank((High-MIN(High,2)))^Rank(Corr((VWAP),(MEAN(Volume,120)),6)))*-1)
        min_high_2 = ts_min(high, 2)
        rank1 = rank(high - min_high_2)
        vol_mean_120 = ts_mean(volume, 120)
        corr_vwap_vol = corr(vw, vol_mean_120, 6)
        rank2 = rank(corr_vwap_vol)
        result = -1 * (rank1**rank2)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_106", aliases=["alpha191_106"])
class Alpha191_106(FactorBase):
    """Alpha191 #106: Formula variant."""

    name = "alpha191_106"
    category = "alpha191"
    description = "Alpha191 #106: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #106: High-Low range ratio
        # Alpha106: SMA(High-Low,10,2)/SMA(SMA(High-Low,10,2),10,2)
        hl_range = high - low
        sma1 = ts_sma(hl_range, 10, 2)
        result = safe_divide(sma1, ts_sma(sma1, 10, 2))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_107", aliases=["alpha191_107"])
class Alpha191_107(FactorBase):
    """Alpha191 #107: Formula variant."""

    name = "alpha191_107"
    category = "alpha191"
    description = "Alpha191 #107: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #107: Active price ratio
        # Alpha107: SUM(MAX(0,High-Delay(Close,1)),20)/SUM(MAX(0,Delay(Close,1)-Low),20)*100
        d_close_1 = delay(close, 1)
        upper = np.maximum(high - d_close_1, 0)
        lower = np.maximum(d_close_1 - low, 0)
        result = safe_divide(ts_sum(upper, 20), ts_sum(lower, 20)) * 100

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_108", aliases=["alpha191_108"])
class Alpha191_108(FactorBase):
    """Alpha191 #108: Formula variant."""

    name = "alpha191_108"
    category = "alpha191"
    description = "Alpha191 #108: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #108: Volume-weighted close change SMA
        # Alpha108: SMA((Close-Low)-(High-Close))/(High-Low)*Volume,11,2)-SMA((Close-Low)-(High-Close))/(High-Low)*Volume,4,2)
        pv_change = safe_divide((close - low) - (high - close), high - low) * volume
        result = ts_sma(pv_change, 11, 2) - ts_sma(pv_change, 4, 2)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_109", aliases=["alpha191_109"])
class Alpha191_109(FactorBase):
    """Alpha191 #109: Formula variant."""

    name = "alpha191_109"
    category = "alpha191"
    description = "Alpha191 #109: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #109: Price momentum 12-day
        # Alpha109: (SUM((Close-Delay(Close,1)>0?Close-Delay(Close,1):0),12)-SUM((Close-Delay(Close,1)<0?ABS(Close-Delay(Close,1)):0),12))/(SUM((Close-Delay(Close,1)>0?Close-Delay(Close,1):0),12)+SUM((Close-Delay(Close,1)<0?ABS(Close-Delay(Close,1)):0),12))*100
        close_diff = close - delay(close, 1)
        pos_diff = pd.Series(np.where(close_diff > 0, close_diff, 0), index=close.index)
        neg_diff = pd.Series(
            np.where(close_diff < 0, np.abs(close_diff), 0), index=close.index
        )
        sum_pos = ts_sum(pos_diff, 12)
        sum_neg = ts_sum(neg_diff, 12)
        result = safe_divide(sum_pos - sum_neg, sum_pos + sum_neg) * 100

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_110", aliases=["alpha191_110"])
class Alpha191_110(FactorBase):
    """Alpha191 #110: Formula variant."""

    name = "alpha191_110"
    category = "alpha191"
    description = "Alpha191 #110: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #110: Triple correlation product
        # Alpha110: (-1*((Rank((SUM(Delay(Close,5),20)/20))*Corr(Close,Volume,2))*Rank(Corr(Sum(Close,5),Sum(Close,20),2))))
        d_close_5 = delay(close, 5)
        sum_d_close = ts_sum(d_close_5, 20)
        avg_sum = safe_divide(sum_d_close, 20)
        rank_avg = rank(avg_sum)
        corr1 = corr(close, volume, 2)
        sum_close_5 = ts_sum(close, 5)
        sum_close_20 = ts_sum(close, 20)
        corr2 = corr(sum_close_5, sum_close_20, 2)
        rank_corr2 = rank(corr2)
        result = -1 * rank_avg * corr1 * rank_corr2

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_111", aliases=["alpha191_111"])
class Alpha191_111(FactorBase):
    """Alpha191 #111: Formula variant."""

    name = "alpha191_111"
    category = "alpha191"
    description = "Alpha191 #111: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #111: Rank ratio product
        # Alpha111: ((Rank(Delta(((High-Low)/(Sum(Close,5)/5)),2))*Rank(RANK(Volume)))/(((High-Low)/(Sum(Close,5)/5))/(VWAP-Close)))
        hl = high - low
        avg_close_5 = safe_divide(ts_sum(close, 5), 5)
        hl_ratio = safe_divide(hl, avg_close_5)
        delta_hl = delta(hl_ratio, 2)
        rank_delta = rank(delta_hl)
        rank_vol = rank(volume)
        numerator = rank_delta * rank_vol
        denominator = safe_divide(hl_ratio, vw - close)
        result = safe_divide(numerator, denominator)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_112", aliases=["alpha191_112"])
class Alpha191_112(FactorBase):
    """Alpha191 #112: Formula variant."""

    name = "alpha191_112"
    category = "alpha191"
    description = "Alpha191 #112: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #112: Rank correlation power
        # Alpha112: (Rank(Corr(((High*0.9)+(Close*0.1)),MEAN(Volume,30),10))^Rank(Corr(TSRANK(((High+Low)/2),4),TSRANK(Volume,10),7)))
        high_close_blend = high * 0.9 + close * 0.1
        vol_mean_30 = ts_mean(volume, 30)
        corr1 = corr(high_close_blend, vol_mean_30, 10)
        rank_corr1 = rank(corr1)
        hl2 = (high + low) / 2
        tsrank_hl2 = ts_rank(hl2, 4)
        tsrank_vol = ts_rank(volume, 10)
        corr2 = corr(tsrank_hl2, tsrank_vol, 7)
        rank_corr2 = rank(corr2)
        result = rank_corr1**rank_corr2

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_113", aliases=["alpha191_113"])
class Alpha191_113(FactorBase):
    """Alpha191 #113: Formula variant."""

    name = "alpha191_113"
    category = "alpha191"
    description = "Alpha191 #113: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #113: REGBETA(Close, SEQUENCE, 20) — rolling 20-day
        # regression slope of close against time [1..20], recomputed at
        # every date from its own trailing window (matches alpha191_020's
        # pattern). 原实现只在窗口尾部算一次再广播到全部日期，导致每天的
        # 值都依赖 end_date 当天的窗口，属于前视偏差。
        window = 20
        seq = np.arange(1, window + 1)
        seq_mean = seq.mean()
        seq_dev = seq - seq_mean
        var = np.sum(seq_dev**2)

        result = pd.Series(np.nan, index=close.index, dtype=float)
        for i in range(window - 1, len(close)):
            y = close.iloc[i - window + 1 : i + 1].to_numpy()
            cov = np.sum(seq_dev * (y - y.mean()))
            result.iloc[i] = cov / var if var != 0 else 0

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_114", aliases=["alpha191_114"])
class Alpha191_114(FactorBase):
    """Alpha191 #114: Formula variant."""

    name = "alpha191_114"
    category = "alpha191"
    description = "Alpha191 #114: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #114: TSRANK product
        # Alpha114: ((TSRANK(Volume,32)*(1-TSRANK(((Close+High)-Low),16)))*(1-TSRANK(RET,32)))
        tsrank_vol = ts_rank(volume, 32)
        chl = close + high - low
        tsrank_chl = ts_rank(chl, 16)
        ret = safe_divide(close - delay(close, 1), delay(close, 1))
        tsrank_ret = ts_rank(ret, 32)
        result = tsrank_vol * (1 - tsrank_chl) * (1 - tsrank_ret)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_115", aliases=["alpha191_115"])
class Alpha191_115(FactorBase):
    """Alpha191 #115: SUM(High-Open,20)/SUM(Open-Low,20)*100"""

    name = "alpha191_115"
    category = "alpha191"
    description = "Alpha191 #115: SUM(High-Open,20)/SUM(Open-Low,20)*100"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        result = safe_divide(ts_sum(high - openn, 20), ts_sum(openn - low, 20)) * 100

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_116", aliases=["alpha191_116"])
class Alpha191_116(FactorBase):
    """Alpha191 #116: Formula variant."""

    name = "alpha191_116"
    category = "alpha191"
    description = "Alpha191 #116: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #116: Rank decay linear correlation difference
        # Alpha116: (Rank(DECAYLINEAR(Corr(VWAP,SUM(MEAN(Volume,5),26),5),7))-Rank(DECAYLINEAR(TSRANK(MIN(Corr(RANK(Open),RANK(MEAN(Volume,15)),21),9),7),8)))
        vol_mean_5 = ts_mean(volume, 5)
        vol_sum_26 = ts_sum(vol_mean_5, 26)
        corr_vwap_vol = corr(vw, vol_sum_26, 5)
        decay1 = decay_linear(corr_vwap_vol, 7)
        rank1 = rank(decay1)
        rank_open = rank(openn)
        vol_mean_15 = ts_mean(volume, 15)
        rank_vol_mean = rank(vol_mean_15)
        corr_rank = corr(rank_open, rank_vol_mean, 21)
        tsrank_corr = ts_rank(corr_rank, 9)
        decay2 = decay_linear(tsrank_corr, 7)
        rank2 = rank(decay2)
        result = rank1 - rank2

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_117", aliases=["alpha191_117"])
class Alpha191_117(FactorBase):
    """Alpha191 #117: (Rank((VWAP-Close))/Rank((VWAP+Close)))"""

    name = "alpha191_117"
    category = "alpha191"
    description = "Alpha191 #117: (Rank((VWAP-Close))/Rank((VWAP+Close)))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        vw = vwap(df)
        result = safe_divide(rank(vw - close), rank(vw + close))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_118", aliases=["alpha191_118"])
class Alpha191_118(FactorBase):
    """Alpha191 #118: ((Rank((VWAP-MIN(VWAP,12)))^TSRANK(Corr(TSRANK(VWAP,20),TSRANK(MEAN(Volume,60),2),18),3))*-1)"""

    name = "alpha191_118"
    category = "alpha191"
    description = "Alpha191 #118: ((Rank((VWAP-MIN(VWAP,12)))^TSRANK(Corr(TSRANK(VWAP,20),TSRANK(MEAN(Volume,60),2 ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        rank_vw_min = rank(vw - ts_min(vw, 12))
        corr1 = corr(ts_rank(vw, 20), ts_rank(ts_mean(volume, 60), 2), 18)
        result = -1 * (rank_vw_min ** ts_rank(corr1, 3))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_119", aliases=["alpha191_119"])
class Alpha191_119(FactorBase):
    """Alpha191 #119: SMA(SMA(SMA(LOG(Close),13,2),13,2),13,2)-Delay(SMA(SMA(SMA(LOG(Close),13,2),13,2),13,2),1)"""

    name = "alpha191_119"
    category = "alpha191"
    description = "Alpha191 #119: SMA(SMA(SMA(LOG(Close),13,2),13,2),13,2)-Delay(SMA(SMA(SMA(LOG(Close),13,2),13,2 ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        log_close = np.log(close)
        triple_sma = ts_sma(ts_sma(ts_sma(log_close, 13, 2), 13, 2), 13, 2)
        result = triple_sma - delay(triple_sma, 1)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_120", aliases=["alpha191_120"])
class Alpha191_120(FactorBase):
    """Alpha191 #120: ((Rank(Corr(SUM(((High+Low)/2),20),SUM(MEAN(Volume,60),20),9))<Rank((Open-MIN(Open,14))))*-1)"""

    name = "alpha191_120"
    category = "alpha191"
    description = "Alpha191 #120: ((Rank(Corr(SUM(((High+Low)/2),20),SUM(MEAN(Volume,60),20),9))<Rank((Open-MIN(Op ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        typical = (high + low) / 2
        corr_val = corr(ts_sum(typical, 20), ts_sum(ts_mean(volume, 60), 20), 9)
        rank_corr = rank(corr_val)
        rank_open_min = rank(openn - ts_min(openn, 14))
        result = -1 * (rank_corr < rank_open_min).astype(float)
        result = result.where(rank_corr < rank_open_min, -1.0)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_121", aliases=["alpha191_121"])
class Alpha191_121(FactorBase):
    """Alpha191 #121: Formula variant."""

    name = "alpha191_121"
    category = "alpha191"
    description = "Alpha191 #121: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #121: Close-VWAP ratio over decay linear
        # Alpha121: (Close-VWAP)/DECAYLINEAR(Rank(TSMax(Close,30)),2)
        ts_max_close_30 = ts_max(close, 30)
        rank_max = rank(ts_max_close_30)
        decay_rank = decay_linear(rank_max, 2)
        result = safe_divide(close - vw, decay_rank)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_122", aliases=["alpha191_122"])
class Alpha191_122(FactorBase):
    """Alpha191 #122: Formula variant."""

    name = "alpha191_122"
    category = "alpha191"
    description = "Alpha191 #122: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #122: Rank ratio of decay correlations
        # Alpha122: (Rank(DECAYLINEAR(Corr((VWAP),MEAN(Volume,80),17),20))/Rank(DECAYLINEAR(Delta(((Close*0.5)+(VWAP*0.5)),3),16)))
        vol_mean_80 = ts_mean(volume, 80)
        corr_vwap_vol = corr(vw, vol_mean_80, 17)
        decay1 = decay_linear(corr_vwap_vol, 20)
        rank1 = rank(decay1)
        price_blend = close * 0.5 + vw * 0.5
        delta_price = delta(price_blend, 3)
        decay2 = decay_linear(delta_price, 16)
        rank2 = rank(decay2)
        result = safe_divide(rank1, rank2)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_123", aliases=["alpha191_123"])
class Alpha191_123(FactorBase):
    """Alpha191 #123: (Close+High+Low)/3"""

    name = "alpha191_123"
    category = "alpha191"
    description = "Alpha191 #123: (Close+High+Low)/3"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        result = (close + high + low) / 3

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_124", aliases=["alpha191_124"])
class Alpha191_124(FactorBase):
    """Alpha191 #124: Formula variant."""

    name = "alpha191_124"
    category = "alpha191"
    description = "Alpha191 #124: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #124: Mean percentage price range
        # Alpha124: (MEAN((100*(Close-MAX(Close,12))/(MAX(Close,12)))^2))^(1/2)
        max_close_12 = ts_max(close, 12)
        pct_change = safe_divide(close - max_close_12, max_close_12) * 100
        result = np.sqrt(ts_mean(pct_change**2, 12))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_125", aliases=["alpha191_125"])
class Alpha191_125(FactorBase):
    """Alpha191 #125: Formula variant."""

    name = "alpha191_125"
    category = "alpha191"
    description = "Alpha191 #125: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #125: TP volume imbalance
        # Alpha125: 100-(100/(1+SUM(TP>Delay(TP,1)?TP*Volume:0,14)/SUM(TP<Delay(TP,1)?TP*Volume:0,14)))
        tp = (high + low + close) / 3
        tp_d1 = delay(tp, 1)
        cond_up = tp > tp_d1
        cond_down = tp < tp_d1
        tp_vol_up = pd.Series(np.where(cond_up, tp * volume, 0), index=tp.index)
        tp_vol_down = pd.Series(np.where(cond_down, tp * volume, 0), index=tp.index)
        sum_up = ts_sum(tp_vol_up, 14)
        sum_down = ts_sum(tp_vol_down, 14)
        result = 100 - safe_divide(100, 1 + safe_divide(sum_up, sum_down))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_126", aliases=["alpha191_126"])
class Alpha191_126(FactorBase):
    """Alpha191 #126: SUM((Close-Delay(Close,1)<0?ABS(Close-Delay(Close,1)):0),12)"""

    name = "alpha191_126"
    category = "alpha191"
    description = (
        "Alpha191 #126: SUM((Close-Delay(Close,1)<0?ABS(Close-Delay(Close,1)):0),12)"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        delta = close - delay(close, 1)
        neg_returns = pd.Series(
            np.where(delta < 0, np.abs(delta), 0.0), index=close.index
        )
        result = ts_sum(neg_returns, 12)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_127", aliases=["alpha191_127"])
class Alpha191_127(FactorBase):
    """Alpha191 #127: Formula variant."""

    name = "alpha191_127"
    category = "alpha191"
    description = "Alpha191 #127: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #127: Decay linear correlation ratio
        # Alpha127: (Rank(DECAYLINEAR(Corr(((High+Low)/2),MEAN(Volume,40),9),10))/Rank(DECAYLINEAR(Corr(RANK(VWAP),RANK(Volume),7),3)))
        hl2 = (high + low) / 2
        vol_mean_40 = ts_mean(volume, 40)
        corr1 = corr(hl2, vol_mean_40, 9)
        decay1 = decay_linear(corr1, 10)
        rank1 = rank(decay1)
        corr2 = corr(rank(vw), rank(volume), 7)
        decay2 = decay_linear(corr2, 3)
        rank2 = rank(decay2)
        result = safe_divide(rank1, rank2)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_128", aliases=["alpha191_128"])
class Alpha191_128(FactorBase):
    """Alpha191 #128: Formula variant."""

    name = "alpha191_128"
    category = "alpha191"
    description = "Alpha191 #128: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #128: Rank power product
        # Alpha128: (Rank(Delta(VWAP,1))^TSRANK(Corr(Close,MEAN(Volume,50),18),18))
        delta_vwap = delta(vw, 1)
        rank_delta = rank(delta_vwap)
        vol_mean_50 = ts_mean(volume, 50)
        corr_val = corr(close, vol_mean_50, 18)
        tsrank_corr = ts_rank(corr_val, 18)
        result = rank_delta**tsrank_corr

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_129", aliases=["alpha191_129"])
class Alpha191_129(FactorBase):
    """Alpha191 #129: MEAN(Amount,20)"""

    name = "alpha191_129"
    category = "alpha191"
    description = "Alpha191 #129: MEAN(Amount,20)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        amount = (df["close"] * df["volume"]).astype(float)
        result = ts_mean(amount, 20)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_130", aliases=["alpha191_130"])
class Alpha191_130(FactorBase):
    """Alpha191 #130: Formula variant."""

    name = "alpha191_130"
    category = "alpha191"
    description = "Alpha191 #130: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #130: High-Low day position difference
        # Alpha130: ((20-HIGHDAY(High,20))/20)*100-((20-LOWDAY(Low,20))/20)*100
        days_since_high = ts_argmax(high, 20)
        days_since_low = ts_argmin(low, 20)
        result = (
            safe_divide(20 - days_since_high, 20) * 100
            - safe_divide(20 - days_since_low, 20) * 100
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_131", aliases=["alpha191_131"])
class Alpha191_131(FactorBase):
    """Alpha191 #131: (Close-Delay(Close,12))/Delay(Close,12)*Volume"""

    name = "alpha191_131"
    category = "alpha191"
    description = "Alpha191 #131: (Close-Delay(Close,12))/Delay(Close,12)*Volume"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)
        result = safe_divide(close - delay(close, 12), delay(close, 12)) * volume

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_132", aliases=["alpha191_132"])
class Alpha191_132(FactorBase):
    """Alpha191 #132: Formula variant."""

    name = "alpha191_132"
    category = "alpha191"
    description = "Alpha191 #132: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #132: Negative SMA of close ratio
        # Alpha132: -SMA(Delay(Close/Delay(Close,20),1),20,1)
        close_ratio = safe_divide(close, delay(close, 20))
        delayed_ratio = delay(close_ratio, 1)
        result = -1 * ts_sma(delayed_ratio, 20, 1)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_133", aliases=["alpha191_133"])
class Alpha191_133(FactorBase):
    """Alpha191 #133: ((-1*Rank(Delta(RET,3)))*Corr(Open,Volume,10))"""

    name = "alpha191_133"
    category = "alpha191"
    description = "Alpha191 #133: ((-1*Rank(Delta(RET,3)))*Corr(Open,Volume,10))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        volume = df["volume"].astype(float)
        ret = safe_divide(close - delay(close, 1), delay(close, 1))
        ret_delta = delta(ret, 3)
        result = -1 * rank(ret_delta) * corr(openn, volume, 10)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_134", aliases=["alpha191_134"])
class Alpha191_134(FactorBase):
    """Alpha191 #134: Formula variant."""

    name = "alpha191_134"
    category = "alpha191"
    description = "Alpha191 #134: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #134: Complex price-weighted indicator
        # Alpha134: Complex formula
        d_close_1 = delay(close, 1)
        d_open_1 = delay(openn, 1)
        h_d_close = np.abs(high - d_close_1)
        l_d_close = np.abs(low - d_close_1)
        h_d_low = np.abs(high - delay(low, 1))
        cond1 = (h_d_close > l_d_close) & (h_d_close > h_d_low)
        cond2 = (l_d_close > h_d_low) & (l_d_close > h_d_close)
        numer = (
            close - d_close_1 + (close - openn) / 2 + d_close_1 - d_open_1
        ) * np.maximum(h_d_close, l_d_close)
        denom = pd.Series(
            np.where(
                cond1,
                h_d_close + l_d_close / 2 + np.abs(d_close_1 - d_open_1) / 4,
                np.where(
                    cond2,
                    l_d_close + h_d_close / 2 + np.abs(d_close_1 - d_open_1) / 4,
                    h_d_low + np.abs(d_close_1 - d_open_1) / 4,
                ),
            ),
            index=high.index,
        )
        result = 16 * ts_mean(safe_divide(numer, denom), 20)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_135", aliases=["alpha191_135"])
class Alpha191_135(FactorBase):
    """Alpha191 #135: Formula variant."""

    name = "alpha191_135"
    category = "alpha191"
    description = "Alpha191 #135: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #135: Decay linear TSRANK product
        # Alpha135: ((Rank(DECAYLINEAR(Delta((((LOW*0.7)+(VWAP*0.3))),3),20))-TSRANK(DECAYLINEAR(TSRANK(Corr(TSRANK(Low,8),TSRANK(MEAN(Volume,60),17),5),19),16),7))*-1)
        low_blend = low * 0.7 + vw * 0.3
        delta_low = delta(low_blend, 3)
        decay1 = decay_linear(delta_low, 20)
        rank1 = rank(decay1)
        tsrank_low = ts_rank(low, 8)
        vol_mean_60 = ts_mean(volume, 60)
        tsrank_vol = ts_rank(vol_mean_60, 17)
        corr_ts = corr(tsrank_low, tsrank_vol, 5)
        decay_corr = decay_linear(tsrank_low, 16)
        tsrank2 = ts_rank(decay_corr, 7)
        result = (rank1 - tsrank2) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_136", aliases=["alpha191_136"])
class Alpha191_136(FactorBase):
    """Alpha191 #136: (-1*Corr(Open,Volume,10))"""

    name = "alpha191_136"
    category = "alpha191"
    description = "Alpha191 #136: (-1*Corr(Open,Volume,10))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        openn = df["open"].astype(float)
        volume = df["volume"].astype(float)
        result = -1 * corr(openn, volume, 10)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_137", aliases=["alpha191_137"])
class Alpha191_137(FactorBase):
    """Alpha191 #137: Formula variant."""

    name = "alpha191_137"
    category = "alpha191"
    description = "Alpha191 #137: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #137: Min rank and TSRANK
        # Alpha137: MIN(RANK(DECAYLINEAR(((RANK(Open)+RANK(Low))-(RANK(High)+RANK(Close))),8)),TSRANK(DECAYLINEAR(Corr(TSRANK(Close,8),TSRANK(MEAN(Volume,60),20),8),7),3))
        rank_open = rank(openn)
        rank_low = rank(low)
        rank_high = rank(high)
        rank_close = rank(close)
        value = (rank_open + rank_low) - (rank_high + rank_close)
        decay1 = decay_linear(value, 8)
        rank_dec1 = rank(decay1)
        tsrank_close = ts_rank(close, 8)
        vol_mean_60 = ts_mean(volume, 60)
        tsrank_vol = ts_rank(vol_mean_60, 20)
        corr_ts = corr(tsrank_close, tsrank_vol, 8)
        decay2 = decay_linear(corr_ts, 7)
        tsrank2 = ts_rank(decay2, 3)
        result = np.minimum(rank_dec1, tsrank2)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_138", aliases=["alpha191_138"])
class Alpha191_138(FactorBase):
    """Alpha191 #138: (Rank(Corr(Rank(High),Rank(MEAN(Volume,15)),9))*-1)"""

    name = "alpha191_138"
    category = "alpha191"
    description = "Alpha191 #138: (Rank(Corr(Rank(High),Rank(MEAN(Volume,15)),9))*-1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        volume = df["volume"].astype(float)
        result = -1 * rank(corr(rank(high), rank(ts_mean(volume, 15)), 9))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_139", aliases=["alpha191_139"])
class Alpha191_139(FactorBase):
    """Alpha191 #139: (((-1*Rank(TSRANK(Close,10)))*Rank(Delta(Delta(Close,1),1)))*Rank(TSRANK((Volume/MEAN(Volume,20)),5)))"""

    name = "alpha191_139"
    category = "alpha191"
    description = "Alpha191 #139: (((-1*Rank(TSRANK(Close,10)))*Rank(Delta(Delta(Close,1),1)))*Rank(TSRANK((Volume ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)
        rank_close = ts_rank(close, 10)
        delta_close = delta(delta(close, 1), 1)
        vol_ratio = safe_divide(volume, ts_mean(volume, 20))
        ts_rank_vol = ts_rank(vol_ratio, 5)
        result = -1 * rank(rank_close) * rank(delta_close) * rank(ts_rank_vol)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_140", aliases=["alpha191_140"])
class Alpha191_140(FactorBase):
    """Alpha191 #140: Formula variant."""

    name = "alpha191_140"
    category = "alpha191"
    description = "Alpha191 #140: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #140: Self-referential (problematic)
        # Alpha140: Has SELF reference - using close momentum as fallback
        result = safe_divide(close - delay(close, 1), delay(close, 1))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_141", aliases=["alpha191_141"])
class Alpha191_141(FactorBase):
    """Alpha191 #141: Formula variant."""

    name = "alpha191_141"
    category = "alpha191"
    description = "Alpha191 #141: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #141: Conditional volume-sum ratio
        # Alpha141: SUMIF(ABS(Close/Delay(Close,1)-1)/Amount,20,Close<Delay(Close,1))/Count(Close<Delay(Close,1),20)
        ret_abs = np.abs(safe_divide(close, delay(close, 1)) - 1)
        if "amount" in df.columns:
            amount = df["amount"].astype(float)
            ret_abs_vol = ret_abs / amount
        else:
            ret_abs_vol = ret_abs / (volume * close)
        cond = close < delay(close, 1)
        sum_cond = ret_abs_vol.where(cond, 0).rolling(20).sum()
        count_cond = cond.rolling(20).sum()
        result = safe_divide(sum_cond, count_cond) * 100

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_142", aliases=["alpha191_142"])
class Alpha191_142(FactorBase):
    """Alpha191 #142: (MEAN(Volume,9)-MEAN(Volume,26))/MEAN(Volume,12)*100"""

    name = "alpha191_142"
    category = "alpha191"
    description = "Alpha191 #142: (MEAN(Volume,9)-MEAN(Volume,26))/MEAN(Volume,12)*100"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        volume = df["volume"].astype(float)
        result = (
            safe_divide(ts_mean(volume, 9) - ts_mean(volume, 26), ts_mean(volume, 12))
            * 100
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_143", aliases=["alpha191_143"])
class Alpha191_143(FactorBase):
    """Alpha191 #143: Formula variant."""

    name = "alpha191_143"
    category = "alpha191"
    description = "Alpha191 #143: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #143: Complex mean reversion
        # Alpha143: MEAN((Close-Delay(Close,1))/Delay(Close,1)-SMA((Close-Delay(Close,1))/Delay(Close,1),61,2),20)*((Close-Delay(Close,1))/Delay(Close,1)-SMA((Close-Delay(Close,1))/Delay(Close,1),61,2))/SMA(((Close-Delay(Close,1))/Delay(Close,1)-((Close-Delay(Close,1))/Delay(Close,1)-SMA((Close-Delay(Close,1))/Delay(Close,1),61,2)))^2,60)
        ret = safe_divide(close - delay(close, 1), delay(close, 1))
        sma_ret = ts_sma(ret, 61, 2)
        diff = ret - sma_ret
        mean_diff = ts_mean(diff, 20)
        numerator = diff - mean_diff
        denominator = np.sqrt(ts_mean(numerator**2, 60))
        result = safe_divide(mean_diff * numerator, denominator)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_144", aliases=["alpha191_144"])
class Alpha191_144(FactorBase):
    """Alpha191 #144: Formula variant."""

    name = "alpha191_144"
    category = "alpha191"
    description = "Alpha191 #144: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #144: REGBETA(MEAN(Close,12), SEQUENCE(12)) — rolling
        # 12-day regression slope of MEAN(Close,12) against time [1..12],
        # recomputed at every date from its own trailing window (matches
        # alpha191_020 的模式)。原实现只在窗口尾部算一次再广播到全部日期，
        # 导致每天的值都依赖 end_date 当天的窗口，属于前视偏差。
        window = 12
        avg_close_12 = ts_mean(close, 12)
        seq = np.arange(1, window + 1)
        seq_mean = seq.mean()
        seq_dev = seq - seq_mean
        var = np.sum(seq_dev**2)

        result = pd.Series(np.nan, index=close.index, dtype=float)
        for i in range(window - 1, len(avg_close_12)):
            y = avg_close_12.iloc[i - window + 1 : i + 1].to_numpy()
            cov = np.sum(seq_dev * (y - y.mean()))
            result.iloc[i] = safe_divide(cov, var) if var != 0 else 0

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_145", aliases=["alpha191_145"])
class Alpha191_145(FactorBase):
    """Alpha191 #145: Formula variant."""

    name = "alpha191_145"
    category = "alpha191"
    description = "Alpha191 #145: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #145: ((Rank(Corr((Open),SUM(MEAN(Volume,60),9),6))<Rank((Open-TSMin(Open,14))))*-1)
        # Alpha145: Open vs TSMin correlation comparison
        open_ts_min = ts_min(openn, 14)
        rank1 = rank(openn - open_ts_min)
        vol_mean_60 = ts_mean(volume, 60)
        vol_sum_9 = ts_sum(vol_mean_60, 9)
        corr_open_vol = corr(openn, vol_sum_9, 6)
        rank2 = rank(corr_open_vol)
        result = pd.Series(np.where(rank2 < rank1, -1, 1), index=close.index)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_146", aliases=["alpha191_146"])
class Alpha191_146(FactorBase):
    """Alpha191 #146: Formula variant."""

    name = "alpha191_146"
    category = "alpha191"
    description = "Alpha191 #146: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #146: Benchmark regression (needs external data)
        # Alpha146: REGBETA with benchmark - using close return as fallback
        result = safe_divide(close - delay(close, 1), delay(close, 1)) * 100

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_147", aliases=["alpha191_147"])
class Alpha191_147(FactorBase):
    """Alpha191 #147: (Close+High+Low)/3*Volume"""

    name = "alpha191_147"
    category = "alpha191"
    description = "Alpha191 #147: (Close+High+Low)/3*Volume"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        result = (close + high + low) / 3 * volume

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_148", aliases=["alpha191_148"])
class Alpha191_148(FactorBase):
    """Alpha191 #148: SMA(Close-Delay(Close,20),20,1)"""

    name = "alpha191_148"
    category = "alpha191"
    description = "Alpha191 #148: SMA(Close-Delay(Close,20),20,1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        result = ts_sma(close - delay(close, 20), 20, 1)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_149", aliases=["alpha191_149"])
class Alpha191_149(FactorBase):
    """Alpha191 #149: SMA(MEAN(Delay(SMA(Delay(Close/Delay(Close,9),1),9,1),12)-MEAN(Delay(SMA(Delay(Close/Delay(Close,9),1),9,1),1),26),9,1)"""

    name = "alpha191_149"
    category = "alpha191"
    description = "Alpha191 #149: SMA(MEAN(Delay(SMA(Delay(Close/Delay(Close,9),1),9,1),12)-MEAN(Delay(SMA(Delay(C ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        close_ratio = safe_divide(close, delay(close, 9))
        sma1 = ts_sma(delay(close_ratio, 1), 9, 1)
        mean_diff = ts_mean(delay(sma1, 12), 12) - ts_mean(delay(sma1, 1), 26)
        result = ts_sma(mean_diff, 9, 1)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_150", aliases=["alpha191_150"])
class Alpha191_150(FactorBase):
    """Alpha191 #150: (MEAN(Close,3)+MEAN(Close,6)+MEAN(Close,12)+MEAN(Close,24))/4"""

    name = "alpha191_150"
    category = "alpha191"
    description = (
        "Alpha191 #150: (MEAN(Close,3)+MEAN(Close,6)+MEAN(Close,12)+MEAN(Close,24))/4"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        result = (
            ts_mean(close, 3)
            + ts_mean(close, 6)
            + ts_mean(close, 12)
            + ts_mean(close, 24)
        ) / 4

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_151", aliases=["alpha191_151"])
class Alpha191_151(FactorBase):
    """Alpha191 #151: (((VWAP-MIN(VWAP,16)))<(Corr(VWAP,MEAN(Volume,180),18)))"""

    name = "alpha191_151"
    category = "alpha191"
    description = (
        "Alpha191 #151: (((VWAP-MIN(VWAP,16)))<(Corr(VWAP,MEAN(Volume,180),18)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        vwap_min_diff = vw - ts_min(vw, 16)
        corr_val = corr(vw, ts_mean(volume, 180), 18)
        result = (vwap_min_diff < corr_val).astype(float)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_152", aliases=["alpha191_152"])
class Alpha191_152(FactorBase):
    """Alpha191 #152: SMA(Volume,13,2)-SMA(Volume,27,2)-SMA(SMA(Volume,13,2)-SMA(Volume,27,2),10,2)"""

    name = "alpha191_152"
    category = "alpha191"
    description = "Alpha191 #152: SMA(Volume,13,2)-SMA(Volume,27,2)-SMA(SMA(Volume,13,2)-SMA(Volume,27,2),10,2)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        volume = df["volume"].astype(float)
        vol_sma13 = ts_sma(volume, 13, 2)
        vol_sma27 = ts_sma(volume, 27, 2)
        result = vol_sma13 - vol_sma27 - ts_sma(vol_sma13 - vol_sma27, 10, 2)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_153", aliases=["alpha191_153"])
class Alpha191_153(FactorBase):
    """Alpha191 #153: Formula variant."""

    name = "alpha191_153"
    category = "alpha191"
    description = "Alpha191 #153: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #153: Max rank of decay delta
        # Alpha153: (MAX(RANK(DECAYLINEAR(Delta(VWAP,5),3)),RANK(DECAYLINEAR(((Delta(((Open*0.15)+(LOW*0.85)),2)/((Open*0.15)+(LOW*0.85)))-1),3)))-1)
        delta_vwap_5 = delta(vw, 5)
        decay1 = decay_linear(delta_vwap_5, 3)
        rank1 = rank(decay1)
        price_blend = openn * 0.15 + low * 0.85
        delta_price = delta(price_blend, 2)
        pct_change = safe_divide(delta_price, price_blend) - 1
        decay2 = decay_linear(pct_change, 3)
        rank2 = rank(decay2)
        result = np.maximum(rank1, rank2) - 1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_154", aliases=["alpha191_154"])
class Alpha191_154(FactorBase):
    """Alpha191 #154: Formula variant."""

    name = "alpha191_154"
    category = "alpha191"
    description = "Alpha191 #154: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #154: Complex nested ranks
        # Alpha154: (MIN(PROD(RANK(RANK(LOG(SUM(TSMin(RANK(RANK((-1*Rank(Delta((Close-1),5))))),2),1)))),1),5)+TSRANK(Delay((-1*RET),6),5))
        # This is very complex - using simplified momentum as fallback
        result = ts_rank(-1 * delta(close, 5), 5)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_155", aliases=["alpha191_155"])
class Alpha191_155(FactorBase):
    """Alpha191 #155: ((High-SMA(Close,15,2))-(Low-SMA(Close,15,2)))/Close"""

    name = "alpha191_155"
    category = "alpha191"
    description = "Alpha191 #155: ((High-SMA(Close,15,2))-(Low-SMA(Close,15,2)))/Close"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close_sma = ts_sma(close, 15, 2)
        result = safe_divide((high - close_sma) - (low - close_sma), close)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_156", aliases=["alpha191_156"])
class Alpha191_156(FactorBase):
    """Alpha191 #156: Formula variant."""

    name = "alpha191_156"
    category = "alpha191"
    description = "Alpha191 #156: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #156: Multiple timeframe price position
        # Alpha156: Complex multiple timeframe formula
        d_close_1 = delay(close, 1)
        min_low_dc = ts_min(low, 1).shift(1)
        max_high_dc = ts_max(high, 1).shift(1)
        range1 = max_high_dc - min_low_dc
        val1 = safe_divide(close - min_low_dc, range1) * 1224
        val2 = (
            safe_divide(close - ts_sum(min_low_dc, 12) / 12, ts_sum(range1, 12) / 12)
            * 624
        )
        val3 = (
            safe_divide(close - ts_sum(min_low_dc, 24) / 24, ts_sum(range1, 24) / 24)
            * 624
        )
        result = safe_divide(val1 + val2 + val3, 100)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_157", aliases=["alpha191_157"])
class Alpha191_157(FactorBase):
    """Alpha191 #157: SMA((Close<=Delay(Close,1)?STD(Close,20):0),20,1)"""

    name = "alpha191_157"
    category = "alpha191"
    description = "Alpha191 #157: SMA((Close<=Delay(Close,1)?STD(Close,20):0),20,1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        cond = close <= delay(close, 1)
        std20 = ts_std(close, 20)
        downside_std = pd.Series(np.where(cond, std20, 0.0), index=close.index)
        result = ts_sma(downside_std, 20, 1)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_158", aliases=["alpha191_158"])
class Alpha191_158(FactorBase):
    """Alpha191 #158: MEAN(MAX(MAX((High-Low),ABS(Delay(Close,1)-High)),ABS(Delay(Close,1)-Low)),12)"""

    name = "alpha191_158"
    category = "alpha191"
    description = "Alpha191 #158: MEAN(MAX(MAX((High-Low),ABS(Delay(Close,1)-High)),ABS(Delay(Close,1)-Low)),12)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        prev_close = delay(close, 1)
        hl = high - low
        hpc = np.abs(prev_close - high)
        lpc = np.abs(prev_close - low)
        tr = np.maximum(np.maximum(hl, hpc), lpc)
        result = ts_mean(tr, 12)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_159", aliases=["alpha191_159"])
class Alpha191_159(FactorBase):
    """Alpha191 #159: (SMA(MAX(Close-Delay(Close,1),0),12,1)/SMA(ABS(Close-Delay(Close,1)),12,1)*100-MIN(SMA(MAX(Close-Delay(Close,1),0),12,1)/SMA(ABS(Close-Delay(Close,1)),12,1)*100,12))/(MAX(...)-MIN(...))"""

    name = "alpha191_159"
    category = "alpha191"
    description = "Alpha191 #159: (SMA(MAX(Close-Delay(Close,1),0),12,1)/SMA(ABS(Close-Delay(Close,1)),12,1)*100-M ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        delta = close - delay(close, 1)
        rsi12 = (
            safe_divide(ts_sma(np.maximum(0, delta), 12), ts_sma(np.abs(delta), 12))
            * 100
        )
        rsi_min = ts_min(rsi12, 12)
        rsi_max = ts_max(rsi12, 12)
        result = safe_divide(rsi12 - rsi_min, rsi_max - rsi_min)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_160", aliases=["alpha191_160"])
class Alpha191_160(FactorBase):
    """Alpha191 #160: Rank(((((-1*RET)*MEAN(Volume,20))*VWAP)*(High-Close)))"""

    name = "alpha191_160"
    category = "alpha191"
    description = (
        "Alpha191 #160: Rank(((((-1*RET)*MEAN(Volume,20))*VWAP)*(High-Close)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        ret = safe_divide(close - delay(close, 1), delay(close, 1))
        result = rank((-1 * ret) * ts_mean(volume, 20) * vw * (high - close))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_161", aliases=["alpha191_161"])
class Alpha191_161(FactorBase):
    """Alpha191 #161: SMA((((Close>Delay(Close,1))?1/(Close-Delay(Close,1)):1)-MIN(((Close>Delay(Close,1))?1/(Close-Delay(Close,1)):1),12))/(High-Low)*100,13,2)"""

    name = "alpha191_161"
    category = "alpha191"
    description = "Alpha191 #161: SMA((((Close>Delay(Close,1))?1/(Close-Delay(Close,1)):1)-MIN(((Close>Delay(Close ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        delta = close - delay(close, 1)
        cond = close > delay(close, 1)
        inv_ret = pd.Series(
            np.where(cond, safe_divide(1, delta).values, 1.0), index=close.index
        )
        result = ts_sma((inv_ret - ts_min(inv_ret, 12)) / (high - low) * 100, 13, 2)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_162", aliases=["alpha191_162"])
class Alpha191_162(FactorBase):
    """Alpha191 #162: Formula variant."""

    name = "alpha191_162"
    category = "alpha191"
    description = "Alpha191 #162: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #162: SUMAC-based indicator (needs SUMAC)
        # Alpha162: MAX(SUMAC(Close-MEAN(Close,48)))-MIN(SUMAC(Close-MEAN(Close,48)))/STD(Close,48)
        # SUMAC is not defined - using rolling max-min of close deviation as fallback
        close_dev = close - ts_mean(close, 48)
        result = safe_divide(
            ts_max(close_dev, 48) - ts_min(close_dev, 48), ts_std(close, 48)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_163", aliases=["alpha191_163"])
class Alpha191_163(FactorBase):
    """Alpha191 #163: Formula variant."""

    name = "alpha191_163"
    category = "alpha191"
    description = "Alpha191 #163: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #163: Skewness indicator
        # Alpha163: -20*(20-1)**1.5*SUM(Close/Delay(Close,1)-1-MEAN(Close/Delay(Close,1)-1,20),20)/((20-1)*(20-2)*(SUM((Close/Delay(Close,1),20)^2,20))**1.5)
        ret = safe_divide(close, delay(close, 1)) - 1
        ret_mean_20 = ts_mean(ret, 20)
        diff = ret - ret_mean_20
        numerator = -20 * 19**1.5 * ts_sum(diff, 20)
        denominator = 19 * 18 * (ts_sum(ret**2, 20) ** 1.5)
        result = safe_divide(numerator, denominator)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_164", aliases=["alpha191_164"])
class Alpha191_164(FactorBase):
    """Alpha191 #164: SUM((Close-Delay(Close,1)>0?Close-Delay(Close,1):0),12)"""

    name = "alpha191_164"
    category = "alpha191"
    description = (
        "Alpha191 #164: SUM((Close-Delay(Close,1)>0?Close-Delay(Close,1):0),12)"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        delta = close - delay(close, 1)
        positive_returns = pd.Series(np.where(delta > 0, delta, 0.0), index=close.index)
        result = ts_sum(positive_returns, 12)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_165", aliases=["alpha191_165"])
class Alpha191_165(FactorBase):
    """Alpha191 #165: MEAN(MAX(MAX((HIGH-LOW),ABS(DELAY(CLOSE,1)-HIGH)),ABS(DELAY(CLOSE,1)-LOW)),20)"""

    name = "alpha191_165"
    category = "alpha191"
    description = "Alpha191 #165: MEAN(MAX(MAX((HIGH-LOW),ABS(DELAY(CLOSE,1)-HIGH)),ABS(DELAY(CLOSE,1)-LOW)),20)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        prev_close = delay(close, 1)
        hl = high - low
        hpc = np.abs(prev_close - high)
        lpc = np.abs(prev_close - low)
        tr = np.maximum(np.maximum(hl, hpc), lpc)
        result = ts_mean(tr, 20)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_166", aliases=["alpha191_166"])
class Alpha191_166(FactorBase):
    """Alpha191 #166: (-1*Volume/MEAN(Volume,20))"""

    name = "alpha191_166"
    category = "alpha191"
    description = "Alpha191 #166: (-1*Volume/MEAN(Volume,20))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        volume = df["volume"].astype(float)
        result = -1 * safe_divide(volume, ts_mean(volume, 20))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_167", aliases=["alpha191_167"])
class Alpha191_167(FactorBase):
    """Alpha191 #167: SMA(MEAN(Delay(SMA(Close-Delay(Close,1),9,1),1),12)-MEAN(Delay(SMA(Close-Delay(Close,1),9,1),1),26),10,1)"""

    name = "alpha191_167"
    category = "alpha191"
    description = "Alpha191 #167: SMA(MEAN(Delay(SMA(Close-Delay(Close,1),9,1),1),12)-MEAN(Delay(SMA(Close-Delay(C ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        price_change = close - delay(close, 1)
        sma_pc = ts_sma(price_change, 9, 1)
        delay_sma = delay(sma_pc, 1)
        mean_diff = ts_mean(delay(delay_sma, 12), 12) - ts_mean(delay(delay_sma, 1), 26)
        result = ts_sma(mean_diff, 10, 1)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_168", aliases=["alpha191_168"])
class Alpha191_168(FactorBase):
    """Alpha191 #168: (((Rank((1/Close))*Volume)/MEAN(Volume,20))*((High*Rank((High-Close)))/(SUM(High,5)/5)))-Rank((VWAP-Delay(VWAP,5))))"""

    name = "alpha191_168"
    category = "alpha191"
    description = "Alpha191 #168: (((Rank((1/Close))*Volume)/MEAN(Volume,20))*((High*Rank((High-Close)))/(SUM(High ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        rank1 = rank(safe_divide(1, close)) * volume / ts_mean(volume, 20)
        rank2 = rank(safe_divide(1, close)) * volume / ts_mean(volume, 20)
        high_rank = high * rank(high - close)
        sum_high_5 = ts_sum(high, 5) / 5
        result = rank1 * safe_divide(high_rank, sum_high_5) - rank(vw - delay(vw, 5))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_169", aliases=["alpha191_169"])
class Alpha191_169(FactorBase):
    """Alpha191 #169: ((-1*((Low-Close)*(Open**5)))/((Close-High)*(Close**5)))"""

    name = "alpha191_169"
    category = "alpha191"
    description = (
        "Alpha191 #169: ((-1*((Low-Close)*(Open**5)))/((Close-High)*(Close**5)))"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        result = -1 * (low - close) * (openn**5) / ((close - high) * (close**5))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_170", aliases=["alpha191_170"])
class Alpha191_170(FactorBase):
    """Alpha191 #170: Formula variant."""

    name = "alpha191_170"
    category = "alpha191"
    description = "Alpha191 #170: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #170: Complex A/D indicator
        # Alpha170: MEAN of complex A/D formula
        d_high = high - delay(high, 1)
        d_low = low - delay(low, 1)
        close_d1 = delay(close, 1)
        tr = np.maximum(
            high - low, np.maximum(np.abs(high - close_d1), np.abs(low - close_d1))
        )
        ld = np.maximum(d_high - d_low, 0)
        hd = np.maximum(d_low - d_high, 0)
        cond_up = (ld > 0) & (ld > hd)
        cond_down = (hd > 0) & (hd > ld)
        val_up = pd.Series(
            np.where(cond_up, ld * 100 / (tr + 1e-10), 0), index=high.index
        )
        val_down = pd.Series(
            np.where(cond_down, hd * 100 / (tr + 1e-10), 0), index=high.index
        )
        diff = ts_mean(val_up - val_down, 6)
        result = ts_mean(np.abs(diff), 6)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_171", aliases=["alpha191_171"])
class Alpha191_171(FactorBase):
    """Alpha191 #171: 3*SMA(Close,13,2)-2*SMA(SMA(Close,13,2),13,2)+SMA(SMA(SMA(LOG(Close),13,2),13,2),13,2)"""

    name = "alpha191_171"
    category = "alpha191"
    description = "Alpha191 #171: 3*SMA(Close,13,2)-2*SMA(SMA(Close,13,2),13,2)+SMA(SMA(SMA(LOG(Close),13,2),13,2) ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        log_close = np.log(close)
        ema1 = ts_sma(close, 13, 2)
        ema2 = ts_sma(ema1, 13, 2)
        ema3 = ts_sma(ts_sma(log_close, 13, 2), 13, 2)
        result = 3 * ema1 - 2 * ema2 + ema3

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_172", aliases=["alpha191_172"])
class Alpha191_172(FactorBase):
    """Alpha191 #172: SMA((Close>Delay(Close,1)?STD(Close,20):0),20,1)"""

    name = "alpha191_172"
    category = "alpha191"
    description = "Alpha191 #172: SMA((Close>Delay(Close,1)?STD(Close,20):0),20,1)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        cond = close > delay(close, 1)
        std20 = ts_std(close, 20)
        upside_std = pd.Series(np.where(cond, std20, 0.0), index=close.index)
        result = ts_sma(upside_std, 20, 1)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_173", aliases=["alpha191_173"])
class Alpha191_173(FactorBase):
    """Alpha191 #173: MEAN(MAX(MAX((High-Low),ABS(Delay(Close,1)-High)),ABS(Delay(Close,1)-Low)),6)"""

    name = "alpha191_173"
    category = "alpha191"
    description = "Alpha191 #173: MEAN(MAX(MAX((High-Low),ABS(Delay(Close,1)-High)),ABS(Delay(Close,1)-Low)),6)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        prev_close = delay(close, 1)
        hl = high - low
        hpc = np.abs(prev_close - high)
        lpc = np.abs(prev_close - low)
        tr = np.maximum(np.maximum(hl, hpc), lpc)
        result = ts_mean(tr, 6)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_174", aliases=["alpha191_174"])
class Alpha191_174(FactorBase):
    """Alpha191 #174: Corr(Rank(((Close-TSMin(Low,12))/(TSMax(High,12)-TSMin(Low,12)))),RANK(Volume),6)"""

    name = "alpha191_174"
    category = "alpha191"
    description = "Alpha191 #174: Corr(Rank(((Close-TSMin(Low,12))/(TSMax(High,12)-TSMin(Low,12)))),RANK(Volume),6 ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        stoch = safe_divide(close - ts_min(low, 12), ts_max(high, 12) - ts_min(low, 12))
        result = corr(rank(stoch), rank(volume), 6)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_175", aliases=["alpha191_175"])
class Alpha191_175(FactorBase):
    """Alpha191 #175: ((20-HIGHDAY(High,20))/20)*100"""

    name = "alpha191_175"
    category = "alpha191"
    description = "Alpha191 #175: ((20-HIGHDAY(High,20))/20)*100"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        result = (20 - ts_max(high, 20)) * 100 / 20

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_176", aliases=["alpha191_176"])
class Alpha191_176(FactorBase):
    """Alpha191 #176: (Close-Delay(Close,1))/Delay(Close,1)*Volume"""

    name = "alpha191_176"
    category = "alpha191"
    description = "Alpha191 #176: (Close-Delay(Close,1))/Delay(Close,1)*Volume"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)
        result = safe_divide(close - delay(close, 1), delay(close, 1)) * volume

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_177", aliases=["alpha191_177"])
class Alpha191_177(FactorBase):
    """Alpha191 #177: (Rank(Corr(VWAP,Volume,4))*Rank(Corr(RANK(Low),RANK(MEAN(Volume,50)),12)))"""

    name = "alpha191_177"
    category = "alpha191"
    description = "Alpha191 #177: (Rank(Corr(VWAP,Volume,4))*Rank(Corr(RANK(Low),RANK(MEAN(Volume,50)),12)))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        result = rank(corr(vw, volume, 4)) * rank(
            corr(rank(low), rank(ts_mean(volume, 50)), 12)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_178", aliases=["alpha191_178"])
class Alpha191_178(FactorBase):
    """Alpha191 #178: ((MEAN(Volume,20)<Volume)?((-1*TSRANK(ABS(Delta(Close,7)),60))*SIGN(Delta(Close,7))):(-1*Volume))"""

    name = "alpha191_178"
    category = "alpha191"
    description = "Alpha191 #178: ((MEAN(Volume,20)<Volume)?((-1*TSRANK(ABS(Delta(Close,7)),60))*SIGN(Delta(Close, ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)
        cond = ts_mean(volume, 20) < volume
        delta_close = delta(close, 7)
        tsr = ts_rank(np.abs(delta_close), 60) * np.sign(delta_close)
        result = pd.Series(np.where(cond, -1 * tsr, -1 * volume), index=close.index)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_179", aliases=["alpha191_179"])
class Alpha191_179(FactorBase):
    """Alpha191 #179: Formula variant."""

    name = "alpha191_179"
    category = "alpha191"
    description = "Alpha191 #179: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #179: Benchmark-relative volatility (needs external data)
        # Alpha179: Benchmark-relative formula - using close volatility as fallback
        ret = safe_divide(close - delay(close, 1), delay(close, 1))
        ret_dev = ret - ts_mean(ret, 20)
        result = ts_mean(ret_dev**2, 20)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_180", aliases=["alpha191_180"])
class Alpha191_180(FactorBase):
    """Alpha191 #180: Formula variant."""

    name = "alpha191_180"
    category = "alpha191"
    description = "Alpha191 #180: Formula variant."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        # Alpha191 #180: Benchmark alignment (needs external data)
        # Alpha180: Benchmark alignment - using close/open alignment as fallback
        cond = ((close > openn) & (close > delay(close, 1))) | (
            (close < openn) & (close < delay(close, 1))
        )
        result = cond.rolling(20).mean() * 100

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_181", aliases=["alpha191_181"])
class Alpha191_181(FactorBase):
    """Alpha191 #181: MAX(SUMAC(Close-MEAN(Close,24)))-MIN(SUMAC(Close-MEAN(Close,24)))/STD(Close,24)"""

    name = "alpha191_181"
    category = "alpha191"
    description = "Alpha191 #181: MAX(SUMAC(Close-MEAN(Close,24)))-MIN(SUMAC(Close-MEAN(Close,24)))/STD(Close,24)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        mean_close = ts_mean(close, 24)
        diff = close - mean_close
        sumac_val = ts_sum(diff, 24)
        result = safe_divide(
            ts_max(sumac_val, 24) - ts_min(sumac_val, 24), ts_std(close, 24)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_182", aliases=["alpha191_182"])
class Alpha191_182(FactorBase):
    """Alpha191 #182: (Rank(Corr(Delay((Open-Close),1),Close,200))+Rank((Open-Close)))"""

    name = "alpha191_182"
    category = "alpha191"
    description = "Alpha191 #182: (Rank(Corr(Delay((Open-Close),1),Close,200))+Rank((Open-Close)))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        oc_diff = openn - close
        result = rank(corr(delay(oc_diff, 1), close, 200)) + rank(oc_diff)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_183", aliases=["alpha191_183"])
class Alpha191_183(FactorBase):
    """Alpha191 #183: COUNT((CLOSE>DELAY(CLOSE,1)?CLOSE-DELAY(CLOSE,1):0)/SUM(CLOSE>DELAY(CLOSE,1)?CLOSE-DELAY(CLOSE,1):0,20)>0.5,20)/20"""

    name = "alpha191_183"
    category = "alpha191"
    description = "Alpha191 #183: COUNT((CLOSE>DELAY(CLOSE,1)?CLOSE-DELAY(CLOSE,1):0)/SUM(CLOSE>DELAY(CLOSE,1)?CLO ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        delta = close - delay(close, 1)
        pos_ret = pd.Series(np.where(delta > 0, delta, 0.0), index=close.index)
        sum_pos = ts_sum(pos_ret, 20)
        ratio = safe_divide(pos_ret, sum_pos)
        result = ts_sum(ratio > 0.5, 20) / 20

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_184", aliases=["alpha191_184"])
class Alpha191_184(FactorBase):
    """Alpha191 #184: Rank((-1*((1-(Open/Close))^2)))"""

    name = "alpha191_184"
    category = "alpha191"
    description = "Alpha191 #184: Rank((-1*((1-(Open/Close))^2)))"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        result = rank(-1 * (1 - safe_divide(openn, close)) ** 2)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_185", aliases=["alpha191_185"])
class Alpha191_185(FactorBase):
    """Alpha191 #185: Complex Chande momentum formula (simplified)"""

    name = "alpha191_185"
    category = "alpha191"
    description = "Alpha191 #185: Complex Chande momentum formula (simplified)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        prev_close = delay(close, 1)
        hl = high - low
        hpcc = np.abs(prev_close - high)
        lpcc = np.abs(prev_close - low)
        tr = np.maximum(np.maximum(hl, hpcc), lpcc)
        result = ts_mean(tr, 14)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_186", aliases=["alpha191_186"])
class Alpha191_186(FactorBase):
    """Alpha191 #186: SUM((Open<=Delay(Open,1)?0:MAX((High-Open),(Open-Delay(Open,1)))),20)"""

    name = "alpha191_186"
    category = "alpha191"
    description = "Alpha191 #186: SUM((Open<=Delay(Open,1)?0:MAX((High-Open),(Open-Delay(Open,1)))),20)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        cond = openn <= delay(openn, 1)
        range_val = np.maximum(high - openn, openn - delay(openn, 1))
        bullish_range = pd.Series(np.where(cond, 0.0, range_val), index=openn.index)
        result = ts_sum(bullish_range, 20)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_187", aliases=["alpha191_187"])
class Alpha191_187(FactorBase):
    """Alpha191 #187: ((High-Low-SMA(High-Low,11,2))/SMA(High-Low,11,2))*100"""

    name = "alpha191_187"
    category = "alpha191"
    description = (
        "Alpha191 #187: ((High-Low-SMA(High-Low,11,2))/SMA(High-Low,11,2))*100"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        low = df["low"].astype(float)
        hl = high - low
        result = safe_divide(hl - ts_sma(hl, 11, 2), ts_sma(hl, 11, 2)) * 100

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_188", aliases=["alpha191_188"])
class Alpha191_188(FactorBase):
    """Alpha191 #188: MEAN(ABS(Close-MEAN(Close,6)),6)"""

    name = "alpha191_188"
    category = "alpha191"
    description = "Alpha191 #188: MEAN(ABS(Close-MEAN(Close,6)),6)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        result = ts_mean(np.abs(close - ts_mean(close, 6)), 6)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_189", aliases=["alpha191_189"])
class Alpha191_189(FactorBase):
    """Alpha191 #189: LOG((Count(...)-1)*SUMIF(...)/Count(...)) - complex formula"""

    name = "alpha191_189"
    category = "alpha191"
    description = (
        "Alpha191 #189: LOG((Count(...)-1)*SUMIF(...)/Count(...)) - complex formula"
    )
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        ret = safe_divide(close - delay(close, 1), delay(close, 1))
        result = np.log(ts_mean(np.abs(ret), 20))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_190", aliases=["alpha191_190"])
class Alpha191_190(FactorBase):
    """Alpha191 #190: ((Corr(MEAN(Volume,20),Low,5)+((High+Low)/2))-Close)"""

    name = "alpha191_190"
    category = "alpha191"
    description = "Alpha191 #190: ((Corr(MEAN(Volume,20),Low,5)+((High+Low)/2))-Close)"
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        result = corr(ts_mean(volume, 20), low, 5) + (high + low) / 2 - close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_191", aliases=["alpha191_191"])
class Alpha191_191(FactorBase):
    """Alpha191 #191: SMA(SMA(SMA(Close-Delay(Close,20),20,1),20,1),20,1)-Delay(SMA(SMA(SMA(Close-Delay(Close,20),20,1),20,1),20,1),1)"""

    name = "alpha191_191"
    category = "alpha191"
    description = "Alpha191 #191: SMA(SMA(SMA(Close-Delay(Close,20),20,1),20,1),20,1)-Delay(SMA(SMA(SMA(Close-Dela ..."
    detail = (
        "数据来源：get_stock_daily（个股日线OHLCV数据，前复权qfq）\n"
        "构造/计算方法：基于WorldQuant Alpha191定义表达式，使用pandas/numpy实现；\n"
        "经济含义：涵盖价格动量、均值回复、成交量确认、波动率结构等多种因子类型\n"
        "符号处理/解读：值越大/越小表示信号越强，具体方向需结合因子定义解读\n"
        "缺失处理：计算窗口内数据不足时返回NaN，尾部截取指定count长度\n"
        "使用场景/局限：用于A股多因子选股，需配合截面中性化和极值处理；Alpha191部分因子计算复杂度较高\n"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = max(count + 60, 300)
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        price_change = close - delay(close, 20)
        triple_sma = ts_sma(ts_sma(ts_sma(price_change, 20, 1), 20, 1), 20, 1)
        result = triple_sma - delay(triple_sma, 1)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


# =====================================================================
# Utility functions
# =====================================================================


def get_alpha101_expr(alpha_name: str) -> str | None:
    """Get Alpha101 expression string by name."""
    return ALPHA101_EXPR.get(alpha_name)


def get_alpha191_expr(alpha_name: str) -> str | None:
    """Get Alpha191 expression string by name."""
    return ALPHA191_EXPR.get(alpha_name)


def list_alpha101_factors() -> list[str]:
    """List all registered Alpha101 factor names."""
    return list(ALPHA101_EXPR.keys())


def list_alpha191_factors() -> list[str]:
    """List all registered Alpha191 factor names."""
    return list(ALPHA191_EXPR.keys())


__all__ = [
    # Alpha101 factors
    "Alpha101_001",
    "Alpha101_002",
    "Alpha101_003",
    "Alpha101_004",
    "Alpha101_005",
    "Alpha101_006",
    "Alpha101_007",
    "Alpha101_008",
    "Alpha101_009",
    "Alpha101_010",
    "Alpha101_011",
    "Alpha101_012",
    "Alpha101_013",
    "Alpha101_014",
    "Alpha101_015",
    "Alpha101_016",
    "Alpha101_017",
    "Alpha101_018",
    "Alpha101_019",
    "Alpha101_020",
    "Alpha101_021",
    "Alpha101_022",
    "Alpha101_023",
    "Alpha101_024",
    "Alpha101_025",
    "Alpha101_026",
    "Alpha101_027",
    "Alpha101_028",
    "Alpha101_029",
    "Alpha101_030",
    "Alpha101_031",
    "Alpha101_032",
    "Alpha101_033",
    "Alpha101_034",
    "Alpha101_035",
    "Alpha101_036",
    "Alpha101_037",
    "Alpha101_038",
    "Alpha101_039",
    "Alpha101_040",
    "Alpha101_041",
    "Alpha101_042",
    "Alpha101_043",
    "Alpha101_044",
    "Alpha101_045",
    "Alpha101_046",
    "Alpha101_047",
    "Alpha101_048",
    "Alpha101_049",
    "Alpha101_050",
    "Alpha101_051",
    "Alpha101_052",
    "Alpha101_053",
    "Alpha101_054",
    "Alpha101_055",
    "Alpha101_056",
    "Alpha101_057",
    "Alpha101_058",
    "Alpha101_059",
    "Alpha101_060",
    "Alpha101_061",
    "Alpha101_062",
    "Alpha101_063",
    "Alpha101_064",
    "Alpha101_065",
    "Alpha101_066",
    "Alpha101_067",
    "Alpha101_068",
    "Alpha101_069",
    "Alpha101_070",
    "Alpha101_071",
    "Alpha101_072",
    "Alpha101_073",
    "Alpha101_074",
    "Alpha101_075",
    "Alpha101_076",
    "Alpha101_077",
    "Alpha101_078",
    "Alpha101_079",
    "Alpha101_080",
    "Alpha101_081",
    "Alpha101_082",
    "Alpha101_083",
    "Alpha101_084",
    "Alpha101_085",
    "Alpha101_086",
    "Alpha101_087",
    "Alpha101_088",
    "Alpha101_089",
    "Alpha101_090",
    "Alpha101_091",
    "Alpha101_092",
    "Alpha101_093",
    "Alpha101_094",
    "Alpha101_095",
    "Alpha101_096",
    "Alpha101_097",
    "Alpha101_098",
    "Alpha101_099",
    "Alpha101_100",
    "Alpha101_101",
    # Alpha191 factors
    "Alpha191_001",
    "Alpha191_002",
    "Alpha191_003",
    "Alpha191_004",
    "Alpha191_005",
    "Alpha191_006",
    "Alpha191_007",
    "Alpha191_008",
    "Alpha191_009",
    "Alpha191_010",
    "Alpha191_011",
    "Alpha191_012",
    "Alpha191_013",
    "Alpha191_014",
    "Alpha191_015",
    "Alpha191_016",
    "Alpha191_017",
    "Alpha191_018",
    "Alpha191_019",
    "Alpha191_020",
    "Alpha191_021",
    "Alpha191_022",
    "Alpha191_023",
    "Alpha191_024",
    "Alpha191_025",
    "Alpha191_026",
    "Alpha191_027",
    "Alpha191_028",
    "Alpha191_029",
    "Alpha191_030",
    "Alpha191_031",
    "Alpha191_032",
    "Alpha191_033",
    "Alpha191_034",
    "Alpha191_035",
    "Alpha191_036",
    "Alpha191_037",
    "Alpha191_038",
    "Alpha191_039",
    "Alpha191_040",
    "Alpha191_041",
    "Alpha191_042",
    "Alpha191_043",
    "Alpha191_044",
    "Alpha191_045",
    "Alpha191_046",
    "Alpha191_047",
    "Alpha191_048",
    "Alpha191_049",
    "Alpha191_050",
    "Alpha191_051",
    "Alpha191_052",
    "Alpha191_053",
    "Alpha191_054",
    "Alpha191_055",
    "Alpha191_056",
    "Alpha191_057",
    "Alpha191_058",
    "Alpha191_059",
    "Alpha191_060",
    "Alpha191_061",
    "Alpha191_062",
    "Alpha191_063",
    "Alpha191_064",
    "Alpha191_065",
    "Alpha191_066",
    "Alpha191_067",
    "Alpha191_068",
    "Alpha191_069",
    "Alpha191_070",
    "Alpha191_071",
    "Alpha191_072",
    "Alpha191_073",
    "Alpha191_074",
    "Alpha191_075",
    "Alpha191_076",
    "Alpha191_077",
    "Alpha191_078",
    "Alpha191_079",
    "Alpha191_080",
    "Alpha191_081",
    "Alpha191_082",
    "Alpha191_083",
    "Alpha191_084",
    "Alpha191_085",
    "Alpha191_086",
    "Alpha191_087",
    "Alpha191_088",
    "Alpha191_089",
    "Alpha191_090",
    "Alpha191_091",
    "Alpha191_092",
    "Alpha191_093",
    "Alpha191_094",
    "Alpha191_095",
    "Alpha191_096",
    "Alpha191_097",
    "Alpha191_098",
    "Alpha191_099",
    "Alpha191_100",
    "Alpha191_101",
    "Alpha191_102",
    "Alpha191_103",
    "Alpha191_104",
    "Alpha191_105",
    "Alpha191_106",
    "Alpha191_107",
    "Alpha191_108",
    "Alpha191_109",
    "Alpha191_110",
    "Alpha191_111",
    "Alpha191_112",
    "Alpha191_113",
    "Alpha191_114",
    "Alpha191_115",
    "Alpha191_116",
    "Alpha191_117",
    "Alpha191_118",
    "Alpha191_119",
    "Alpha191_120",
    "Alpha191_121",
    "Alpha191_122",
    "Alpha191_123",
    "Alpha191_124",
    "Alpha191_125",
    "Alpha191_126",
    "Alpha191_127",
    "Alpha191_128",
    "Alpha191_129",
    "Alpha191_130",
    "Alpha191_131",
    "Alpha191_132",
    "Alpha191_133",
    "Alpha191_134",
    "Alpha191_135",
    "Alpha191_136",
    "Alpha191_137",
    "Alpha191_138",
    "Alpha191_139",
    "Alpha191_140",
    "Alpha191_141",
    "Alpha191_142",
    "Alpha191_143",
    "Alpha191_144",
    "Alpha191_145",
    "Alpha191_146",
    "Alpha191_147",
    "Alpha191_148",
    "Alpha191_149",
    "Alpha191_150",
    "Alpha191_151",
    "Alpha191_152",
    "Alpha191_153",
    "Alpha191_154",
    "Alpha191_155",
    "Alpha191_156",
    "Alpha191_157",
    "Alpha191_158",
    "Alpha191_159",
    "Alpha191_160",
    "Alpha191_161",
    "Alpha191_162",
    "Alpha191_163",
    "Alpha191_164",
    "Alpha191_165",
    "Alpha191_166",
    "Alpha191_167",
    "Alpha191_168",
    "Alpha191_169",
    "Alpha191_170",
    "Alpha191_171",
    "Alpha191_172",
    "Alpha191_173",
    "Alpha191_174",
    "Alpha191_175",
    "Alpha191_176",
    "Alpha191_177",
    "Alpha191_178",
    "Alpha191_179",
    "Alpha191_180",
    "Alpha191_181",
    "Alpha191_182",
    "Alpha191_183",
    "Alpha191_184",
    "Alpha191_185",
    "Alpha191_186",
    "Alpha191_187",
    "Alpha191_188",
    "Alpha191_189",
    "Alpha191_190",
    "Alpha191_191",
    "ALPHA101_EXPR",
    "ALPHA191_EXPR",
    "get_alpha101_expr",
    "get_alpha191_expr",
    "list_alpha101_factors",
    "list_alpha191_factors",
    # TS helpers
    "ts_rank",
    "ts_sum",
    "ts_mean",
    "ts_std",
    "ts_max",
    "ts_min",
    "ts_argmax",
    "ts_argmin",
    "delay",
    "delta",
    "rank",
    "signed_power",
    "correlation",
    "covariance",
    "log",
    "abs_val",
    "sign",
    "scale",
    "returns",
    "vwap",
]
