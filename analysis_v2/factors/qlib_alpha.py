"""Qlib Alpha101/Alpha191 factor implementations (qlib-free).

Migrated from qlib DSL expression engine to pure pandas/numpy.
Implements a representative subset of Alpha101 and Alpha191 factors
using the FactorRegistry pattern and AbstractDataSource.

每个因子包含 detail 字段，提供数据来源、构造方法、经济含义等详细说明。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.config import FACTOR_FALLBACK_COUNT
from ..core.utils import safe_divide
from .base import Factor, FactorRegistry

# =====================================================================
# Time-series helper functions
# =====================================================================


def ts_rank(series: pd.Series, window: int) -> pd.Series:
    """Rolling rank of the last value within the window, normalized to [0,1]."""
    values = np.asarray(series.values, dtype=np.float64)
    n = len(values)
    if n < window:
        return pd.Series(np.full(n, np.nan), index=series.index)
    result = np.full(n, np.nan, dtype=np.float64)
    for i in range(window - 1, n):
        w = values[i - window + 1 : i + 1]
        if np.isnan(w[-1]):
            continue
        valid = ~np.isnan(w)
        nv = np.sum(valid)
        if nv > 0:
            result[i] = np.sum(w[valid] <= w[-1]) / nv
    return pd.Series(result, index=series.index)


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
    """Rolling index of max value (0-based within window), NaN-safe."""
    values = np.asarray(series.values, dtype=np.float64)
    n = len(values)
    if n < window:
        return pd.Series(np.full(n, np.nan), index=series.index)
    result = np.full(n, np.nan, dtype=np.float64)
    for i in range(window - 1, n):
        w = values[i - window + 1 : i + 1]
        valid = ~np.isnan(w)
        nv = np.sum(valid)
        if nv > 0:
            result[i] = np.where(valid)[0][np.argmax(w[valid])]
    return pd.Series(result, index=series.index)


def ts_argmin(series: pd.Series, window: int) -> pd.Series:
    """Rolling index of min value (0-based within window), NaN-safe."""
    values = np.asarray(series.values, dtype=np.float64)
    n = len(values)
    if n < window:
        return pd.Series(np.full(n, np.nan), index=series.index)
    result = np.full(n, np.nan, dtype=np.float64)
    for i in range(window - 1, n):
        w = values[i - window + 1 : i + 1]
        valid = ~np.isnan(w)
        nv = np.sum(valid)
        if nv > 0:
            result[i] = np.where(valid)[0][np.argmin(w[valid])]
    return pd.Series(result, index=series.index)


def ts_sma(series: pd.Series, window: int, weight: int = 1) -> pd.Series:
    """
    Qlib-style SMA (Simple Moving Average with exponential decay).
    Formula: SMA(X, N, M) = (M * X + (N - M) * SMA_prev) / N
    When weight=1, this is equivalent to: SMA = (X + (N-1) * SMA_prev) / N
    Uses rolling mean for proper warmup.
    """
    if window <= 0:
        return pd.Series(np.nan, index=series.index)
    return series.rolling(window).mean()


def corr(s1: pd.Series, s2: pd.Series, window: int) -> pd.Series:
    """Alias for correlation."""
    return correlation(s1, s2, window)


def delay(series: pd.Series, days: int) -> pd.Series:
    """Shift series by `days` periods (qlib Ref)."""
    return series.shift(days)


def delta(series: pd.Series, period: int = 1) -> pd.Series:
    """Difference over `period` periods."""
    return series.diff(period)


def rank(data: pd.Series | pd.DataFrame) -> pd.Series | pd.DataFrame:
    """
    排名算子。
    如果是 Series，执行时间序列排名（rolling rank 的简化版，对所有历史数据排名）。
    如果是 DataFrame，执行截面排名（标准 Alpha101 定义）。
    """
    if isinstance(data, pd.DataFrame):
        return data.rank(axis=1, pct=True)
    return data.rank(pct=True)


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
    """Scale series so that sum of absolute values equals target_sum."""
    total = np.abs(series).sum()
    if total == 0:
        return series
    return series * target_sum / total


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
    """Weighted moving average with linearly decaying weights."""
    values = np.asarray(series.values, dtype=np.float64)
    n = len(values)
    if n < window:
        return pd.Series(np.full(n, np.nan), index=series.index)
    weights = np.arange(1, window + 1, dtype=np.float64)
    weights = weights / np.sum(weights)
    result = np.full(n, np.nan, dtype=np.float64)
    for i in range(window - 1, n):
        w = values[i - window + 1 : i + 1]
        if np.any(np.isnan(w)):
            continue
        result[i] = np.dot(w, weights)
    return pd.Series(result, index=series.index)


# =====================================================================
# Alpha101 factors (subset: Alpha001 - Alpha010)

from analysis_v2.factor_batch._group_rolling import (
    pct_change,
    rolling_argmax,
    rolling_argmin,
    rolling_corr,
    rolling_cov,
    rolling_decay_linear,
    rolling_max,
    rolling_mean,
    rolling_min,
    rolling_rank,
    rolling_std,
    rolling_sum,
    shift,
)

# -- Vectorized helpers used in evaluate --

def _group_rank(values, group_labels):
    # Per-group rank (pct=True), equivalent to .rank(pct=True) per stock.
    import pandas as pd
    df = pd.DataFrame({'v': np.asarray(values, dtype=float), 'g': np.asarray(group_labels)})
    return df.groupby('g')['v'].rank(pct=True).values


def group_safe_div(a, b):
    # Safe division: a / b, returning NaN where b == 0.
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.where(np.abs(np.asarray(b)) > 1e-15, np.asarray(a) / np.asarray(b), np.nan)


def vwap_from_ctx(ctx):
    # Compute VWAP from ctx (high+low+close)/3.
    return (ctx['high'] + ctx['low'] + ctx['close']) / 3.0

# =====================================================================

ALPHA101_EXPR = {
    "alpha001": "(Rank(Ts_Argmax(SignedPower((($returns < 0) ? Std($returns, 20) : $close), 2.), 5)) - 0.5)",
    "alpha002": "(-1*Corr(Rank(Delta(Log($volume), 2)), Rank((($close - $open) / $open)), 6))",
    "alpha003": "(-1*Corr(Rank($open), Rank($volume), 10))",
    "alpha004": "(-1*Ts_Rank(Rank($low), 9))",
    "alpha005": "(-1*Ts_Rank(Abs(Delta($close, 3)), 6))",
    "alpha006": "(-1*Corr($open, $volume, 10))",
    "alpha007": "(((2.21*Rank($close))-(0.51*Rank(Ts_Rank($close,9))))-(1.6*Rank(Delta($close,6))))-(1.2*Rank(Ts_Rank($open,9))))",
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
    "alpha032": "((-1*Rank(Ts_Rank($open, 10)))*Rank(Abs(Delta($close, 3))))*-1)",
    "alpha033": "((((1.5*Scale(Scale($close, 2)))+(Rank(Abs(Delta($close, 16))))+(0.5*Scale(Scale($open, 2))))-(3*Min($close,4)))*-1)",
    "alpha034": "Mean(Returns, 20) / StdDev(Returns, 20)",
    "alpha035": "((-1*Rank(Ts_Rank(Abs(Delta($close, 12)/$open), 20)))*Sign(Delta($close, 12)))*-1)",
    "alpha036": "((-1*Ts_Rank($close, 13))*Abs(Delta($close, 3)))*-1)",
    "alpha037": "((((1-(Rank(($close-Ts_Max($close,9))/(Ts_Max($close,9)-Ts_Min($close,9)))))-Rank(Delta($close, 3)))+Sign(Scale($high, 6)))*-1)",
    "alpha038": "((-1*Ts_Rank($open, 15))*($close-$open))*-1)",
    "alpha039": "((-1*(Ts_Rank($volume, 19)*(1-Ts_Rank($close, 19))))*-1)",
    "alpha040": "(-1*Corr($open, $close, 5)*-1)",
    "alpha041": "(Scale(((Ts_Sum($open, 5)*Ts_Sum($close, 5))-Delay((Ts_Sum($open, 5)*Ts_Sum($close, 5)),10)), 10)*-1)",
    "alpha042": "((-1*Rank(Max(($open-$close), 3)))*Rank(Max(($open-$close), 3)))*-1)",
    "alpha043": "((-1*Sign(Rank((($close-Ts_Max($close,6))/(Ts_Max($close,6)-Ts_Min($close,6))))))*($close-$open))*-1)",
    "alpha044": "-1 * Rank(Ts_Rank(Decay_Linear(Corr(Ts_Rank(Volume, 10), Ts_Rank(Close, 10), 10), 10), 10))",
    "alpha045": "((-1*Rank(Abs(Delta($close, 4))))*($close-$open))*-1)",
    "alpha046": "((-1*Sign(Delta($close, 4))*Ts_Max(Rank(Abs(Delta($close, 4))), 5))*-1)",
    "alpha047": "((-1*(Rank((1/$close))*($close-$open)))*-1)",
    "alpha048": "(-1*Ts_Max(Rank(Abs(Delta($close, 3))), 4))*-1)",
    "alpha049": "(-1*(Ts_Rank(Abs($volume)/Mean($volume,20), 20))*-1)",
    "alpha050": "((-1*Ts_Rank(Abs(Delta($close, 4)/$close), 18))*-1)",
    "alpha051": "(-1*(Ts_Rank(($close-$open), 12))*-1)",
    "alpha052": "Sum(((High + Low) / 2 - Delay((High + Low) / 2, 1)) * 20 / (High + Low), 20)",
    "alpha053": "-1 * Delta(((1 - (Open / Close)) ^ 2), 3)",
    "alpha054": "(-1*(Sign(Delta($close, 7))*Ts_Min(Rank(Abs(Delta($close, 7))), 3))*-1)",
    "alpha055": "((-1*Ts_Rank(Abs(Delta($close, 12)/$close)), 12))*-1)",
    "alpha056": "(Scale((Ts_Sum($close, 19)-Ts_Sum($close, 20))/20)*-1)",
    "alpha057": "(-1*(Ts_Max(Rank(Abs(Delta($close, 5))), 3)+Rank(Abs(Delta($close, 7)))))",
    "alpha058": "((-1*Ts_Rank(Abs(Delta($close, 5)), 7))*-1)",
    "alpha059": "(-1*(Ts_Rank(Abs($volume))*(1-Rank(($close/$open)))))",
    "alpha060": "(-1*Corr(Ts_Rank($close, 7), Ts_Rank($volume, 7), 7))",
    "alpha061": "((-1*Ts_Rank($open, 10))*Ts_Rank(Abs(Delta($close, 5)), 5))*-1)",
    "alpha062": "((-1*(Rank(Abs(Ts_Sum($close, 7)/$close))*(1-Rank(Ts_Rank($volume, 9))))))* -1)",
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

@FactorRegistry.register("alpha101_001", aliases=["alpha001", "Alpha001"])
class Alpha101_001(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        ret = pct_change(close, labels, 1)
        std_ret = rolling_std(ret, labels, 20)
        cond = ret < 0
        x = np.where(cond, std_ret, close)
        x = np.sign(x) * np.abs(x) ** 2.0
        result = rolling_argmax(x, labels, 5)
        result = _group_rank(result, labels) - 0.5
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_002", aliases=["alpha002", "Alpha002"])

@FactorRegistry.register("alpha101_002", aliases=["alpha002", "Alpha002"])
class Alpha101_002(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        vol = ctx["volume"]
        close = ctx["close"]
        opn = ctx["open"]

        x = _group_rank((np.log(vol) - shift(np.log(vol), labels, 2)), labels)
        y = _group_rank(group_safe_div(close - opn, opn), labels)
        result = -1 * rolling_corr(x, y, labels, 6)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_003", aliases=["alpha003", "Alpha003"])

@FactorRegistry.register("alpha101_003", aliases=["alpha003", "Alpha003"])
class Alpha101_003(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        opn = ctx["open"]
        vol = ctx["volume"]

        result = -1 * rolling_corr(_group_rank(opn, labels), _group_rank(vol, labels), labels, 10)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_004", aliases=["alpha004", "Alpha004"])

@FactorRegistry.register("alpha101_004", aliases=["alpha004", "Alpha004"])
class Alpha101_004(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        low = ctx["low"]
        result = -1 * rolling_rank(_group_rank(low, labels), labels, 9)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_006", aliases=["alpha006", "Alpha006"])

@FactorRegistry.register("alpha101_006", aliases=["alpha006", "Alpha006"])
class Alpha101_006(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        opn = ctx["open"]
        vol = ctx["volume"]
        result = -1 * rolling_corr(opn, vol, labels, 10)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_009", aliases=["alpha009", "Alpha009"])

@FactorRegistry.register("alpha101_009", aliases=["alpha009", "Alpha009"])
class Alpha101_009(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        d = (close - shift(close, labels, 1))
        min_d = rolling_min(d, labels, 5)
        max_d = rolling_max(d, labels, 5)

        cond1 = min_d > 0
        cond2 = max_d < 0
        result = np.where(cond1, d, np.where(cond2, d, -1 * d))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_010", aliases=["alpha010", "Alpha010"])

@FactorRegistry.register("alpha101_010", aliases=["alpha010", "Alpha010"])
class Alpha101_010(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        d = (close - shift(close, labels, 1))
        min_d = rolling_min(d, labels, 4)
        max_d = rolling_max(d, labels, 4)

        cond1 = min_d > 0
        cond2 = max_d < 0
        inner = np.where(cond1, d, np.where(cond2, d, -1 * d))
        result = _group_rank(inner, labels)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_005", aliases=["alpha005", "Alpha005"])

@FactorRegistry.register("alpha101_005", aliases=["alpha005", "Alpha005"])
class Alpha101_005(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        result = -1 * rolling_rank(np.abs((close - shift(close, labels, 3))), labels, 6)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_007", aliases=["alpha007", "Alpha007"])

@FactorRegistry.register("alpha101_007", aliases=["alpha007", "Alpha007"])
class Alpha101_007(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        opn = ctx["open"]

        result = (
        (2.21 * _group_rank(close, labels))
        - (0.51 * _group_rank(rolling_rank(close, labels, 9), labels))
        - (1.6 * _group_rank((close - shift(close, labels, 6)), labels))
        - (1.2 * _group_rank(rolling_rank(opn, labels, 9), labels))
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_008", aliases=["alpha008", "Alpha008"])

@FactorRegistry.register("alpha101_008", aliases=["alpha008", "Alpha008"])
class Alpha101_008(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        low = ctx["low"]
        close = ctx["close"]

        hl_ratio = group_safe_div(high - low, rolling_mean(close, labels, 5))
        result = -1 * rolling_rank(shift(hl_ratio, labels, 2), labels, 8)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_011", aliases=["alpha011", "Alpha011"])

@FactorRegistry.register("alpha101_011", aliases=["alpha011", "Alpha011"])
class Alpha101_011(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]
        ret = pct_change(close, labels, 1)

        result = (
        rolling_rank(volume, labels, 32) * (1 - _group_rank(close, labels)) * (1 - _group_rank(ret, labels))
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_012", aliases=["alpha012", "Alpha012"])

@FactorRegistry.register("alpha101_012", aliases=["alpha012", "Alpha012"])
class Alpha101_012(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        low = ctx["low"]
        close = ctx["close"]

        hl_ratio = group_safe_div(high - low, rolling_mean(close, labels, 5))
        result = -1 * rolling_rank(shift(hl_ratio, labels, 2), labels, 8)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_013", aliases=["alpha013", "Alpha013"])

@FactorRegistry.register("alpha101_013", aliases=["alpha013", "Alpha013"])
class Alpha101_013(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]

        result = -1 * rolling_cov(_group_rank(close, labels), _group_rank(volume, labels), labels, 6).rank(
        pct=True
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_014", aliases=["alpha014", "Alpha014"])

@FactorRegistry.register("alpha101_014", aliases=["alpha014", "Alpha014"])
class Alpha101_014(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        volume = ctx["volume"]

        result = -1 * rolling_corr(_group_rank(high, labels), _group_rank(volume, labels), labels, 18)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_015", aliases=["alpha015", "Alpha015"])

@FactorRegistry.register("alpha101_015", aliases=["alpha015", "Alpha015"])
class Alpha101_015(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        fetch_count = count + 100

        close = ctx["close"]
        result = -1 * rolling_rank(_group_rank(rolling_mean(close, 50), labels), labels, 47)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_016", aliases=["alpha016", "Alpha016"])

@FactorRegistry.register("alpha101_016", aliases=["alpha016", "Alpha016"])
class Alpha101_016(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        close = ctx["close"]

        result = rolling_mean(high, labels, 12) - close
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_017", aliases=["alpha017", "Alpha017"])

@FactorRegistry.register("alpha101_017", aliases=["alpha017", "Alpha017"])
class Alpha101_017(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        result = -1 * rolling_max(_group_rank(np.abs((close - shift(close, labels, 4))), labels), labels, 4)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_018", aliases=["alpha018", "Alpha018"])

@FactorRegistry.register("alpha101_018", aliases=["alpha018", "Alpha018"])
class Alpha101_018(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        low = ctx["low"]
        close = ctx["close"]

        hl_sqrt = (high * low) ** 0.5
        result = -1 * np.sign(rolling_max(hl_sqrt - close, labels, 16)) * np.abs(rolling_max(hl_sqrt - close, labels, 16)) ** _group_rank(1, labels)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_019", aliases=["alpha019", "Alpha019"])

@FactorRegistry.register("alpha101_019", aliases=["alpha019", "Alpha019"])
class Alpha101_019(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        result = (
        _group_rank((close - shift(close, labels, 7)), labels)
        ** _group_rank(rolling_rank(shift(close, labels, 37), labels, 5), labels)
        ) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_020", aliases=["alpha020", "Alpha020"])

@FactorRegistry.register("alpha101_020", aliases=["alpha020", "Alpha020"])
class Alpha101_020(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        result = -1 * _group_rank((open_ - shift(close, labels, 4)), labels)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_021", aliases=["alpha021", "Alpha021"])

@FactorRegistry.register("alpha101_021", aliases=["alpha021", "Alpha021"])
class Alpha101_021(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        ret = pct_change(close, labels, 1)
        std_ret = rolling_std(ret, labels, 20)
        cond = ret < 0
        x = np.where(cond, std_ret, close)
        x = np.sign(x) * np.abs(x) ** 2.0
        result = (_group_rank(rolling_argmax(x, labels, 20), labels) - 1) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_022", aliases=["alpha022", "Alpha022"])

@FactorRegistry.register("alpha101_022", aliases=["alpha022", "Alpha022"])
class Alpha101_022(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        close = ctx["close"]

        result = (-1 * _group_rank((high - rolling_mean(close, labels, 2)), labels)) * (high - close).rank(
        pct=True
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_023", aliases=["alpha023", "Alpha023"])

@FactorRegistry.register("alpha101_023", aliases=["alpha023", "Alpha023"])
class Alpha101_023(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        ret = pct_change(close, labels, 1)

        result = np.sign(_group_rank((-1 * ret), labels)) * np.abs(_group_rank((-1 * ret), labels)) ** 3 + (
        -1 * _group_rank(close, labels)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_024", aliases=["alpha024", "Alpha024"])

@FactorRegistry.register("alpha101_024", aliases=["alpha024", "Alpha024"])
class Alpha101_024(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        low = ctx["low"]
        close = ctx["close"]

        result = -1 * rolling_rank(shift(high - low, labels, 15), labels, 20) * np.sign((close - shift(close, labels, 13)))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_025", aliases=["alpha025", "Alpha025"])

@FactorRegistry.register("alpha101_025", aliases=["alpha025", "Alpha025"])
class Alpha101_025(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        ret = pct_change(close, labels, 1)

        result = _group_rank(_group_rank(rolling_sum(shift(ret, labels, 10), labels, 10), labels), labels) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_026", aliases=["alpha026", "Alpha026"])

@FactorRegistry.register("alpha101_026", aliases=["alpha026", "Alpha026"])
class Alpha101_026(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        open_ = ctx["open"]
        volume = ctx["volume"]

        result = -1 * _group_rank((close - shift(close, labels, 3)), labels) * rolling_corr(open_, volume, labels, 10)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_027", aliases=["alpha027", "Alpha027"])

@FactorRegistry.register("alpha101_027", aliases=["alpha027", "Alpha027"])
class Alpha101_027(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]

        result = (
        (_group_rank(shift(high - low, labels, 9), labels)) ** _group_rank(rolling_rank(volume, labels, 3), labels)
        ) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_028", aliases=["alpha028", "Alpha028"])

@FactorRegistry.register("alpha101_028", aliases=["alpha028", "Alpha028"])
class Alpha101_028(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        volume = ctx["volume"]

        result = -1 * rolling_corr(_group_rank(open_, labels), _group_rank(volume, labels), labels, 7)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_029", aliases=["alpha029", "Alpha029"])

@FactorRegistry.register("alpha101_029", aliases=["alpha029", "Alpha029"])
class Alpha101_029(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = _group_rank((rolling_sum(-(open_ - close), labels, 4) / shift(volume, labels, 4)), labels)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_030", aliases=["alpha030", "Alpha030"])

@FactorRegistry.register("alpha101_030", aliases=["alpha030", "Alpha030"])
class Alpha101_030(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = (
        -1
        * rolling_rank(_group_rank(close, labels), labels, 10)
        * (close - shift(close, labels, 5))
        * _group_rank((group_safe_div(close, shift(close, labels, 5)) - 1), labels)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_031", aliases=["alpha031", "Alpha031"])

@FactorRegistry.register("alpha101_031", aliases=["alpha031", "Alpha031"])
class Alpha101_031(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = -1 * _group_rank(shift(close, labels, 5), labels) * (close - shift(close, labels, 20)) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_032", aliases=["alpha032", "Alpha032"])

@FactorRegistry.register("alpha101_032", aliases=["alpha032", "Alpha032"])
class Alpha101_032(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        result = (
        -1
        * rolling_rank(_group_rank(open_, labels), labels, 10)
        * _group_rank(np.abs((close - shift(close, labels, 3))), labels)
        * -1
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_033", aliases=["alpha033", "Alpha033"])

@FactorRegistry.register("alpha101_033", aliases=["alpha033", "Alpha033"])
class Alpha101_033(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        open_ = ctx["open"]

        result = (
        (1.5 * scale(scale(close, 2), 1))
        + (_group_rank(np.abs((close - shift(close, labels, 16))), labels))
        + (0.5 * scale(scale(open_, 2), 1))
        - (3 * rolling_min(close, labels, 4))
        ) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_034", aliases=["alpha034", "Alpha034"])

@FactorRegistry.register("alpha101_034", aliases=["alpha034", "Alpha034"])
class Alpha101_034(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        ret = pct_change(close, labels, 1)

        result = group_safe_div(rolling_mean(ret, labels, 20), rolling_std(ret, labels, 20))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_035", aliases=["alpha035", "Alpha035"])

@FactorRegistry.register("alpha101_035", aliases=["alpha035", "Alpha035"])
class Alpha101_035(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        open_ = ctx["open"]

        result = (
        -1
        * rolling_rank(_group_rank(np.abs(group_safe_div((close - shift(close, labels, 12)), open_)), labels), labels, 20)
        * np.sign((close - shift(close, labels, 12)))
        * -1
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_036", aliases=["alpha036", "Alpha036"])

@FactorRegistry.register("alpha101_036", aliases=["alpha036", "Alpha036"])
class Alpha101_036(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = -1 * rolling_rank(close, labels, 13) * np.abs((close - shift(close, labels, 3))) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_037", aliases=["alpha037", "Alpha037"])

@FactorRegistry.register("alpha101_037", aliases=["alpha037", "Alpha037"])
class Alpha101_037(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        high = ctx["high"]

        range_ratio = group_safe_div(
        close - rolling_max(close, labels, 9), rolling_max(close, labels, 9) - rolling_min(close, labels, 9)
        )
        result = (
        1
        - _group_rank(range_ratio, labels)
        - _group_rank((close - shift(close, labels, 3)), labels)
        + np.sign(scale(high, 6))
        ) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_038", aliases=["alpha038", "Alpha038"])

@FactorRegistry.register("alpha101_038", aliases=["alpha038", "Alpha038"])
class Alpha101_038(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        result = -1 * rolling_rank(open_, labels, 15) * (close - open_) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_039", aliases=["alpha039", "Alpha039"])

@FactorRegistry.register("alpha101_039", aliases=["alpha039", "Alpha039"])
class Alpha101_039(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]

        result = -1 * (rolling_rank(volume, labels, 19) * (1 - rolling_rank(close, labels, 19))) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_040", aliases=["alpha040", "Alpha040"])

@FactorRegistry.register("alpha101_040", aliases=["alpha040", "Alpha040"])
class Alpha101_040(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        result = -1 * rolling_corr(open_, close, labels, 5) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_041", aliases=["alpha041", "Alpha041"])

@FactorRegistry.register("alpha101_041", aliases=["alpha041", "Alpha041"])
class Alpha101_041(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        product = rolling_sum(open_, labels, 5) * rolling_sum(close, labels, 5)
        result = scale(product - shift(product, labels, 10), 10) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_042", aliases=["alpha042", "Alpha042"])

@FactorRegistry.register("alpha101_042", aliases=["alpha042", "Alpha042"])
class Alpha101_042(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        max_oc = rolling_max(open_ - close, labels, 3)
        result = -1 * _group_rank(max_oc, labels) * _group_rank(max_oc, labels) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_043", aliases=["alpha043", "Alpha043"])

@FactorRegistry.register("alpha101_043", aliases=["alpha043", "Alpha043"])
class Alpha101_043(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        range_ratio = group_safe_div(
        close - rolling_max(close, labels, 6), rolling_max(close, labels, 6) - rolling_min(close, labels, 6)
        )
        result = -1 * np.sign(_group_rank(range_ratio, labels)) * (close - open_) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_044", aliases=["alpha044", "Alpha044"])

@FactorRegistry.register("alpha101_044", aliases=["alpha044", "Alpha044"])
class Alpha101_044(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]

        vol_rank = rolling_rank(volume, labels, 10)
        close_rank = rolling_rank(close, labels, 10)
        corr_val = rolling_corr(vol_rank, close_rank, labels, 10)
        decayed = rolling_decay_linear(corr_val, labels, 10)
        result = -1 * _group_rank(rolling_rank(decayed, labels, 10), labels)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_045", aliases=["alpha045", "Alpha045"])

@FactorRegistry.register("alpha101_045", aliases=["alpha045", "Alpha045"])
class Alpha101_045(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        result = -1 * _group_rank(np.abs((close - shift(close, labels, 4))), labels) * (close - open_) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_046", aliases=["alpha046", "Alpha046"])

@FactorRegistry.register("alpha101_046", aliases=["alpha046", "Alpha046"])
class Alpha101_046(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = (
        -1
        * np.sign((close - shift(close, labels, 4)))
        * rolling_max(_group_rank(np.abs((close - shift(close, labels, 4))), labels), labels, 5)
        * -1
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_047", aliases=["alpha047", "Alpha047"])

@FactorRegistry.register("alpha101_047", aliases=["alpha047", "Alpha047"])
class Alpha101_047(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        result = -1 * (_group_rank(group_safe_div(1, close), labels) * (close - open_)) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_048", aliases=["alpha048", "Alpha048"])

@FactorRegistry.register("alpha101_048", aliases=["alpha048", "Alpha048"])
class Alpha101_048(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = -1 * rolling_max(_group_rank(np.abs((close - shift(close, labels, 3))), labels), labels, 4) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_049", aliases=["alpha049", "Alpha049"])

@FactorRegistry.register("alpha101_049", aliases=["alpha049", "Alpha049"])
class Alpha101_049(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        volume = ctx["volume"]

        result = (
        -1 * rolling_rank(group_safe_div(np.abs(volume), rolling_mean(volume, 20)), labels, 20) * -1
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_050", aliases=["alpha050", "Alpha050"])

@FactorRegistry.register("alpha101_050", aliases=["alpha050", "Alpha050"])
class Alpha101_050(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = -1 * rolling_rank(np.abs(group_safe_div((close - shift(close, labels, 4)), close)), labels, 18) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_051", aliases=["alpha051", "Alpha051"])

@FactorRegistry.register("alpha101_051", aliases=["alpha051", "Alpha051"])
class Alpha101_051(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        result = -1 * rolling_rank(close - open_, labels, 12) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_052", aliases=["alpha052", "Alpha052"])

@FactorRegistry.register("alpha101_052", aliases=["alpha052", "Alpha052"])
class Alpha101_052(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        low = ctx["low"]

        hl_mid = (high + low) / 2
        delta_hl = hl_mid - shift(hl_mid, labels, 1)
        x = group_safe_div(delta_hl * 20, high + low)
        result = rolling_sum(x, labels, 20)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_053", aliases=["alpha053", "Alpha053"])

@FactorRegistry.register("alpha101_053", aliases=["alpha053", "Alpha053"])
class Alpha101_053(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        x = (1 - group_safe_div(open_, close)) ** 2
        result = -1 * (x - shift(x, labels, 3))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_054", aliases=["alpha054", "Alpha054"])

@FactorRegistry.register("alpha101_054", aliases=["alpha054", "Alpha054"])
class Alpha101_054(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = (
        -1
        * np.sign((close - shift(close, labels, 7)))
        * rolling_min(_group_rank(np.abs((close - shift(close, labels, 7))), labels), labels, 3)
        * -1
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_055", aliases=["alpha055", "Alpha055"])

@FactorRegistry.register("alpha101_055", aliases=["alpha055", "Alpha055"])
class Alpha101_055(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = -1 * rolling_rank(np.abs(group_safe_div((close - shift(close, labels, 12)), close)), labels, 12) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_056", aliases=["alpha056", "Alpha056"])

@FactorRegistry.register("alpha101_056", aliases=["alpha056", "Alpha056"])
class Alpha101_056(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = scale(group_safe_div(rolling_sum(close, labels, 19) - rolling_sum(close, labels, 20), 20), 1) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_057", aliases=["alpha057", "Alpha057"])

@FactorRegistry.register("alpha101_057", aliases=["alpha057", "Alpha057"])
class Alpha101_057(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = -(
        rolling_max(_group_rank(np.abs((close - shift(close, labels, 5))), labels), labels, 3)
        + _group_rank(np.abs((close - shift(close, labels, 7))), labels)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_058", aliases=["alpha058", "Alpha058"])

@FactorRegistry.register("alpha101_058", aliases=["alpha058", "Alpha058"])
class Alpha101_058(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = -1 * rolling_rank(np.abs((close - shift(close, labels, 5))), labels, 7) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_059", aliases=["alpha059", "Alpha059"])

@FactorRegistry.register("alpha101_059", aliases=["alpha059", "Alpha059"])
class Alpha101_059(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(np.abs(volume), labels, 20)
        * (1 - _group_rank(group_safe_div(close, open_), labels))
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_060", aliases=["alpha060", "Alpha060"])

@FactorRegistry.register("alpha101_060", aliases=["alpha060", "Alpha060"])
class Alpha101_060(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]

        result = -1 * rolling_corr(rolling_rank(close, 7), rolling_rank(volume, 7), labels, 7)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_061", aliases=["alpha061", "Alpha061"])

@FactorRegistry.register("alpha101_061", aliases=["alpha061", "Alpha061"])
class Alpha101_061(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]

        result = -1 * rolling_rank(open_, labels, 10) * rolling_rank(np.abs((close - shift(close, labels, 5))), labels, 5) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_062", aliases=["alpha062", "Alpha062"])

@FactorRegistry.register("alpha101_062", aliases=["alpha062", "Alpha062"])
class Alpha101_062(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * (
        _group_rank(group_safe_div(rolling_sum(close, labels, 7), close), labels)
        * (1 - _group_rank(rolling_rank(volume, labels, 9), labels))
        )
        * -1
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_063", aliases=["alpha063", "Alpha063"])

@FactorRegistry.register("alpha101_063", aliases=["alpha063", "Alpha063"])
class Alpha101_063(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = (
        -1
        * np.sign((close - shift(close, labels, 3)))
        * rolling_rank(np.abs(group_safe_div((close - shift(close, labels, 10)), close)), labels, 10)
        * -1
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_064", aliases=["alpha064", "Alpha064"])

@FactorRegistry.register("alpha101_064", aliases=["alpha064", "Alpha064"])
class Alpha101_064(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = -1 * np.sign((close - shift(close, labels, 7))) * rolling_rank(np.abs((close - shift(close, labels, 7))), labels, 10) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_065", aliases=["alpha065", "Alpha065"])

@FactorRegistry.register("alpha101_065", aliases=["alpha065", "Alpha065"])
class Alpha101_065(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]

        result = (
        -1
        * np.sign((close - shift(close, labels, 7)))
        * rolling_rank(rolling_min(_group_rank(np.abs((close - shift(close, labels, 7))), labels), 3), labels, 3)
        * -1
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_066", aliases=["alpha066", "Alpha066"])

@FactorRegistry.register("alpha101_066", aliases=["alpha066", "Alpha066"])
class Alpha101_066(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * _group_rank(rolling_rank(close, labels, 5), labels)
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 5)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_067", aliases=["alpha067", "Alpha067"])

@FactorRegistry.register("alpha101_067", aliases=["alpha067", "Alpha067"])
class Alpha101_067(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * _group_rank(rolling_rank(volume, labels, 5), labels)
        * rolling_rank(group_safe_div(close, open_), labels, 5)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_068", aliases=["alpha068", "Alpha068"])

@FactorRegistry.register("alpha101_068", aliases=["alpha068", "Alpha068"])
class Alpha101_068(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 20)
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 20)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_069", aliases=["alpha069", "Alpha069"])

@FactorRegistry.register("alpha101_069", aliases=["alpha069", "Alpha069"])
class Alpha101_069(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 20)
        * -1
        * rolling_rank(group_safe_div(close, open_), labels, 20)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_070", aliases=["alpha070", "Alpha070"])

@FactorRegistry.register("alpha101_070", aliases=["alpha070", "Alpha070"])
class Alpha101_070(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 5)
        * -1
        * rolling_rank(group_safe_div(close, open_), labels, 5)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_071", aliases=["alpha071", "Alpha071"])

@FactorRegistry.register("alpha101_071", aliases=["alpha071", "Alpha071"])
class Alpha101_071(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 20)
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 20)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_072", aliases=["alpha072", "Alpha072"])

@FactorRegistry.register("alpha101_072", aliases=["alpha072", "Alpha072"])
class Alpha101_072(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 10)
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 10)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_073", aliases=["alpha073", "Alpha073"])

@FactorRegistry.register("alpha101_073", aliases=["alpha073", "Alpha073"])
class Alpha101_073(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 5)
        * -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 5)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_074", aliases=["alpha074", "Alpha074"])

@FactorRegistry.register("alpha101_074", aliases=["alpha074", "Alpha074"])
class Alpha101_074(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 15)
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 15)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_075", aliases=["alpha075", "Alpha075"])

@FactorRegistry.register("alpha101_075", aliases=["alpha075", "Alpha075"])
class Alpha101_075(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 20)
        * rolling_rank(group_safe_div(close, open_), labels, 20)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_076", aliases=["alpha076", "Alpha076"])

@FactorRegistry.register("alpha101_076", aliases=["alpha076", "Alpha076"])
class Alpha101_076(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 15)
        * rolling_rank(group_safe_div(close, open_), labels, 15)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_077", aliases=["alpha077", "Alpha077"])

@FactorRegistry.register("alpha101_077", aliases=["alpha077", "Alpha077"])
class Alpha101_077(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 10)
        * rolling_rank(group_safe_div(close, open_), labels, 10)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_078", aliases=["alpha078", "Alpha078"])

@FactorRegistry.register("alpha101_078", aliases=["alpha078", "Alpha078"])
class Alpha101_078(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 8)
        * -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 8)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_079", aliases=["alpha079", "Alpha079"])

@FactorRegistry.register("alpha101_079", aliases=["alpha079", "Alpha079"])
class Alpha101_079(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 16)
        * -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 16)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_080", aliases=["alpha080", "Alpha080"])

@FactorRegistry.register("alpha101_080", aliases=["alpha080", "Alpha080"])
class Alpha101_080(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 25)
        * -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 25)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_081", aliases=["alpha081", "Alpha081"])

@FactorRegistry.register("alpha101_081", aliases=["alpha081", "Alpha081"])
class Alpha101_081(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        * -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_082", aliases=["alpha082", "Alpha082"])

@FactorRegistry.register("alpha101_082", aliases=["alpha082", "Alpha082"])
class Alpha101_082(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        * -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_083", aliases=["alpha083", "Alpha083"])

@FactorRegistry.register("alpha101_083", aliases=["alpha083", "Alpha083"])
class Alpha101_083(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        volume = ctx["volume"]

        result = -1 * rolling_cov(_group_rank(high, labels), _group_rank(volume, labels), labels, 5).rank(
        pct=True
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_084", aliases=["alpha084", "Alpha084"])

@FactorRegistry.register("alpha101_084", aliases=["alpha084", "Alpha084"])
class Alpha101_084(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 8)
        * rolling_rank(group_safe_div(close, open_), labels, 8)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_085", aliases=["alpha085", "Alpha085"])

@FactorRegistry.register("alpha101_085", aliases=["alpha085", "Alpha085"])
class Alpha101_085(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 16)
        * rolling_rank(group_safe_div(close, open_), labels, 16)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_086", aliases=["alpha086", "Alpha086"])

@FactorRegistry.register("alpha101_086", aliases=["alpha086", "Alpha086"])
class Alpha101_086(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 25)
        * rolling_rank(group_safe_div(close, open_), labels, 25)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_087", aliases=["alpha087", "Alpha087"])

@FactorRegistry.register("alpha101_087", aliases=["alpha087", "Alpha087"])
class Alpha101_087(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_088", aliases=["alpha088", "Alpha088"])

@FactorRegistry.register("alpha101_088", aliases=["alpha088", "Alpha088"])
class Alpha101_088(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 16)
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 16)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_089", aliases=["alpha089", "Alpha089"])

@FactorRegistry.register("alpha101_089", aliases=["alpha089", "Alpha089"])
class Alpha101_089(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 25)
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 25)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_090", aliases=["alpha090", "Alpha090"])

@FactorRegistry.register("alpha101_090", aliases=["alpha090", "Alpha090"])
class Alpha101_090(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_091", aliases=["alpha091", "Alpha091"])

@FactorRegistry.register("alpha101_091", aliases=["alpha091", "Alpha091"])
class Alpha101_091(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        * -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_092", aliases=["alpha092", "Alpha092"])

@FactorRegistry.register("alpha101_092", aliases=["alpha092", "Alpha092"])
class Alpha101_092(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_093", aliases=["alpha093", "Alpha093"])

@FactorRegistry.register("alpha101_093", aliases=["alpha093", "Alpha093"])
class Alpha101_093(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_094", aliases=["alpha094", "Alpha094"])

@FactorRegistry.register("alpha101_094", aliases=["alpha094", "Alpha094"])
class Alpha101_094(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        * -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_095", aliases=["alpha095", "Alpha095"])

@FactorRegistry.register("alpha101_095", aliases=["alpha095", "Alpha095"])
class Alpha101_095(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        * -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_096", aliases=["alpha096", "Alpha096"])

@FactorRegistry.register("alpha101_096", aliases=["alpha096", "Alpha096"])
class Alpha101_096(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_097", aliases=["alpha097", "Alpha097"])

@FactorRegistry.register("alpha101_097", aliases=["alpha097", "Alpha097"])
class Alpha101_097(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        * -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_098", aliases=["alpha098", "Alpha098"])

@FactorRegistry.register("alpha101_098", aliases=["alpha098", "Alpha098"])
class Alpha101_098(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_099", aliases=["alpha099", "Alpha099"])

@FactorRegistry.register("alpha101_099", aliases=["alpha099", "Alpha099"])
class Alpha101_099(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        * -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_100", aliases=["alpha100", "Alpha100"])

@FactorRegistry.register("alpha101_100", aliases=["alpha100", "Alpha100"])
class Alpha101_100(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        * -1
        * rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha101_101", aliases=["alpha101", "Alpha101"])

@FactorRegistry.register("alpha101_101", aliases=["alpha101", "Alpha101"])
class Alpha101_101(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        open_ = ctx["open"]
        close = ctx["close"]
        volume = ctx["volume"]

        result = (
        rolling_rank(group_safe_div(volume, rolling_mean(volume, 20)), labels, 30)
        * -1
        * rolling_rank(group_safe_div(close, open_), labels, 30)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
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
    "alpha047": "(-1*((RANK(((SIGN((Close-Delay(Close,1)))+SIGN((Delay(Close,1)-Delay(Close,2))))+SIGN((Delay(Close,2)-Delay(Close,3))))))*SUM(Volume,5))/SUM(Volume,20)))",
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
    "alpha074": "MIN(RANK(DECAYLINEAR(((((High+Low)/2)+High)-VWAP+High)),20)),RANK(DECAYLINEAR(Corr(((High+Low)/2),MEAN(Volume,40),3),6)))",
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
    "alpha108": "SMA((Close-Low)-(High-Close))/(High-Low)*Volume,11,2)-SMA((Close-Low)-(High-Close))/(High-Low)*Volume,4,2)",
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
    "alpha185": "MEAN(ABS(SUM((LD>0&LD>HD)?LD:0,14)*100/SUM(TR,14)-SUM((HD>0&HD>LD)?HD:0,14)*100/SUM(TR,14))/(SUM((LD>0&LD>HD)?LD:0,14)*100/SUM(TR,14)+SUM((HD>0&HD>LD)?HD:0,14)*100/SUM(TR,14))*100,6)+Delay(MEAN(ABS(SUM((LD>0&LD>HD)?LD:0,14)*100/SUM(TR,14)-SUM((HD>0&HD>LD)?HD:0,14)*100/SUM(TR,14))/(SUM((LD>0&LD>HD)?LD:0,14)*100/SUM(TR,14)+SUM((HD>0&HD>LD)?HD:0,14)*100/SUM(TR,14))*100,6),6))/2",
    "alpha186": "SUM((Open<=Delay(Open,1)?0:MAX((High-Open),(Open-Delay(Open,1)))),20)",
    "alpha187": "((High-Low-SMA(High-Low,11,2))/SMA(High-Low,11,2))*100",
    "alpha188": "MEAN(ABS(Close-MEAN(Close,6)),6)",
    "alpha189": "LOG((Count(Close/Delay(Close,1)-1>((Close/Delay(Close,19))**(1/20)-1),20)-1)*(SUMIF(((Close/Delay(Close,1)-1-(Close/Delay(Close,19))**(1/20)-1)^2,20,Close/Delay(Close,1)-1<(Close/Delay(Close,19))**(1/20)-1))/((Count((Close/Delay(Close,1)-1<(Close/Delay(Close,19))**(1/20)-1),20))*(SUMIF((Close/Delay(Close,1)-1-((Close/Delay(Close,19))**(1/20)-1))^2,20,Close/Delay(Close,1)-1>(Close/Delay(Close,19))**(1/20)-1))))",
    "alpha190": "((Corr(MEAN(Volume,20),Low,5)+((High+Low)/2))-Close)",
    "alpha191": "SMA(SMA(SMA(Close-Delay(Close,20),20,1),20,1),20,1)-Delay(SMA(SMA(SMA(Close-Delay(Close,20),20,1),20,1),20,1),1)",
}


def _sma(series: pd.Series, n: int, m: int) -> pd.Series:
    """Exponential moving average in the style of Chinese SMA: SMA(X, N, M) = (M*X + (N-M)*SMA_prev) / N."""
    result = pd.Series(np.nan, index=series.index, dtype=float)
    if len(series) == 0:
        return result
    first_pos = series.first_valid_index()
    if first_pos is None:
        return result
    first_loc = series.index.get_loc(first_pos)
    result.iloc[first_loc] = series.iloc[first_loc]
    for i in range(first_loc + 1, len(series)):
        if pd.isna(series.iloc[i]):
            if not pd.isna(result.iloc[i - 1]):
                result.iloc[i] = result.iloc[i - 1]
        else:
            prev_val = (
                result.iloc[i - 1]
                if not pd.isna(result.iloc[i - 1])
                else series.iloc[i]
            )
            result.iloc[i] = (m * series.iloc[i] + (n - m) * prev_val) / n
    return result


@FactorRegistry.register("alpha191_001", aliases=["alpha191_001"])

@FactorRegistry.register("alpha191_001", aliases=["alpha191_001"])
class Alpha191_001(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        high = ctx["high"]
        low = ctx["low"]
        ref_close = shift(close, labels, 1)

        # Simplified: use Min/Max directly with ref_close
        x = np.where(
        close == ref_close,
        0.0,
        np.where(
        close > ref_close,
        close - pd.concat([low, ref_close], axis=1).min(axis=1),
        close - pd.concat([high, ref_close], axis=1).max(axis=1),
        ),
        )

        result = rolling_sum(x, labels, 6)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_002", aliases=["alpha191_002"])

@FactorRegistry.register("alpha191_002", aliases=["alpha191_002"])
class Alpha191_002(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        high = ctx["high"]
        low = ctx["low"]

        x = group_safe_div((close - low) - (high - close), high - low)
        result = -1 * (x - shift(x, labels, 1))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_003", aliases=["alpha191_003"])

@FactorRegistry.register("alpha191_003", aliases=["alpha191_003"])
class Alpha191_003(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        high = ctx["high"]
        low = ctx["low"]
        ref_close = shift(close, labels, 1)

        x = np.where(
        close == ref_close,
        0.0,
        np.where(
        close > ref_close,
        close - pd.concat([low, ref_close], axis=1).min(axis=1),
        close - pd.concat([high, ref_close], axis=1).max(axis=1),
        ),
        )

        result = rolling_sum(x, labels, 6)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_004", aliases=["alpha191_004"])

@FactorRegistry.register("alpha191_004", aliases=["alpha191_004"])
class Alpha191_004(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]

        mean8 = rolling_mean(close, labels, 8)
        mean2 = rolling_mean(close, labels, 2)
        std8 = rolling_std(close, labels, 8)
        vol_ratio = group_safe_div(volume, rolling_mean(volume, labels, 20))

        cond1 = (mean8 + std8) < mean2
        cond2 = mean2 < (mean8 - std8)
        cond3 = (vol_ratio > 1) | (vol_ratio == 1)

        result = np.where(
        cond1,
        -1.0,
        np.where(cond2, 1.0, np.where(cond3, 1.0, -1.0)),
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_005", aliases=["alpha191_005"])

@FactorRegistry.register("alpha191_005", aliases=["alpha191_005"])
class Alpha191_005(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        volume = ctx["volume"]
        high = ctx["high"]

        corr_val = rolling_corr(rolling_rank(volume, 5), rolling_rank(high, 5), labels, 5)
        result = -1 * pd.concat(
        [corr_val, pd.Series(3.0, index=corr_val.index)], axis=1
        ).max(axis=1)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_006", aliases=["alpha191_006"])

@FactorRegistry.register("alpha191_006", aliases=["alpha191_006"])
class Alpha191_006(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        opn = ctx["open"]
        high = ctx["high"]

        x = opn * 0.85 + high * 0.15
        result = _group_rank(np.sign((x - shift(x, labels, 4))), labels) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_007", aliases=["alpha191_007"])

@FactorRegistry.register("alpha191_007", aliases=["alpha191_007"])
class Alpha191_007(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        diff = vw - close
        result = (
        _group_rank(rolling_max(diff, labels, 3), labels) + _group_rank(rolling_min(diff, labels, 3), labels)
        ) * _group_rank((volume - shift(volume, labels, 3)), labels)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_008", aliases=["alpha191_008"])

@FactorRegistry.register("alpha191_008", aliases=["alpha191_008"])
class Alpha191_008(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        low = ctx["low"]
        vw = vwap_from_ctx(ctx)

        x = ((high + low) / 2) * 0.2 + vw * 0.8
        result = _group_rank((x - shift(x, labels, 4)), labels) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_009", aliases=["alpha191_009"])

@FactorRegistry.register("alpha191_009", aliases=["alpha191_009"])
class Alpha191_009(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        ref_high = shift(high, labels, 1)
        ref_low = shift(low, labels, 1)

        x = group_safe_div(
        ((high + low) / 2 - (ref_high + ref_low) / 2) * (high - low),
        volume,
        )
        result = _sma(x, 7, 2)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_010", aliases=["alpha191_010"])

@FactorRegistry.register("alpha191_010", aliases=["alpha191_010"])
class Alpha191_010(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        ret = pct_change(close, labels, 1)
        std_ret = rolling_std(ret, labels, 20)

        x = np.where(ret < 0, std_ret, close)
        x = x**2
        result = _group_rank(rolling_max(x, labels, 5), labels)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_011", aliases=["alpha191_011"])

@FactorRegistry.register("alpha191_011", aliases=["alpha191_011"])
class Alpha191_011(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        openn = ctx["open"]
        close = ctx["close"]
        vw = vwap_from_ctx(ctx)

        rank1 = _group_rank((openn - rolling_mean(vw, labels, 10)), labels)
        rank2 = _group_rank(np.abs(close - vw), labels)
        result = rank1 * (-1 * rank2)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_012", aliases=["alpha191_012"])

@FactorRegistry.register("alpha191_012", aliases=["alpha191_012"])
class Alpha191_012(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        low = ctx["low"]
        vw = vwap_from_ctx(ctx)

        result = np.sqrt(high * low) - vw
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_013", aliases=["alpha191_013"])

@FactorRegistry.register("alpha191_013", aliases=["alpha191_013"])
class Alpha191_013(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        result = (close - shift(close, labels, 5))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_014", aliases=["alpha191_014"])

@FactorRegistry.register("alpha191_014", aliases=["alpha191_014"])
class Alpha191_014(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        openn = ctx["open"]
        close = ctx["close"]
        result = group_safe_div(openn, shift(close, labels, 1)) - 1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_015", aliases=["alpha191_015"])

@FactorRegistry.register("alpha191_015", aliases=["alpha191_015"])
class Alpha191_015(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        corr_val = rolling_corr(rolling_rank(volume, 5), rolling_rank(vw, 5), labels, 5)
        result = -1 * rolling_max(_group_rank(corr_val, labels), labels, 5)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_016", aliases=["alpha191_016"])

@FactorRegistry.register("alpha191_016", aliases=["alpha191_016"])
class Alpha191_016(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        vw = vwap_from_ctx(ctx)

        rank_val = _group_rank((vw - rolling_max(vw, labels, 15)), labels)
        result = np.sign(rank_val) * np.abs(rank_val) ** (close - shift(close, labels, 5))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_017", aliases=["alpha191_017"])

@FactorRegistry.register("alpha191_017", aliases=["alpha191_017"])
class Alpha191_017(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        result = group_safe_div(close, shift(close, labels, 5))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_018", aliases=["alpha191_018"])

@FactorRegistry.register("alpha191_018", aliases=["alpha191_018"])
class Alpha191_018(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        ref_close = shift(close, labels, 5)

        result = np.where(
        close < ref_close,
        group_safe_div(close - ref_close, ref_close),
        np.where(close == ref_close, 0.0, group_safe_div(close - ref_close, close)),
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_019", aliases=["alpha191_019"])

@FactorRegistry.register("alpha191_019", aliases=["alpha191_019"])
class Alpha191_019(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        result = group_safe_div((close - shift(close, labels, 6)), shift(close, labels, 6)) * 100
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_020", aliases=["alpha191_020"])

@FactorRegistry.register("alpha191_020", aliases=["alpha191_020"])
class Alpha191_020(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    # BLOCKED_BY_OP: complex logic with pandas/for-loops
    def evaluate(self, ctx):
        from .compute_fallback_factor import _evaluate_via_compute
        return _evaluate_via_compute(self, ctx)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_021", aliases=["alpha191_021"])

@FactorRegistry.register("alpha191_021", aliases=["alpha191_021"])
class Alpha191_021(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        ref_close = shift(close, labels, 1)
        std20 = rolling_std(close, labels, 20)

        cond = close > ref_close
        numerator = np.where(cond, std20, 0)
        denominator = np.where(cond, std20, 0) + np.where(close <= ref_close, std20, 0)

        sma_num = _sma(numerator, 20, 1)
        sma_den = _sma(denominator, 20, 1)
        result = group_safe_div(sma_num, sma_den) * 100
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_022", aliases=["alpha191_022"])

@FactorRegistry.register("alpha191_022", aliases=["alpha191_022"])
class Alpha191_022(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        result = _sma((close - shift(close, labels, 5)), 5, 1)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_023", aliases=["alpha191_023"])

@FactorRegistry.register("alpha191_023", aliases=["alpha191_023"])
class Alpha191_023(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    # BLOCKED_BY_OP: complex logic with pandas/for-loops
    def evaluate(self, ctx):
        from .compute_fallback_factor import _evaluate_via_compute
        return _evaluate_via_compute(self, ctx)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_024", aliases=["alpha191_024"])

@FactorRegistry.register("alpha191_024", aliases=["alpha191_024"])
class Alpha191_024(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        fetch_count = count + 230 + 10

        close = ctx["close"]
        vw = vwap_from_ctx(ctx)

        mean_close_7 = rolling_mean(close, labels, 7)
        corr_val = rolling_corr(vw, shift(close, labels, 5), labels, 230)
        result = (mean_close_7 / 7 - close) + corr_val
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_025", aliases=["alpha191_025"])

@FactorRegistry.register("alpha191_025", aliases=["alpha191_025"])
class Alpha191_025(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    # BLOCKED_BY_OP: complex logic with pandas/for-loops
    def evaluate(self, ctx):
        from .compute_fallback_factor import _evaluate_via_compute
        return _evaluate_via_compute(self, ctx)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_026", aliases=["alpha191_026"])

@FactorRegistry.register("alpha191_026", aliases=["alpha191_026"])
class Alpha191_026(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        low = ctx["low"]

        hh = rolling_max(high, labels, 9)
        ll = rolling_min(low, labels, 9)
        x = group_safe_div(high - ll, hh - ll) * 100

        sma1 = _sma(x, 3, 1)
        sma2 = _sma(sma1, 3, 1)
        result = 3 * sma1 - 2 * sma2
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_027", aliases=["alpha191_027"])

@FactorRegistry.register("alpha191_027", aliases=["alpha191_027"])
class Alpha191_027(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]
        result = group_safe_div((close - shift(close, labels, 6)), shift(close, labels, 6)) * volume
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_028", aliases=["alpha191_028"])

@FactorRegistry.register("alpha191_028", aliases=["alpha191_028"])
class Alpha191_028(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #028: WMA squared regression (needs benchmark data)
        # Alpha028: WMA((Regresi(Close/Delay(Close)-1,MKT,SMB,HML,60))^2,20)
        # Needs MKT, SMB, HML benchmark data - using close return as fallback
        ret = group_safe_div(close - shift(close, labels, 1), shift(close, labels, 1))
        result = rolling_mean(ret**2, 20, labels, 1)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_029", aliases=["alpha191_029"])

@FactorRegistry.register("alpha191_029", aliases=["alpha191_029"])
class Alpha191_029(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        mean_close_12 = rolling_mean(close, labels, 12)
        result = group_safe_div(close - mean_close_12, mean_close_12) * 100
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_030", aliases=["alpha191_030"])

@FactorRegistry.register("alpha191_030", aliases=["alpha191_030"])
class Alpha191_030(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        volume = ctx["volume"]
        result = -1 * rolling_sum(rank(rolling_corr(rank(high), rank(volume), 3)), labels, 3)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_031", aliases=["alpha191_031"])

@FactorRegistry.register("alpha191_031", aliases=["alpha191_031"])
class Alpha191_031(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        volume = ctx["volume"]
        result = -1 * rolling_sum(rank(rolling_corr(rank(high), rank(volume), 3)), labels, 3)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_032", aliases=["alpha191_032"])

@FactorRegistry.register("alpha191_032", aliases=["alpha191_032"])
class Alpha191_032(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        low = ctx["low"]
        volume = ctx["volume"]
        ret = group_safe_div(close - shift(close, labels, 1), shift(close, labels, 1))
        tsmin_low_5 = rolling_min(low, labels, 5)
        available = min(len(df), 240)
        sum240 = rolling_sum(ret, labels, available) if available >= 20 else ret
        sum20 = rolling_sum(ret, labels, 20)
        ret_diff = group_safe_div(sum240 - sum20, 220)
        result = (
        (-1 * tsmin_low_5 + shift(tsmin_low_5, labels, 5)) * rank(ret_diff)
        ) * rolling_rank(volume, labels, 5)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_033", aliases=["alpha191_033"])

@FactorRegistry.register("alpha191_033", aliases=["alpha191_033"])
class Alpha191_033(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        result = group_safe_div(rolling_mean(close, labels, 12), close)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_034", aliases=["alpha191_034"])

@FactorRegistry.register("alpha191_034", aliases=["alpha191_034"])
class Alpha191_034(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        openn = ctx["open"]
        volume = ctx["volume"]

        delta_open_1 = (openn - shift(openn, labels, 1))
        decay_delta = rolling_decay_linear(delta_open_1, labels, min(15, len(df) - 1))
        rank_decay_delta = rank(decay_delta)
        open_weighted = openn * 0.65 + openn * 0.35
        corr_vol_open = rolling_corr(volume, open_weighted, labels, min(17, len(df) // 2))
        decay_corr = rolling_decay_linear(corr_vol_open, labels, min(7, len(df) // 2))
        rank_decay_corr = rank(decay_corr)
        result = np.minimum(rank_decay_delta, rank_decay_corr) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_035", aliases=["alpha191_035"])

@FactorRegistry.register("alpha191_035", aliases=["alpha191_035"])
class Alpha191_035(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #035: Rank sum of volume-VWAP correlation
        # Alpha035: RANK(SUM(CORR(RANK(VOLUME),RANK(VWAP)),6),2)
        corr_val = rolling_corr(rank(volume), rank(vw), labels, 6)
        sum_corr = rolling_sum(corr_val, labels, 6)
        result = rank(rolling_mean(sum_corr, labels, 2))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_036", aliases=["alpha191_036"])

@FactorRegistry.register("alpha191_036", aliases=["alpha191_036"])
class Alpha191_036(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #036: Negative rank of open-return product
        # Alpha036: ((-1*RANK(((SUM(OPEN,5)*SUM(RET,5))-DELAY((SUM(OPEN,5)*SUM(RET,5)),10)))))
        ret = group_safe_div(close - shift(close, labels, 1), shift(close, labels, 1))
        open_sum_5 = rolling_sum(openn, labels, 5)
        ret_sum_5 = rolling_sum(ret, labels, 5)
        product = open_sum_5 * ret_sum_5
        result = -1 * rank(product - shift(product, labels, 10))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_037", aliases=["alpha191_037"])

@FactorRegistry.register("alpha191_037", aliases=["alpha191_037"])
class Alpha191_037(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #037: Conditional high-based delta
        # Alpha037: (((Sum(High,20)/20)<High)?(-1*Delta(High,2)):0)
        avg_high_20 = rolling_mean(high, labels, 20)
        cond = avg_high_20 < high
        result = pd.Series(np.where(cond, -1 * (high - shift(high, labels, 2)), 0), index=high.index)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_038", aliases=["alpha191_038"])

@FactorRegistry.register("alpha191_038", aliases=["alpha191_038"])
class Alpha191_038(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #038: Rank difference of decay linear operations
        # Alpha038: ((RANK(DECAYLINEAR(DELTA((Close),2),8))-RANK(DECAYLINEAR(CORR(((VWAP*0.3)+(OPEN*0.7)),SUM(MEAN(VOLUME,180),37),14),12)))*-1)
        delta_close_2 = (close - shift(close, labels, 2))
        decay_delta = rolling_decay_linear(delta_close_2, labels, 8)
        rank_decay_delta = rank(decay_delta)
        vwap_open_blend = vw * 0.3 + openn * 0.7
        vol_mean_180 = rolling_mean(volume, labels, 180)
        vol_sum_37 = rolling_sum(vol_mean_180, labels, 37)
        corr_val = rolling_corr(vwap_open_blend, vol_sum_37, labels, 14)
        decay_corr = rolling_decay_linear(corr_val, labels, 12)
        rank_decay_corr = rank(decay_corr)
        result = (rank_decay_delta - rank_decay_corr) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_039", aliases=["alpha191_039"])

@FactorRegistry.register("alpha191_039", aliases=["alpha191_039"])
class Alpha191_039(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #039: Up/down volume ratio
        # Alpha039: SUM((Close>Delay(Close,1)?Volume:0),26)/SUM((Close<=Delay(Close,1)?Volume:0),26)*100
        cond_up = close > shift(close, labels, 1)
        cond_down = close <= shift(close, labels, 1)
        vol_up = pd.Series(np.where(cond_up, volume, 0), index=volume.index)
        vol_down = pd.Series(np.where(cond_down, volume, 0), index=volume.index)
        result = group_safe_div(rolling_sum(vol_up, labels, 26), rolling_sum(vol_down, labels, 26)) * 100
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_040", aliases=["alpha191_040"])

@FactorRegistry.register("alpha191_040", aliases=["alpha191_040"])
class Alpha191_040(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        vw = vwap_from_ctx(ctx)
        delta_vwap = (vw - shift(vw, labels, 3))
        ts_max_delta = rolling_max(delta_vwap, labels, 5)
        result = rank(ts_max_delta) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_041", aliases=["alpha191_041"])

@FactorRegistry.register("alpha191_041", aliases=["alpha191_041"])
class Alpha191_041(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #041: Negative rank STD * correlation
        # Alpha041: (-1*Rank(STD(HIGH,10))*Corr(High,Volume,10))
        std_high_10 = rolling_std(high, labels, 10)
        corr_high_vol = rolling_corr(high, volume, labels, 10)
        result = -1 * rank(std_high_10) * corr_high_vol
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_042", aliases=["alpha191_042"])

@FactorRegistry.register("alpha191_042", aliases=["alpha191_042"])
class Alpha191_042(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #042: Net volume over 6 days
        # Alpha042: SUM((Close>Delay(Close,1)?Volume:(Close<Delay(Close,1)?-Volume:0)),6)
        cond_up = close > shift(close, labels, 1)
        cond_down = close < shift(close, labels, 1)
        vol_net = pd.Series(
        np.where(cond_up, volume, np.where(cond_down, -volume, 0)),
        index=volume.index,
        )
        result = rolling_sum(vol_net, labels, 6)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_043", aliases=["alpha191_043"])

@FactorRegistry.register("alpha191_043", aliases=["alpha191_043"])
class Alpha191_043(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #043: Sum of TSRANK decay linear correlation
        # Alpha043: (TSRANK(DECAYLINEAR(CORR(((LOW)),MEAN(Volume,10),7),6),4)+TSRANK(DECAYLINEAR(Delta((VWAP),3),10),15))
        vol_mean_10 = rolling_mean(volume, labels, 10)
        corr_low_vol = rolling_corr(low, vol_mean_10, labels, 7)
        decay_corr = rolling_decay_linear(corr_low_vol, labels, 6)
        tsrank_decay_corr = rolling_rank(decay_corr, labels, 4)
        delta_vwap_3 = (vw - shift(vw, labels, 3))
        decay_delta = rolling_decay_linear(delta_vwap_3, labels, 10)
        tsrank_decay_delta = rolling_rank(decay_delta, labels, 15)
        result = tsrank_decay_corr + tsrank_decay_delta
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_044", aliases=["alpha191_044"])

@FactorRegistry.register("alpha191_044", aliases=["alpha191_044"])
class Alpha191_044(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #044: Rank of delta and VWAP-volume correlation
        # Alpha044: (Rank(Delta((((Close*0.6)+(Open*0.4))),1))*Rank(Corr(VWAP,MEAN(Volume,150),15)))
        price_blend = close * 0.6 + openn * 0.4
        delta_price = (price_blend - shift(price_blend, labels, 1))
        rank_delta = rank(delta_price)
        vol_mean_150 = rolling_mean(volume, labels, 150)
        corr_vwap_vol = rolling_corr(vw, vol_mean_150, labels, 15)
        rank_corr = rank(corr_vwap_vol)
        result = rank_delta * rank_corr
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_045", aliases=["alpha191_045"])

@FactorRegistry.register("alpha191_045", aliases=["alpha191_045"])
class Alpha191_045(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        result = group_safe_div(
        rolling_mean(close, labels, 3)
        + rolling_mean(close, labels, 6)
        + rolling_mean(close, labels, 12)
        + rolling_mean(close, labels, 24),
        4 * close,
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_046", aliases=["alpha191_046"])

@FactorRegistry.register("alpha191_046", aliases=["alpha191_046"])
class Alpha191_046(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #046: Stochastic SMA
        # Alpha046: SMA((TSMax(High,6)-Close)/(TSMax(High,6)-TSMin(Low,6))*100,9,1)
        ts_max_high_6 = rolling_max(high, labels, 6)
        ts_min_low_6 = rolling_min(low, labels, 6)
        stoch = group_safe_div(ts_max_high_6 - close, ts_max_high_6 - ts_min_low_6) * 100
        result = rolling_mean(stoch, 9, labels, 1)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_047", aliases=["alpha191_047"])

@FactorRegistry.register("alpha191_047", aliases=["alpha191_047"])
class Alpha191_047(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #047: Negative sign sum rank volume ratio
        # Alpha047: (-1*((RANK(((SIGN((Close-Delay(Close,1)))+SIGN((Delay(Close,1)-Delay(Close,2))))+SIGN((Delay(Close,2)-Delay(Close,3))))))*SUM(Volume,5))/SUM(Volume,20)))
        d1 = (close - shift(close, labels, 1))
        d2 = (close - shift(close, labels, 2))
        d3 = (close - shift(close, labels, 3))
        sign_sum = np.sign(d1) + np.sign(d2) + np.sign(d3)
        rank_sign_sum = rank(sign_sum)
        vol_sum_5 = rolling_sum(volume, labels, 5)
        vol_sum_20 = rolling_sum(volume, labels, 20)
        result = -1 * rank_sign_sum * group_safe_div(vol_sum_5, vol_sum_20)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_048", aliases=["alpha191_048"])

@FactorRegistry.register("alpha191_048", aliases=["alpha191_048"])
class Alpha191_048(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #048: High-Low momentum ratio
        # Alpha048: SUM of conditional max values / total
        dh1 = (high - shift(high, labels, 1))
        dl1 = (low - shift(low, labels, 1))
        hl_sum = high + low
        hl_sum_d1 = shift(high, labels, 1) + shift(low, labels, 1)
        diff_up = pd.Series(
        np.where(hl_sum >= hl_sum_d1, 0, np.maximum(np.abs(dh1), np.abs(dl1))),
        index=high.index,
        )
        diff_down = pd.Series(
        np.where(hl_sum <= hl_sum_d1, 0, np.maximum(np.abs(dh1), np.abs(dl1))),
        index=high.index,
        )
        sum_up = rolling_sum(diff_up, labels, 12)
        sum_down = rolling_sum(diff_down, labels, 12)
        result = group_safe_div(sum_up, sum_up + sum_down)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_049", aliases=["alpha191_049"])

@FactorRegistry.register("alpha191_049", aliases=["alpha191_049"])
class Alpha191_049(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #049: High-Low momentum difference ratio
        # Alpha049: SUM of conditional max values (up-down) / total
        dh1 = (high - shift(high, labels, 1))
        dl1 = (low - shift(low, labels, 1))
        hl_sum = high + low
        hl_sum_d1 = shift(high, labels, 1) + shift(low, labels, 1)
        diff_up = pd.Series(
        np.where(hl_sum >= hl_sum_d1, 0, np.maximum(np.abs(dh1), np.abs(dl1))),
        index=high.index,
        )
        diff_down = pd.Series(
        np.where(hl_sum <= hl_sum_d1, 0, np.maximum(np.abs(dh1), np.abs(dl1))),
        index=high.index,
        )
        sum_up = rolling_sum(diff_up, labels, 12)
        sum_down = rolling_sum(diff_down, labels, 12)
        result = group_safe_div(sum_down - sum_up, sum_up + sum_down)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_050", aliases=["alpha191_050"])

@FactorRegistry.register("alpha191_050", aliases=["alpha191_050"])
class Alpha191_050(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        low = ctx["low"]
        close = ctx["close"]
        typical = (high + low + close) / 3
        prev_typical = shift(typical, labels, 1)
        upper = rolling_sum(np.maximum(0, high - prev_typical), labels, 26)
        lower = rolling_sum(np.maximum(0, prev_typical - low), labels, 26)
        result = group_safe_div(upper, lower) * 100
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_051", aliases=["alpha191_051"])

@FactorRegistry.register("alpha191_051", aliases=["alpha191_051"])
class Alpha191_051(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    # BLOCKED_BY_OP: complex logic with pandas/for-loops
    def evaluate(self, ctx):
        from .compute_fallback_factor import _evaluate_via_compute
        return _evaluate_via_compute(self, ctx)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_052", aliases=["alpha191_052"])

@FactorRegistry.register("alpha191_052", aliases=["alpha191_052"])
class Alpha191_052(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #052: Negative rank of STD and correlation
        # Alpha052: (-1*Rank((STD(ABS(Close-Open))+(Close-Open))+Corr(Close,Open,10)))
        abs_diff = np.abs(close - openn)
        std_abs_diff = rolling_std(abs_diff, labels, 10)
        corr_close_open = rolling_corr(close, openn, labels, 10)
        result = -1 * rank(std_abs_diff + (close - openn) + corr_close_open)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_053", aliases=["alpha191_053"])

@FactorRegistry.register("alpha191_053", aliases=["alpha191_053"])
class Alpha191_053(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #053: Complex price change weighted by range
        # Alpha053: Complex formula involving price changes and range
        d_close_1 = shift(close, labels, 1)
        d_open_1 = shift(openn, labels, 1)
        h_d_close_1 = np.abs(high - d_close_1)
        l_d_close_1 = np.abs(low - d_close_1)
        h_d_low_1 = np.abs(high - shift(low, labels, 1))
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
        result = rolling_mean(16 * group_safe_div(numer, denom), labels, 20)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_054", aliases=["alpha191_054"])

@FactorRegistry.register("alpha191_054", aliases=["alpha191_054"])
class Alpha191_054(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #054: Open rank vs correlation rank
        # Alpha054: (Rank((Open-TSMin(Open,12)))<Rank((Rank(Corr(SUM(((High+Low)/2),19),SUM(MEAN(Volume,40),19),13))^5)))
        open_ts_min = rolling_min(openn, labels, 12)
        rank_open_diff = rank(openn - open_ts_min)
        hl2 = (high + low) / 2
        hl2_sum_19 = rolling_sum(hl2, labels, 19)
        vol_mean_40 = rolling_mean(volume, labels, 40)
        vol_sum_19 = rolling_sum(vol_mean_40, labels, 19)
        corr_val = rolling_corr(hl2_sum_19, vol_sum_19, labels, 13)
        rank_corr = rank(corr_val) ** 5
        result = pd.Series(
        np.where(rank_open_diff < rank_corr, 1, 0), index=close.index
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_055", aliases=["alpha191_055"])

@FactorRegistry.register("alpha191_055", aliases=["alpha191_055"])
class Alpha191_055(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #055: Stochastic SMA (3,1)
        # Alpha055: SMA((Close-TSMin(Low,9))/(TSMax(High,9)-TSMin(Low,9))*100,3,1)
        ts_min_low_9 = rolling_min(low, labels, 9)
        ts_max_high_9 = rolling_max(high, labels, 9)
        stoch = group_safe_div(close - ts_min_low_9, ts_max_high_9 - ts_min_low_9) * 100
        result = rolling_mean(stoch, 3, labels, 1)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_056", aliases=["alpha191_056"])

@FactorRegistry.register("alpha191_056", aliases=["alpha191_056"])
class Alpha191_056(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    # BLOCKED_BY_OP: complex logic with pandas/for-loops
    def evaluate(self, ctx):
        from .compute_fallback_factor import _evaluate_via_compute
        return _evaluate_via_compute(self, ctx)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_057", aliases=["alpha191_057"])

@FactorRegistry.register("alpha191_057", aliases=["alpha191_057"])
class Alpha191_057(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #057: Price volume arrangement sum
        # Alpha057: SUM(((Close-Low)-(High-Close))/(High-Low)*Volume,20)
        pv_arr = group_safe_div((close - low) - (high - close), high - low) * volume
        result = rolling_sum(pv_arr, labels, 20)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_058", aliases=["alpha191_058"])

@FactorRegistry.register("alpha191_058", aliases=["alpha191_058"])
class Alpha191_058(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #058: Max rank of decay linear operations
        # Alpha058: (MAX(RANK(DECAYLINEAR(Delta(VWAP,1),12)),RANK(DECAYLINEAR(RANK(Corr((LOW),MEAN(Volume,80),8)),17)))*-1)
        delta_vwap_1 = (vw - shift(vw, labels, 1))
        decay_delta = rolling_decay_linear(delta_vwap_1, labels, 12)
        rank_decay_delta = rank(decay_delta)
        vol_mean_80 = rolling_mean(volume, labels, 80)
        corr_low_vol = rolling_corr(low, vol_mean_80, labels, 8)
        rank_corr = rank(corr_low_vol)
        decay_rank = rolling_decay_linear(rank_corr, labels, 17)
        rank_decay_rank = rank(decay_rank)
        result = -1 * np.maximum(rank_decay_delta, rank_decay_rank)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_059", aliases=["alpha191_059"])

@FactorRegistry.register("alpha191_059", aliases=["alpha191_059"])
class Alpha191_059(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #059: Negative correlation of high and volume rank
        # Alpha059: (-1*Corr(High,RANK(Volume),5))
        rank_vol = rank(volume)
        result = -1 * rolling_corr(high, rank_vol, labels, 5)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_060", aliases=["alpha191_060"])

@FactorRegistry.register("alpha191_060", aliases=["alpha191_060"])
class Alpha191_060(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        delta = close - shift(close, labels, 1)
        result = (
        group_safe_div(rolling_mean(np.maximum(0, delta), labels, 6), rolling_mean(np.abs(delta), labels, 6)) * 100
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_061", aliases=["alpha191_061"])

@FactorRegistry.register("alpha191_061", aliases=["alpha191_061"])
class Alpha191_061(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #061: Max rank of decay linear correlations
        # Alpha061: (MAX(RANK(DECAYLINEAR(Corr(RANK(VWAP),RANK(Volume),4),4)),RANK(DECAYLINEAR(MAX(Corr(RANK(Close),RANK(MEAN(Volume,60)),4),13),14)))*-1)
        rank_vwap = rank(vw)
        rank_vol = rank(volume)
        corr_ranked = rolling_corr(rank_vwap, rank_vol, labels, 4)
        decay_corr = rolling_decay_linear(corr_ranked, labels, 4)
        rank_decay_corr = rank(decay_corr)
        rank_close = rank(close)
        vol_mean_60 = rolling_mean(volume, labels, 60)
        rank_vol_mean = rank(vol_mean_60)
        corr_rank_close = rolling_corr(rank_close, rank_vol_mean, labels, 4)
        max_corr = np.maximum(corr_rank_close, 13)
        decay_max = rolling_decay_linear(max_corr, labels, 14)
        rank_decay_max = rank(decay_max)
        result = -1 * np.maximum(rank_decay_corr, rank_decay_max)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_062", aliases=["alpha191_062"])

@FactorRegistry.register("alpha191_062", aliases=["alpha191_062"])
class Alpha191_062(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        result = group_safe_div(rolling_mean(close, labels, 6), close)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_063", aliases=["alpha191_063"])

@FactorRegistry.register("alpha191_063", aliases=["alpha191_063"])
class Alpha191_063(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        result = group_safe_div(close - rolling_mean(close, labels, 6), rolling_mean(close, labels, 6)) * 100
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_064", aliases=["alpha191_064"])

@FactorRegistry.register("alpha191_064", aliases=["alpha191_064"])
class Alpha191_064(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #064: Relative strength index 24-day
        # Alpha064: SMA(MAX(Close-Delay(Close,1),0),24,1)/SMA(ABS(Close-Delay(Close,1)),24,1)*100
        close_diff = close - shift(close, labels, 1)
        pos_diff = np.maximum(close_diff, 0)
        abs_diff = np.abs(close_diff)
        result = group_safe_div(rolling_mean(pos_diff, 24, labels, 1), rolling_mean(abs_diff, 24, labels, 1)) * 100
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_065", aliases=["alpha191_065"])

@FactorRegistry.register("alpha191_065", aliases=["alpha191_065"])
class Alpha191_065(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #065: Price range weighted volume SMA
        # Alpha065: SMA(((High+Low)/2-(Delay(High,1)+Delay(Low,1))/2)*(High-Low)/Volume,15,2)
        hl2 = (high + low) / 2
        d_hl2 = (shift(high, labels, 1) + shift(low, labels, 1)) / 2
        price_diff = hl2 - d_hl2
        hl_range = high - low
        value = price_diff * hl_range / volume
        result = rolling_mean(value, 15, labels, 2)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_066", aliases=["alpha191_066"])

@FactorRegistry.register("alpha191_066", aliases=["alpha191_066"])
class Alpha191_066(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #066: DTM/DBM ratio
        # Alpha066: (Sum(DTM,20)>Sum(DBM,20)?(Sum(DTM,20)-Sum(DBM,20))/Sum(DTM,20):...
        # DTM = max(0, High-Delay(High,1)) if High > Delay(High,1) else max(0, High-Open)
        # DBM = max(0, Delay(Low,1)-Low) if Low < Delay(Low,1) else max(0, Open-Low)
        dtm = pd.Series(
        np.where(
        high > shift(high, labels, 1),
        np.maximum(high - shift(high, labels, 1), 0),
        np.maximum(high - openn, 0),
        ),
        index=high.index,
        )
        dbm = pd.Series(
        np.where(
        low < shift(low, labels, 1),
        np.maximum(shift(low, labels, 1) - low, 0),
        np.maximum(openn - low, 0),
        ),
        index=low.index,
        )
        sum_dtm = rolling_sum(dtm, labels, 20)
        sum_dbm = rolling_sum(dbm, labels, 20)
        cond = sum_dtm > sum_dbm
        result = pd.Series(
        np.where(
        cond,
        group_safe_div(sum_dtm - sum_dbm, sum_dtm),
        np.where(
        sum_dtm == sum_dbm, 0, group_safe_div(sum_dtm - sum_dbm, sum_dbm)
        ),
        ),
        index=high.index,
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_067", aliases=["alpha191_067"])

@FactorRegistry.register("alpha191_067", aliases=["alpha191_067"])
class Alpha191_067(Factor):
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

    inputs = {
        "amount": ("ohlcv", "amount", "qfq"),
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    # BLOCKED_BY_OP: complex logic with pandas/for-loops
    def evaluate(self, ctx):
        from .compute_fallback_factor import _evaluate_via_compute
        return _evaluate_via_compute(self, ctx)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_068", aliases=["alpha191_068"])

@FactorRegistry.register("alpha191_068", aliases=["alpha191_068"])
class Alpha191_068(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        result = group_safe_div(close - rolling_mean(close, labels, 24), rolling_mean(close, labels, 24)) * 100
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_069", aliases=["alpha191_069"])

@FactorRegistry.register("alpha191_069", aliases=["alpha191_069"])
class Alpha191_069(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #069: Stochastic SMA 15-day
        # Alpha069: SMA((TSMax(High,6)-Close)/(TSMax(High,6)-TSMin(Low,6))*100,15,1)
        ts_max_high_6 = rolling_max(high, labels, 6)
        ts_min_low_6 = rolling_min(low, labels, 6)
        stoch = group_safe_div(ts_max_high_6 - close, ts_max_high_6 - ts_min_low_6) * 100
        result = rolling_mean(stoch, 15, labels, 1)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_070", aliases=["alpha191_070"])

@FactorRegistry.register("alpha191_070", aliases=["alpha191_070"])
class Alpha191_070(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #070: TSRANK of decay linear correlations
        # Alpha070: ((TSRANK(DECAYLINEAR(DECAYLINEAR(Corr((Close),Volume,10),16),4),5)-RANK(DECAYLINEAR(Corr(VWAP,MEAN(Volume,30),4),3)))*-1)
        corr_close_vol = rolling_corr(close, volume, labels, 10)
        decay1 = rolling_decay_linear(corr_close_vol, labels, 16)
        decay2 = rolling_decay_linear(decay1, labels, 4)
        tsrank_decay = rolling_rank(decay2, labels, 5)
        vol_mean_30 = rolling_mean(volume, labels, 30)
        corr_vwap_vol = rolling_corr(vw, vol_mean_30, labels, 4)
        decay_corr = rolling_decay_linear(corr_vwap_vol, labels, 3)
        rank_decay = rank(decay_corr)
        result = (tsrank_decay - rank_decay) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_071", aliases=["alpha191_071"])

@FactorRegistry.register("alpha191_071", aliases=["alpha191_071"])
class Alpha191_071(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #071: Sum of rank correlations
        # Alpha071: (Rank(Corr(SUM(((LOW*0.35)+(VWAP*0.65)),20),SUM(MEAN(Volume,40),20),7))+Rank(Corr(RANK(VWAP),RANK(Volume),6)))
        low_vwap = low * 0.35 + vw * 0.65
        sum_low_vwap = rolling_sum(low_vwap, labels, 20)
        vol_mean_40 = rolling_mean(volume, labels, 40)
        sum_vol_mean = rolling_sum(vol_mean_40, labels, 20)
        corr1 = rolling_corr(sum_low_vwap, sum_vol_mean, labels, 7)
        rank_corr1 = rank(corr1)
        rank_vwap = rank(vw)
        rank_vol = rank(volume)
        corr2 = rolling_corr(rank_vwap, rank_vol, labels, 6)
        rank_corr2 = rank(corr2)
        result = rank_corr1 + rank_corr2
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_072", aliases=["alpha191_072"])

@FactorRegistry.register("alpha191_072", aliases=["alpha191_072"])
class Alpha191_072(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #072: Benchmark comparison (needs external data)
        # Alpha072: Benchmark-based formula - needs BanchmarkIndex data
        # Using close price momentum as fallback
        result = group_safe_div(close - shift(close, labels, 1), shift(close, labels, 1)) * 100
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_073", aliases=["alpha191_073"])

@FactorRegistry.register("alpha191_073", aliases=["alpha191_073"])
class Alpha191_073(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #073: Return volatility ratio
        # Alpha073: STD(ABS((Close/Delay(Close,1)-1))/Volume,20)/MEAN(ABS((Close/Delay(Close,1)-1))/Volume,20)
        ret = group_safe_div(close, shift(close, labels, 1)) - 1
        ret_abs = np.abs(ret)
        ret_abs_vol = ret_abs / volume
        result = group_safe_div(rolling_std(ret_abs_vol, labels, 20), rolling_mean(ret_abs_vol, labels, 20))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_074", aliases=["alpha191_074"])

@FactorRegistry.register("alpha191_074", aliases=["alpha191_074"])
class Alpha191_074(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #074: Min rank of decay linear values
        # Alpha074: MIN(RANK(DECAYLINEAR(((((High+Low)/2)+High)-VWAP+High)),20)),RANK(DECAYLINEAR(Corr(((High+Low)/2),MEAN(Volume,40),3),6)))
        hl2 = (high + low) / 2
        value1 = hl2 + high - vw + high
        decay1 = rolling_decay_linear(value1, labels, 20)
        rank1 = rank(decay1)
        corr_hl2_vol = rolling_corr(hl2, rolling_mean(volume, 40), labels, 3)
        decay2 = rolling_decay_linear(corr_hl2_vol, labels, 6)
        rank2 = rank(decay2)
        result = np.minimum(rank1, rank2)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_075", aliases=["alpha191_075"])

@FactorRegistry.register("alpha191_075", aliases=["alpha191_075"])
class Alpha191_075(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #075: Typical price CMI
        # Alpha075: ((High+Low+Close)/3-MA((High+Low+Close)/3,12))/(0.015*MEAN(ABS(Close-MEAN((High+Low+Close)/3,12)),12))
        tp = (high + low + close) / 3
        tp_ma = rolling_mean(tp, labels, 12)
        result = group_safe_div(tp - tp_ma, 0.015 * rolling_mean(np.abs(close - tp_ma), labels, 12))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_076", aliases=["alpha191_076"])

@FactorRegistry.register("alpha191_076", aliases=["alpha191_076"])
class Alpha191_076(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        delta = close - shift(close, labels, 1)
        result = (
        group_safe_div(rolling_mean(np.maximum(0, delta), labels, 12), rolling_mean(np.abs(delta), labels, 12))
        * 100
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_077", aliases=["alpha191_077"])

@FactorRegistry.register("alpha191_077", aliases=["alpha191_077"])
class Alpha191_077(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        volume = ctx["volume"]
        result = group_safe_div(volume - shift(volume, labels, 5), shift(volume, labels, 5)) * 100
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_078", aliases=["alpha191_078"])

@FactorRegistry.register("alpha191_078", aliases=["alpha191_078"])
class Alpha191_078(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #078: Volume SMA
        # Alpha078: SMA(Volume,21,2)
        result = rolling_mean(volume, 21, labels, 2)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_079", aliases=["alpha191_079"])

@FactorRegistry.register("alpha191_079", aliases=["alpha191_079"])
class Alpha191_079(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #079: Stochastic SMA 20-day
        # Alpha079: SMA((TSMax(High,6)-Close)/(TSMax(High,6)-TSMin(Low,6))*100,20,1)
        ts_max_high_6 = rolling_max(high, labels, 6)
        ts_min_low_6 = rolling_min(low, labels, 6)
        stoch = group_safe_div(ts_max_high_6 - close, ts_max_high_6 - ts_min_low_6) * 100
        result = rolling_mean(stoch, 20, labels, 1)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_080", aliases=["alpha191_080"])

@FactorRegistry.register("alpha191_080", aliases=["alpha191_080"])
class Alpha191_080(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #080: Negative rank covariance
        # Alpha080: (-1*Rank(Coviance(Rank(High),RANK(Volume),5)))
        rank_high = rank(high)
        rank_vol = rank(volume)
        covar = rolling_cov(rank_high, rank_vol, labels, 5)
        result = -1 * rank(covar)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_081", aliases=["alpha191_081"])

@FactorRegistry.register("alpha191_081", aliases=["alpha191_081"])
class Alpha191_081(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #081: Net volume 20-day
        # Alpha081: SUM((Close>Delay(Close,1)?Volume:(Close<Delay(Close,1)?-Volume:0)),20)
        cond_up = close > shift(close, labels, 1)
        cond_down = close < shift(close, labels, 1)
        vol_net = pd.Series(
        np.where(cond_up, volume, np.where(cond_down, -volume, 0)),
        index=volume.index,
        )
        result = rolling_sum(vol_net, labels, 20)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_082", aliases=["alpha191_082"])

@FactorRegistry.register("alpha191_082", aliases=["alpha191_082"])
class Alpha191_082(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #082: TSRANK product
        # Alpha082: (TSRANK((Volume/MEAN(Volume,20)),20)*TSRANK((-1*Delta(Close,7)),8))
        vol_ratio = group_safe_div(volume, rolling_mean(volume, labels, 20))
        tsrank_vol = rolling_rank(vol_ratio, labels, 20)
        delta_close_7 = (close - shift(close, labels, 7))
        tsrank_delta = rolling_rank(-1 * delta_close_7, labels, 8)
        result = tsrank_vol * tsrank_delta
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_083", aliases=["alpha191_083"])

@FactorRegistry.register("alpha191_083", aliases=["alpha191_083"])
class Alpha191_083(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #083: Conditional momentum
        # Alpha083: ((0.25<(((Delay(Close,20)-Delay(Close,10))/10)-((Delay(Close,10)-Close)/10)))?(-1*1):(((((Delay(Close,20)-Delay(Close,10))/10)-((Delay(Close,10)-Close)/10))<0)?1:((-1*1)*(Close-Delay(Close,1)))))
        d_close_20 = shift(close, labels, 20)
        d_close_10 = shift(close, labels, 10)
        slope1 = group_safe_div(d_close_20 - d_close_10, 10)
        slope2 = group_safe_div(d_close_10 - close, 10)
        slope_diff = slope1 - slope2
        cond1 = slope_diff > 0.25
        cond2 = slope_diff < 0
        result = pd.Series(
        np.where(cond1, -1, np.where(cond2, 1, -1 * (close - shift(close, labels, 1)))),
        index=close.index,
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_084", aliases=["alpha191_084"])

@FactorRegistry.register("alpha191_084", aliases=["alpha191_084"])
class Alpha191_084(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        volume = ctx["volume"]
        result = rolling_mean(volume, 21, labels, 2)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_085", aliases=["alpha191_085"])

@FactorRegistry.register("alpha191_085", aliases=["alpha191_085"])
class Alpha191_085(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        result = group_safe_div(close - shift(close, labels, 20), shift(close, labels, 20)) * 100
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_086", aliases=["alpha191_086"])

@FactorRegistry.register("alpha191_086", aliases=["alpha191_086"])
class Alpha191_086(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #086: Double SMA difference
        # Alpha086: 2*(SMA(Close,13,2)-SMA(Close,27,2)-SMA(SMA(Close,13,2)-SMA(Close,27,2),10,2))
        sma_13 = rolling_mean(close, 13, labels, 2)
        sma_27 = rolling_mean(close, 27, labels, 2)
        diff = sma_13 - sma_27
        sma_diff = rolling_mean(diff, 10, labels, 2)
        result = 2 * (diff - sma_diff)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_087", aliases=["alpha191_087"])

@FactorRegistry.register("alpha191_087", aliases=["alpha191_087"])
class Alpha191_087(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #087: Negative rank correlation
        # Alpha087: (Rank(Corr(RANK(VWAP),RANK(Volume),5))*-1)
        corr_val = rolling_corr(rank(vw), rank(volume), labels, 5)
        result = rank(corr_val) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_088", aliases=["alpha191_088"])

@FactorRegistry.register("alpha191_088", aliases=["alpha191_088"])
class Alpha191_088(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #088: Negative rank product
        # Alpha088: ((Rank((Close-MAX(Close,5)))*Rank(Corr((MEAN(Volume,40)),LOW,5)))*-1)
        close_max_5 = rolling_max(close, labels, 5)
        rank_diff = rank(close - close_max_5)
        vol_mean_40 = rolling_mean(volume, labels, 40)
        corr_val = rolling_corr(vol_mean_40, low, labels, 5)
        rank_corr = rank(corr_val)
        result = rank_diff * rank_corr * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_089", aliases=["alpha191_089"])

@FactorRegistry.register("alpha191_089", aliases=["alpha191_089"])
class Alpha191_089(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #089: Max rank of decay linear
        # Alpha089: (MAX(RANK(DECAYLINEAR(Delta(((Close*0.35)+(VWAP*0.65)),2),3)),TSRANK(DECAYLINEAR(ABS(Corr((MEAN(Volume,180)),Close,13)),5),15))*-1)
        price_blend = close * 0.35 + vw * 0.65
        delta_price = (price_blend - shift(price_blend, labels, 2))
        decay_delta = rolling_decay_linear(delta_price, labels, 3)
        rank_decay = rank(decay_delta)
        vol_mean_180 = rolling_mean(volume, labels, 180)
        corr_val = rolling_corr(vol_mean_180, close, labels, 13)
        abs_corr = np.abs(corr_val)
        decay_abs = rolling_decay_linear(abs_corr, labels, 5)
        tsrank_decay = rolling_rank(decay_abs, labels, 15)
        result = -1 * np.maximum(rank_decay, tsrank_decay)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_090", aliases=["alpha191_090"])

@FactorRegistry.register("alpha191_090", aliases=["alpha191_090"])
class Alpha191_090(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #090: Open gap down sum
        # Alpha090: SUM((Open>=Delay(Open,1)?0:MAX((Open-Low),(Open-Delay(Open,1)))),20)
        cond = openn >= shift(openn, labels, 1)
        gap = pd.Series(
        np.where(cond, 0, np.maximum(openn - low, openn - shift(openn, labels, 1))),
        index=openn.index,
        )
        result = rolling_sum(gap, labels, 20)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_091", aliases=["alpha191_091"])

@FactorRegistry.register("alpha191_091", aliases=["alpha191_091"])
class Alpha191_091(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #091: Net volume 30-day
        # Alpha091: SUM((Close>Delay(Close,1)?Volume:(Close<Delay(Close,1)?-Volume:0)),30)
        cond_up = close > shift(close, labels, 1)
        cond_down = close < shift(close, labels, 1)
        vol_net = pd.Series(
        np.where(cond_up, volume, np.where(cond_down, -volume, 0)),
        index=volume.index,
        )
        result = rolling_sum(vol_net, labels, 30)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_092", aliases=["alpha191_092"])

@FactorRegistry.register("alpha191_092", aliases=["alpha191_092"])
class Alpha191_092(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        amount = (ctx["close"] * ctx["volume"])
        result = rolling_std(amount, labels, 20)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_093", aliases=["alpha191_093"])

@FactorRegistry.register("alpha191_093", aliases=["alpha191_093"])
class Alpha191_093(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    # BLOCKED_BY_OP: complex logic with pandas/for-loops
    def evaluate(self, ctx):
        from .compute_fallback_factor import _evaluate_via_compute
        return _evaluate_via_compute(self, ctx)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_094", aliases=["alpha191_094"])

@FactorRegistry.register("alpha191_094", aliases=["alpha191_094"])
class Alpha191_094(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        volume = ctx["volume"]
        result = rolling_std(volume, labels, 10)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_095", aliases=["alpha191_095"])

@FactorRegistry.register("alpha191_095", aliases=["alpha191_095"])
class Alpha191_095(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #095: Conditional momentum
        # Alpha095: (Delta((Sum(Close,100)/100),100)/Delay(Close,100))<0.05 -> -1*(Close-TSMin(Close,100)) : -1*Delta(Close,3)
        avg_close_100 = rolling_mean(close, labels, 100)
        delta_avg = (avg_close_100 - shift(avg_close_100, labels, 100))
        d_close_100 = shift(close, labels, 100)
        cond = group_safe_div(delta_avg, d_close_100) < 0.05
        ts_min_close_100 = rolling_min(close, labels, 100)
        result = pd.Series(
        np.where(cond, -1 * (close - ts_min_close_100), -1 * (close - shift(close, labels, 3))),
        index=close.index,
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_096", aliases=["alpha191_096"])

@FactorRegistry.register("alpha191_096", aliases=["alpha191_096"])
class Alpha191_096(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #096: Negative rank covariance
        # Alpha096: (-1*Rank(Coviance(Rank(Close),Rank(Volume),5)))
        rank_close = rank(close)
        rank_vol = rank(volume)
        covar = rolling_cov(rank_close, rank_vol, labels, 5)
        result = -1 * rank(covar)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_097", aliases=["alpha191_097"])

@FactorRegistry.register("alpha191_097", aliases=["alpha191_097"])
class Alpha191_097(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        volume = ctx["volume"]
        result = rolling_std(volume, labels, 20)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_098", aliases=["alpha191_098"])

@FactorRegistry.register("alpha191_098", aliases=["alpha191_098"])
class Alpha191_098(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #098: Rank correlation comparison
        # Alpha098: ((Rank(Corr(Close, SUM(MEAN(Volume,30), 37), 15)) < Rank(Corr(Rank(((High * 0.1) + (VWAP * 0.9))), Rank(Volume), 11))) * -1)
        vol_mean_30 = rolling_mean(volume, labels, 30)
        vol_sum_37 = rolling_sum(vol_mean_30, labels, 37)
        corr1 = rolling_corr(close, vol_sum_37, labels, 15)
        rank1 = rank(corr1)
        high_vwap_blend = high * 0.1 + vw * 0.9
        rank_high_vwap = rank(high_vwap_blend)
        rank_vol = rank(volume)
        corr2 = rolling_corr(rank_high_vwap, rank_vol, labels, 11)
        rank2 = rank(corr2)
        result = pd.Series(np.where(rank1 < rank2, -1, 1), index=close.index)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_099", aliases=["alpha191_099"])

@FactorRegistry.register("alpha191_099", aliases=["alpha191_099"])
class Alpha191_099(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #099: Volume RSI 6-day
        # Alpha099: SMA(MAX(Volume-Delay(Volume,1),0),6,1)/SMA(ABS(Volume-Delay(Volume,1)),6,1)*100
        vol_diff = volume - shift(volume, labels, 1)
        pos_diff = np.maximum(vol_diff, 0)
        abs_diff = np.abs(vol_diff)
        result = group_safe_div(rolling_mean(pos_diff, 6, labels, 1), rolling_mean(abs_diff, 6, labels, 1)) * 100
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_100", aliases=["alpha191_100"])

@FactorRegistry.register("alpha191_100", aliases=["alpha191_100"])
class Alpha191_100(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #100: Days since low percentage
        # Alpha100: ((20-LOWDAY(Low,20))/20)*100
        # LOWDAY returns days since lowest low (using ts_argmin)
        days_since_low = rolling_argmin(low, labels, 20)
        result = group_safe_div(20 - days_since_low, 20) * 100
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_101", aliases=["alpha191_101"])

@FactorRegistry.register("alpha191_101", aliases=["alpha191_101"])
class Alpha191_101(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #101: Negative correlation delta
        # Alpha101: (-1 * (Delta(Corr(High,Volume,5),5) * Rank(STD(Close,20))))
        corr_hv = rolling_corr(high, volume, labels, 5)
        delta_corr = (corr_hv - shift(corr_hv, labels, 5))
        std_close = rolling_std(close, labels, 20)
        rank_std = rank(std_close)
        result = -1 * delta_corr * rank_std
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_102", aliases=["alpha191_102"])

@FactorRegistry.register("alpha191_102", aliases=["alpha191_102"])
class Alpha191_102(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #102: Negative correlation open-volume
        # Alpha102: (-1*Corr(RANK(Open),RANK(Volume),10))
        result = -1 * rolling_corr(rank(openn), rank(volume), labels, 10)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_103", aliases=["alpha191_103"])

@FactorRegistry.register("alpha191_103", aliases=["alpha191_103"])
class Alpha191_103(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        result = close - shift(close, labels, 20)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_104", aliases=["alpha191_104"])

@FactorRegistry.register("alpha191_104", aliases=["alpha191_104"])
class Alpha191_104(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #104: Triple rank product
        # Alpha104: ((-1*Rank((Open-Delay(High,1))))*Rank((Open-Delay(Close,1))))*Rank((Open-Delay(Low,1))))
        rank1 = -1 * rank(openn - shift(high, labels, 1))
        rank2 = rank(openn - shift(close, labels, 1))
        rank3 = rank(openn - shift(low, labels, 1))
        result = rank1 * rank2 * rank3
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_105", aliases=["alpha191_105"])

@FactorRegistry.register("alpha191_105", aliases=["alpha191_105"])
class Alpha191_105(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #105: Negative rank product
        # Alpha105: ((Rank((High-MIN(High,2)))^Rank(Corr((VWAP),(MEAN(Volume,120)),6)))*-1)
        min_high_2 = rolling_min(high, labels, 2)
        rank1 = rank(high - min_high_2)
        vol_mean_120 = rolling_mean(volume, labels, 120)
        corr_vwap_vol = rolling_corr(vw, vol_mean_120, labels, 6)
        rank2 = rank(corr_vwap_vol)
        result = -1 * (rank1**rank2)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_106", aliases=["alpha191_106"])

@FactorRegistry.register("alpha191_106", aliases=["alpha191_106"])
class Alpha191_106(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #106: High-Low range ratio
        # Alpha106: SMA(High-Low,10,2)/SMA(SMA(High-Low,10,2),10,2)
        hl_range = high - low
        sma1 = rolling_mean(hl_range, 10, labels, 2)
        result = group_safe_div(sma1, rolling_mean(sma1, 10, labels, 2))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_107", aliases=["alpha191_107"])

@FactorRegistry.register("alpha191_107", aliases=["alpha191_107"])
class Alpha191_107(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #107: Active price ratio
        # Alpha107: SUM(MAX(0,High-Delay(Close,1)),20)/SUM(MAX(0,Delay(Close,1)-Low),20)*100
        d_close_1 = shift(close, labels, 1)
        upper = np.maximum(high - d_close_1, 0)
        lower = np.maximum(d_close_1 - low, 0)
        result = group_safe_div(rolling_sum(upper, labels, 20), rolling_sum(lower, labels, 20)) * 100
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_108", aliases=["alpha191_108"])

@FactorRegistry.register("alpha191_108", aliases=["alpha191_108"])
class Alpha191_108(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #108: Volume-weighted close change SMA
        # Alpha108: SMA((Close-Low)-(High-Close))/(High-Low)*Volume,11,2)-SMA((Close-Low)-(High-Close))/(High-Low)*Volume,4,2)
        pv_change = group_safe_div((close - low) - (high - close), high - low) * volume
        result = rolling_mean(pv_change, 11, labels, 2) - rolling_mean(pv_change, 4, labels, 2)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_109", aliases=["alpha191_109"])

@FactorRegistry.register("alpha191_109", aliases=["alpha191_109"])
class Alpha191_109(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #109: Price momentum 12-day
        # Alpha109: (SUM((Close-Delay(Close,1)>0?Close-Delay(Close,1):0),12)-SUM((Close-Delay(Close,1)<0?ABS(Close-Delay(Close,1)):0),12))/(SUM((Close-Delay(Close,1)>0?Close-Delay(Close,1):0),12)+SUM((Close-Delay(Close,1)<0?ABS(Close-Delay(Close,1)):0),12))*100
        close_diff = close - shift(close, labels, 1)
        pos_diff = pd.Series(np.where(close_diff > 0, close_diff, 0), index=close.index)
        neg_diff = pd.Series(
        np.where(close_diff < 0, np.abs(close_diff), 0), index=close.index
        )
        sum_pos = rolling_sum(pos_diff, labels, 12)
        sum_neg = rolling_sum(neg_diff, labels, 12)
        result = group_safe_div(sum_pos - sum_neg, sum_pos + sum_neg) * 100
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_110", aliases=["alpha191_110"])

@FactorRegistry.register("alpha191_110", aliases=["alpha191_110"])
class Alpha191_110(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #110: Triple correlation product
        # Alpha110: (-1*((Rank((SUM(Delay(Close,5),20)/20))*Corr(Close,Volume,2))*Rank(Corr(Sum(Close,5),Sum(Close,20),2))))
        d_close_5 = shift(close, labels, 5)
        sum_d_close = rolling_sum(d_close_5, labels, 20)
        avg_sum = group_safe_div(sum_d_close, 20)
        rank_avg = rank(avg_sum)
        corr1 = rolling_corr(close, volume, labels, 2)
        sum_close_5 = rolling_sum(close, labels, 5)
        sum_close_20 = rolling_sum(close, labels, 20)
        corr2 = rolling_corr(sum_close_5, sum_close_20, labels, 2)
        rank_corr2 = rank(corr2)
        result = -1 * rank_avg * corr1 * rank_corr2
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_111", aliases=["alpha191_111"])

@FactorRegistry.register("alpha191_111", aliases=["alpha191_111"])
class Alpha191_111(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #111: Rank ratio product
        # Alpha111: ((Rank(Delta(((High-Low)/(Sum(Close,5)/5)),2))*Rank(RANK(Volume)))/(((High-Low)/(Sum(Close,5)/5))/(VWAP-Close)))
        hl = high - low
        avg_close_5 = group_safe_div(rolling_sum(close, labels, 5), 5)
        hl_ratio = group_safe_div(hl, avg_close_5)
        delta_hl = (hl_ratio - shift(hl_ratio, labels, 2))
        rank_delta = rank(delta_hl)
        rank_vol = rank(volume)
        numerator = rank_delta * rank_vol
        denominator = group_safe_div(hl_ratio, vw - close)
        result = group_safe_div(numerator, denominator)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_112", aliases=["alpha191_112"])

@FactorRegistry.register("alpha191_112", aliases=["alpha191_112"])
class Alpha191_112(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #112: Rank correlation power
        # Alpha112: (Rank(Corr(((High*0.9)+(Close*0.1)),MEAN(Volume,30),10))^Rank(Corr(TSRANK(((High+Low)/2),4),TSRANK(Volume,10),7)))
        high_close_blend = high * 0.9 + close * 0.1
        vol_mean_30 = rolling_mean(volume, labels, 30)
        corr1 = rolling_corr(high_close_blend, vol_mean_30, labels, 10)
        rank_corr1 = rank(corr1)
        hl2 = (high + low) / 2
        tsrank_hl2 = rolling_rank(hl2, labels, 4)
        tsrank_vol = rolling_rank(volume, labels, 10)
        corr2 = rolling_corr(tsrank_hl2, tsrank_vol, labels, 7)
        rank_corr2 = rank(corr2)
        result = rank_corr1**rank_corr2
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_113", aliases=["alpha191_113"])

@FactorRegistry.register("alpha191_113", aliases=["alpha191_113"])
class Alpha191_113(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    # BLOCKED_BY_OP: complex logic with pandas/for-loops
    def evaluate(self, ctx):
        from .compute_fallback_factor import _evaluate_via_compute
        return _evaluate_via_compute(self, ctx)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_114", aliases=["alpha191_114"])

@FactorRegistry.register("alpha191_114", aliases=["alpha191_114"])
class Alpha191_114(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #114: TSRANK product
        # Alpha114: ((TSRANK(Volume,32)*(1-TSRANK(((Close+High)-Low),16)))*(1-TSRANK(RET,32)))
        tsrank_vol = rolling_rank(volume, labels, 32)
        chl = close + high - low
        tsrank_chl = rolling_rank(chl, labels, 16)
        ret = group_safe_div(close - shift(close, labels, 1), shift(close, labels, 1))
        tsrank_ret = rolling_rank(ret, labels, 32)
        result = tsrank_vol * (1 - tsrank_chl) * (1 - tsrank_ret)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_115", aliases=["alpha191_115"])

@FactorRegistry.register("alpha191_115", aliases=["alpha191_115"])
class Alpha191_115(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        result = group_safe_div(rolling_sum(high - openn, labels, 20), rolling_sum(openn - low, labels, 20)) * 100
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_116", aliases=["alpha191_116"])

@FactorRegistry.register("alpha191_116", aliases=["alpha191_116"])
class Alpha191_116(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #116: Rank decay linear correlation difference
        # Alpha116: (Rank(DECAYLINEAR(Corr(VWAP,SUM(MEAN(Volume,5),26),5),7))-Rank(DECAYLINEAR(TSRANK(MIN(Corr(RANK(Open),RANK(MEAN(Volume,15)),21),9),7),8)))
        vol_mean_5 = rolling_mean(volume, labels, 5)
        vol_sum_26 = rolling_sum(vol_mean_5, labels, 26)
        corr_vwap_vol = rolling_corr(vw, vol_sum_26, labels, 5)
        decay1 = rolling_decay_linear(corr_vwap_vol, labels, 7)
        rank1 = rank(decay1)
        rank_open = rank(openn)
        vol_mean_15 = rolling_mean(volume, labels, 15)
        rank_vol_mean = rank(vol_mean_15)
        corr_rank = rolling_corr(rank_open, rank_vol_mean, labels, 21)
        tsrank_corr = rolling_rank(corr_rank, labels, 9)
        decay2 = rolling_decay_linear(tsrank_corr, labels, 7)
        rank2 = rank(decay2)
        result = rank1 - rank2
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_117", aliases=["alpha191_117"])

@FactorRegistry.register("alpha191_117", aliases=["alpha191_117"])
class Alpha191_117(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        vw = vwap_from_ctx(ctx)
        result = group_safe_div(rank(vw - close), rank(vw + close))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_118", aliases=["alpha191_118"])

@FactorRegistry.register("alpha191_118", aliases=["alpha191_118"])
class Alpha191_118(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)
        rank_vw_min = rank(vw - rolling_min(vw, labels, 12))
        corr1 = rolling_corr(rolling_rank(vw, 20), rolling_rank(rolling_mean(volume, 60), 2), labels, 18)
        result = -1 * (rank_vw_min ** rolling_rank(corr1, labels, 3))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_119", aliases=["alpha191_119"])

@FactorRegistry.register("alpha191_119", aliases=["alpha191_119"])
class Alpha191_119(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    # BLOCKED_BY_OP: complex logic with pandas/for-loops
    def evaluate(self, ctx):
        from .compute_fallback_factor import _evaluate_via_compute
        return _evaluate_via_compute(self, ctx)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_120", aliases=["alpha191_120"])

@FactorRegistry.register("alpha191_120", aliases=["alpha191_120"])
class Alpha191_120(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        typical = (high + low) / 2
        corr_val = rolling_corr(rolling_sum(typical, 20), rolling_sum(rolling_mean(volume, 60), 20), labels, 9)
        rank_corr = rank(corr_val)
        rank_open_min = rank(openn - rolling_min(openn, labels, 14))
        result = -1 * (rank_corr < rank_open_min)
        result = result.where(rank_corr < rank_open_min, -1.0)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_121", aliases=["alpha191_121"])

@FactorRegistry.register("alpha191_121", aliases=["alpha191_121"])
class Alpha191_121(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #121: Close-VWAP ratio over decay linear
        # Alpha121: (Close-VWAP)/DECAYLINEAR(Rank(TSMax(Close,30)),2)
        ts_max_close_30 = rolling_max(close, labels, 30)
        rank_max = rank(ts_max_close_30)
        decay_rank = rolling_decay_linear(rank_max, labels, 2)
        result = group_safe_div(close - vw, decay_rank)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_122", aliases=["alpha191_122"])

@FactorRegistry.register("alpha191_122", aliases=["alpha191_122"])
class Alpha191_122(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #122: Rank ratio of decay correlations
        # Alpha122: (Rank(DECAYLINEAR(Corr((VWAP),MEAN(Volume,80),17),20))/Rank(DECAYLINEAR(Delta(((Close*0.5)+(VWAP*0.5)),3),16)))
        vol_mean_80 = rolling_mean(volume, labels, 80)
        corr_vwap_vol = rolling_corr(vw, vol_mean_80, labels, 17)
        decay1 = rolling_decay_linear(corr_vwap_vol, labels, 20)
        rank1 = rank(decay1)
        price_blend = close * 0.5 + vw * 0.5
        delta_price = (price_blend - shift(price_blend, labels, 3))
        decay2 = rolling_decay_linear(delta_price, labels, 16)
        rank2 = rank(decay2)
        result = group_safe_div(rank1, rank2)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_123", aliases=["alpha191_123"])

@FactorRegistry.register("alpha191_123", aliases=["alpha191_123"])
class Alpha191_123(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        high = ctx["high"]
        low = ctx["low"]
        result = (close + high + low) / 3
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_124", aliases=["alpha191_124"])

@FactorRegistry.register("alpha191_124", aliases=["alpha191_124"])
class Alpha191_124(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #124: Mean percentage price range
        # Alpha124: (MEAN((100*(Close-MAX(Close,12))/(MAX(Close,12)))^2))^(1/2)
        max_close_12 = rolling_max(close, labels, 12)
        pct_change = group_safe_div(close - max_close_12, max_close_12) * 100
        result = np.sqrt(rolling_mean(pct_change**2, labels, 12))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_125", aliases=["alpha191_125"])

@FactorRegistry.register("alpha191_125", aliases=["alpha191_125"])
class Alpha191_125(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #125: TP volume imbalance
        # Alpha125: 100-(100/(1+SUM(TP>Delay(TP,1)?TP*Volume:0,14)/SUM(TP<Delay(TP,1)?TP*Volume:0,14)))
        tp = (high + low + close) / 3
        tp_d1 = shift(tp, labels, 1)
        cond_up = tp > tp_d1
        cond_down = tp < tp_d1
        tp_vol_up = pd.Series(np.where(cond_up, tp * volume, 0), index=tp.index)
        tp_vol_down = pd.Series(np.where(cond_down, tp * volume, 0), index=tp.index)
        sum_up = rolling_sum(tp_vol_up, labels, 14)
        sum_down = rolling_sum(tp_vol_down, labels, 14)
        result = 100 - group_safe_div(100, 1 + group_safe_div(sum_up, sum_down))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_126", aliases=["alpha191_126"])

@FactorRegistry.register("alpha191_126", aliases=["alpha191_126"])
class Alpha191_126(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        delta = close - shift(close, labels, 1)
        neg_returns = pd.Series(
        np.where(delta < 0, np.abs(delta), 0.0), index=close.index
        )
        result = rolling_sum(neg_returns, labels, 12)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_127", aliases=["alpha191_127"])

@FactorRegistry.register("alpha191_127", aliases=["alpha191_127"])
class Alpha191_127(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #127: Decay linear correlation ratio
        # Alpha127: (Rank(DECAYLINEAR(Corr(((High+Low)/2),MEAN(Volume,40),9),10))/Rank(DECAYLINEAR(Corr(RANK(VWAP),RANK(Volume),7),3)))
        hl2 = (high + low) / 2
        vol_mean_40 = rolling_mean(volume, labels, 40)
        corr1 = rolling_corr(hl2, vol_mean_40, labels, 9)
        decay1 = rolling_decay_linear(corr1, labels, 10)
        rank1 = rank(decay1)
        corr2 = rolling_corr(rank(vw), rank(volume), labels, 7)
        decay2 = rolling_decay_linear(corr2, labels, 3)
        rank2 = rank(decay2)
        result = group_safe_div(rank1, rank2)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_128", aliases=["alpha191_128"])

@FactorRegistry.register("alpha191_128", aliases=["alpha191_128"])
class Alpha191_128(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #128: Rank power product
        # Alpha128: (Rank(Delta(VWAP,1))^TSRANK(Corr(Close,MEAN(Volume,50),18),18))
        delta_vwap = (vw - shift(vw, labels, 1))
        rank_delta = rank(delta_vwap)
        vol_mean_50 = rolling_mean(volume, labels, 50)
        corr_val = rolling_corr(close, vol_mean_50, labels, 18)
        tsrank_corr = rolling_rank(corr_val, labels, 18)
        result = rank_delta**tsrank_corr
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_129", aliases=["alpha191_129"])

@FactorRegistry.register("alpha191_129", aliases=["alpha191_129"])
class Alpha191_129(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        amount = (ctx["close"] * ctx["volume"])
        result = rolling_mean(amount, labels, 20)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_130", aliases=["alpha191_130"])

@FactorRegistry.register("alpha191_130", aliases=["alpha191_130"])
class Alpha191_130(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #130: High-Low day position difference
        # Alpha130: ((20-HIGHDAY(High,20))/20)*100-((20-LOWDAY(Low,20))/20)*100
        days_since_high = rolling_argmax(high, labels, 20)
        days_since_low = rolling_argmin(low, labels, 20)
        result = (
        group_safe_div(20 - days_since_high, 20) * 100
        - group_safe_div(20 - days_since_low, 20) * 100
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_131", aliases=["alpha191_131"])

@FactorRegistry.register("alpha191_131", aliases=["alpha191_131"])
class Alpha191_131(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]
        result = group_safe_div(close - shift(close, labels, 12), shift(close, labels, 12)) * volume
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_132", aliases=["alpha191_132"])

@FactorRegistry.register("alpha191_132", aliases=["alpha191_132"])
class Alpha191_132(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #132: Negative SMA of close ratio
        # Alpha132: -SMA(Delay(Close/Delay(Close,20),1),20,1)
        close_ratio = group_safe_div(close, shift(close, labels, 20))
        delayed_ratio = shift(close_ratio, labels, 1)
        result = -1 * rolling_mean(delayed_ratio, 20, labels, 1)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_133", aliases=["alpha191_133"])

@FactorRegistry.register("alpha191_133", aliases=["alpha191_133"])
class Alpha191_133(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        volume = ctx["volume"]
        ret = group_safe_div(close - shift(close, labels, 1), shift(close, labels, 1))
        ret_delta = (ret - shift(ret, labels, 3))
        result = -1 * rank(ret_delta) * rolling_corr(openn, volume, labels, 10)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_134", aliases=["alpha191_134"])

@FactorRegistry.register("alpha191_134", aliases=["alpha191_134"])
class Alpha191_134(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #134: Complex price-weighted indicator
        # Alpha134: Complex formula
        d_close_1 = shift(close, labels, 1)
        d_open_1 = shift(openn, labels, 1)
        h_d_close = np.abs(high - d_close_1)
        l_d_close = np.abs(low - d_close_1)
        h_d_low = np.abs(high - shift(low, labels, 1))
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
        result = 16 * rolling_mean(group_safe_div(numer, denom), labels, 20)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_135", aliases=["alpha191_135"])

@FactorRegistry.register("alpha191_135", aliases=["alpha191_135"])
class Alpha191_135(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #135: Decay linear TSRANK product
        # Alpha135: ((Rank(DECAYLINEAR(Delta((((LOW*0.7)+(VWAP*0.3))),3),20))-TSRANK(DECAYLINEAR(TSRANK(Corr(TSRANK(Low,8),TSRANK(MEAN(Volume,60),17),5),19),16),7))*-1)
        low_blend = low * 0.7 + vw * 0.3
        delta_low = (low_blend - shift(low_blend, labels, 3))
        decay1 = rolling_decay_linear(delta_low, labels, 20)
        rank1 = rank(decay1)
        tsrank_low = rolling_rank(low, labels, 8)
        vol_mean_60 = rolling_mean(volume, labels, 60)
        tsrank_vol = rolling_rank(vol_mean_60, labels, 17)
        corr_ts = rolling_corr(tsrank_low, tsrank_vol, labels, 5)
        decay_corr = rolling_decay_linear(tsrank_low, labels, 16)
        tsrank2 = rolling_rank(decay_corr, labels, 7)
        result = (rank1 - tsrank2) * -1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_136", aliases=["alpha191_136"])

@FactorRegistry.register("alpha191_136", aliases=["alpha191_136"])
class Alpha191_136(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        openn = ctx["open"]
        volume = ctx["volume"]
        result = -1 * rolling_corr(openn, volume, labels, 10)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_137", aliases=["alpha191_137"])

@FactorRegistry.register("alpha191_137", aliases=["alpha191_137"])
class Alpha191_137(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #137: Min rank and TSRANK
        # Alpha137: MIN(RANK(DECAYLINEAR(((RANK(Open)+RANK(Low))-(RANK(High)+RANK(Close))),8)),TSRANK(DECAYLINEAR(Corr(TSRANK(Close,8),TSRANK(MEAN(Volume,60),20),8),7),3))
        rank_open = rank(openn)
        rank_low = rank(low)
        rank_high = rank(high)
        rank_close = rank(close)
        value = (rank_open + rank_low) - (rank_high + rank_close)
        decay1 = rolling_decay_linear(value, labels, 8)
        rank_dec1 = rank(decay1)
        tsrank_close = rolling_rank(close, labels, 8)
        vol_mean_60 = rolling_mean(volume, labels, 60)
        tsrank_vol = rolling_rank(vol_mean_60, labels, 20)
        corr_ts = rolling_corr(tsrank_close, tsrank_vol, labels, 8)
        decay2 = rolling_decay_linear(corr_ts, labels, 7)
        tsrank2 = rolling_rank(decay2, labels, 3)
        result = np.minimum(rank_dec1, tsrank2)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_138", aliases=["alpha191_138"])

@FactorRegistry.register("alpha191_138", aliases=["alpha191_138"])
class Alpha191_138(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        volume = ctx["volume"]
        result = -1 * rank(rolling_corr(rank(high), rank(rolling_mean(volume, 15)), labels, 9))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_139", aliases=["alpha191_139"])

@FactorRegistry.register("alpha191_139", aliases=["alpha191_139"])
class Alpha191_139(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]
        rank_close = rolling_rank(close, labels, 10)
        delta_close = (delta(close, 1) - shift(delta(close, labels, 1), labels, 1))
        vol_ratio = group_safe_div(volume, rolling_mean(volume, labels, 20))
        ts_rank_vol = rolling_rank(vol_ratio, labels, 5)
        result = -1 * rank(rank_close) * rank(delta_close) * rank(ts_rank_vol)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_140", aliases=["alpha191_140"])

@FactorRegistry.register("alpha191_140", aliases=["alpha191_140"])
class Alpha191_140(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #140: Self-referential (problematic)
        # Alpha140: Has SELF reference - using close momentum as fallback
        result = group_safe_div(close - shift(close, labels, 1), shift(close, labels, 1))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_141", aliases=["alpha191_141"])

@FactorRegistry.register("alpha191_141", aliases=["alpha191_141"])
class Alpha191_141(Factor):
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

    inputs = {
        "amount": ("ohlcv", "amount", "qfq"),
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    # BLOCKED_BY_OP: complex logic with pandas/for-loops
    def evaluate(self, ctx):
        from .compute_fallback_factor import _evaluate_via_compute
        return _evaluate_via_compute(self, ctx)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_142", aliases=["alpha191_142"])

@FactorRegistry.register("alpha191_142", aliases=["alpha191_142"])
class Alpha191_142(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        volume = ctx["volume"]
        result = (
        group_safe_div(rolling_mean(volume, labels, 9) - rolling_mean(volume, labels, 26), rolling_mean(volume, labels, 12))
        * 100
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_143", aliases=["alpha191_143"])

@FactorRegistry.register("alpha191_143", aliases=["alpha191_143"])
class Alpha191_143(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #143: Complex mean reversion
        # Alpha143: MEAN((Close-Delay(Close,1))/Delay(Close,1)-SMA((Close-Delay(Close,1))/Delay(Close,1),61,2),20)*((Close-Delay(Close,1))/Delay(Close,1)-SMA((Close-Delay(Close,1))/Delay(Close,1),61,2))/SMA(((Close-Delay(Close,1))/Delay(Close,1)-((Close-Delay(Close,1))/Delay(Close,1)-SMA((Close-Delay(Close,1))/Delay(Close,1),61,2)))^2,60)
        ret = group_safe_div(close - shift(close, labels, 1), shift(close, labels, 1))
        sma_ret = rolling_mean(ret, 61, labels, 2)
        diff = ret - sma_ret
        mean_diff = rolling_mean(diff, labels, 20)
        numerator = diff - mean_diff
        denominator = np.sqrt(rolling_mean(numerator**2, labels, 60))
        result = group_safe_div(mean_diff * numerator, denominator)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_144", aliases=["alpha191_144"])

@FactorRegistry.register("alpha191_144", aliases=["alpha191_144"])
class Alpha191_144(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    # BLOCKED_BY_OP: complex logic with pandas/for-loops
    def evaluate(self, ctx):
        from .compute_fallback_factor import _evaluate_via_compute
        return _evaluate_via_compute(self, ctx)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_145", aliases=["alpha191_145"])

@FactorRegistry.register("alpha191_145", aliases=["alpha191_145"])
class Alpha191_145(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #145: ((Rank(Corr((Open),SUM(MEAN(Volume,60),9),6))<Rank((Open-TSMin(Open,14))))*-1)
        # Alpha145: Open vs TSMin correlation comparison
        open_ts_min = rolling_min(openn, labels, 14)
        rank1 = rank(openn - open_ts_min)
        vol_mean_60 = rolling_mean(volume, labels, 60)
        vol_sum_9 = rolling_sum(vol_mean_60, labels, 9)
        corr_open_vol = rolling_corr(openn, vol_sum_9, labels, 6)
        rank2 = rank(corr_open_vol)
        result = pd.Series(np.where(rank2 < rank1, -1, 1), index=close.index)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_146", aliases=["alpha191_146"])

@FactorRegistry.register("alpha191_146", aliases=["alpha191_146"])
class Alpha191_146(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #146: Benchmark regression (needs external data)
        # Alpha146: REGBETA with benchmark - using close return as fallback
        result = group_safe_div(close - shift(close, labels, 1), shift(close, labels, 1)) * 100
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_147", aliases=["alpha191_147"])

@FactorRegistry.register("alpha191_147", aliases=["alpha191_147"])
class Alpha191_147(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        result = (close + high + low) / 3 * volume
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_148", aliases=["alpha191_148"])

@FactorRegistry.register("alpha191_148", aliases=["alpha191_148"])
class Alpha191_148(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        result = rolling_mean(close - shift(close, labels, 20), 20, labels, 1)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_149", aliases=["alpha191_149"])

@FactorRegistry.register("alpha191_149", aliases=["alpha191_149"])
class Alpha191_149(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        close_ratio = group_safe_div(close, shift(close, labels, 9))
        sma1 = rolling_mean(shift(close_ratio, labels, 1), 9, labels, 1)
        mean_diff = rolling_mean(shift(sma1, labels, 12), labels, 12) - rolling_mean(shift(sma1, labels, 1), labels, 26)
        result = rolling_mean(mean_diff, 9, labels, 1)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_150", aliases=["alpha191_150"])

@FactorRegistry.register("alpha191_150", aliases=["alpha191_150"])
class Alpha191_150(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        result = (
        rolling_mean(close, labels, 3)
        + rolling_mean(close, labels, 6)
        + rolling_mean(close, labels, 12)
        + rolling_mean(close, labels, 24)
        ) / 4
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_151", aliases=["alpha191_151"])

@FactorRegistry.register("alpha191_151", aliases=["alpha191_151"])
class Alpha191_151(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)
        vwap_min_diff = vw - rolling_min(vw, labels, 16)
        corr_val = rolling_corr(vw, rolling_mean(volume, 180), labels, 18)
        result = (vwap_min_diff < corr_val)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_152", aliases=["alpha191_152"])

@FactorRegistry.register("alpha191_152", aliases=["alpha191_152"])
class Alpha191_152(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        volume = ctx["volume"]
        vol_sma13 = rolling_mean(volume, 13, labels, 2)
        vol_sma27 = rolling_mean(volume, 27, labels, 2)
        result = vol_sma13 - vol_sma27 - rolling_mean(vol_sma13 - vol_sma27, 10, labels, 2)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_153", aliases=["alpha191_153"])

@FactorRegistry.register("alpha191_153", aliases=["alpha191_153"])
class Alpha191_153(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #153: Max rank of decay delta
        # Alpha153: (MAX(RANK(DECAYLINEAR(Delta(VWAP,5),3)),RANK(DECAYLINEAR(((Delta(((Open*0.15)+(LOW*0.85)),2)/((Open*0.15)+(LOW*0.85)))-1),3)))-1)
        delta_vwap_5 = (vw - shift(vw, labels, 5))
        decay1 = rolling_decay_linear(delta_vwap_5, labels, 3)
        rank1 = rank(decay1)
        price_blend = openn * 0.15 + low * 0.85
        delta_price = (price_blend - shift(price_blend, labels, 2))
        pct_change = group_safe_div(delta_price, price_blend) - 1
        decay2 = rolling_decay_linear(pct_change, labels, 3)
        rank2 = rank(decay2)
        result = np.maximum(rank1, rank2) - 1
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_154", aliases=["alpha191_154"])

@FactorRegistry.register("alpha191_154", aliases=["alpha191_154"])
class Alpha191_154(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #154: Complex nested ranks
        # Alpha154: (MIN(PROD(RANK(RANK(LOG(SUM(TSMin(RANK(RANK((-1*Rank(Delta((Close-1),5))))),2),1)))),1),5)+TSRANK(Delay((-1*RET),6),5))
        # This is very complex - using simplified momentum as fallback
        result = rolling_rank(-1 * (close - shift(close, labels, 5)), labels, 5)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_155", aliases=["alpha191_155"])

@FactorRegistry.register("alpha191_155", aliases=["alpha191_155"])
class Alpha191_155(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        high = ctx["high"]
        low = ctx["low"]
        close_sma = rolling_mean(close, 15, labels, 2)
        result = group_safe_div((high - close_sma) - (low - close_sma), close)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_156", aliases=["alpha191_156"])

@FactorRegistry.register("alpha191_156", aliases=["alpha191_156"])
class Alpha191_156(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #156: Multiple timeframe price position
        # Alpha156: Complex multiple timeframe formula
        d_close_1 = shift(close, labels, 1)
        min_low_dc = rolling_min(low, labels, 1).shift(1)
        max_high_dc = rolling_max(high, labels, 1).shift(1)
        range1 = max_high_dc - min_low_dc
        val1 = group_safe_div(close - min_low_dc, range1) * 1224
        val2 = (
        group_safe_div(close - rolling_sum(min_low_dc, labels, 12) / 12, rolling_sum(range1, labels, 12) / 12)
        * 624
        )
        val3 = (
        group_safe_div(close - rolling_sum(min_low_dc, labels, 24) / 24, rolling_sum(range1, labels, 24) / 24)
        * 624
        )
        result = group_safe_div(val1 + val2 + val3, 100)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_157", aliases=["alpha191_157"])

@FactorRegistry.register("alpha191_157", aliases=["alpha191_157"])
class Alpha191_157(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        cond = close <= shift(close, labels, 1)
        std20 = rolling_std(close, labels, 20)
        downside_std = pd.Series(np.where(cond, std20, 0.0), index=close.index)
        result = rolling_mean(downside_std, 20, labels, 1)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_158", aliases=["alpha191_158"])

@FactorRegistry.register("alpha191_158", aliases=["alpha191_158"])
class Alpha191_158(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        high = ctx["high"]
        low = ctx["low"]
        prev_close = shift(close, labels, 1)
        hl = high - low
        hpc = np.abs(prev_close - high)
        lpc = np.abs(prev_close - low)
        tr = np.maximum(np.maximum(hl, hpc), lpc)
        result = rolling_mean(tr, labels, 12)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_159", aliases=["alpha191_159"])

@FactorRegistry.register("alpha191_159", aliases=["alpha191_159"])
class Alpha191_159(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        delta = close - shift(close, labels, 1)
        rsi12 = (
        group_safe_div(rolling_mean(np.maximum(0, delta), labels, 12), rolling_mean(np.abs(delta), labels, 12))
        * 100
        )
        rsi_min = rolling_min(rsi12, labels, 12)
        rsi_max = rolling_max(rsi12, labels, 12)
        result = group_safe_div(rsi12 - rsi_min, rsi_max - rsi_min)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_160", aliases=["alpha191_160"])

@FactorRegistry.register("alpha191_160", aliases=["alpha191_160"])
class Alpha191_160(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        high = ctx["high"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)
        ret = group_safe_div(close - shift(close, labels, 1), shift(close, labels, 1))
        result = rank((-1 * ret) * rolling_mean(volume, labels, 20) * vw * (high - close))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_161", aliases=["alpha191_161"])

@FactorRegistry.register("alpha191_161", aliases=["alpha191_161"])
class Alpha191_161(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        high = ctx["high"]
        low = ctx["low"]
        delta = close - shift(close, labels, 1)
        cond = close > shift(close, labels, 1)
        inv_ret = pd.Series(
        np.where(cond, group_safe_div(1, delta).values, 1.0), index=close.index
        )
        result = rolling_mean((inv_ret - rolling_min(inv_ret, 12)) / (high - low) * 100, 13, labels, 2)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_162", aliases=["alpha191_162"])

@FactorRegistry.register("alpha191_162", aliases=["alpha191_162"])
class Alpha191_162(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #162: SUMAC-based indicator (needs SUMAC)
        # Alpha162: MAX(SUMAC(Close-MEAN(Close,48)))-MIN(SUMAC(Close-MEAN(Close,48)))/STD(Close,48)
        # SUMAC is not defined - using rolling max-min of close deviation as fallback
        close_dev = close - rolling_mean(close, labels, 48)
        result = group_safe_div(
        rolling_max(close_dev, labels, 48) - rolling_min(close_dev, labels, 48), rolling_std(close, labels, 48)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_163", aliases=["alpha191_163"])

@FactorRegistry.register("alpha191_163", aliases=["alpha191_163"])
class Alpha191_163(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #163: Skewness indicator
        # Alpha163: -20*(20-1)**1.5*SUM(Close/Delay(Close,1)-1-MEAN(Close/Delay(Close,1)-1,20),20)/((20-1)*(20-2)*(SUM((Close/Delay(Close,1),20)^2,20))**1.5)
        ret = group_safe_div(close, shift(close, labels, 1)) - 1
        ret_mean_20 = rolling_mean(ret, labels, 20)
        diff = ret - ret_mean_20
        numerator = -20 * 19**1.5 * rolling_sum(diff, labels, 20)
        denominator = 19 * 18 * (rolling_sum(ret**2, labels, 20) ** 1.5)
        result = group_safe_div(numerator, denominator)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_164", aliases=["alpha191_164"])

@FactorRegistry.register("alpha191_164", aliases=["alpha191_164"])
class Alpha191_164(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        delta = close - shift(close, labels, 1)
        positive_returns = pd.Series(np.where(delta > 0, delta, 0.0), index=close.index)
        result = rolling_sum(positive_returns, labels, 12)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_165", aliases=["alpha191_165"])

@FactorRegistry.register("alpha191_165", aliases=["alpha191_165"])
class Alpha191_165(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        high = ctx["high"]
        low = ctx["low"]
        prev_close = shift(close, labels, 1)
        hl = high - low
        hpc = np.abs(prev_close - high)
        lpc = np.abs(prev_close - low)
        tr = np.maximum(np.maximum(hl, hpc), lpc)
        result = rolling_mean(tr, labels, 20)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_166", aliases=["alpha191_166"])

@FactorRegistry.register("alpha191_166", aliases=["alpha191_166"])
class Alpha191_166(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        volume = ctx["volume"]
        result = -1 * group_safe_div(volume, rolling_mean(volume, labels, 20))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_167", aliases=["alpha191_167"])

@FactorRegistry.register("alpha191_167", aliases=["alpha191_167"])
class Alpha191_167(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        price_change = close - shift(close, labels, 1)
        sma_pc = rolling_mean(price_change, 9, labels, 1)
        delay_sma = shift(sma_pc, labels, 1)
        mean_diff = rolling_mean(shift(delay_sma, labels, 12), labels, 12) - rolling_mean(shift(delay_sma, labels, 1), labels, 26)
        result = rolling_mean(mean_diff, 10, labels, 1)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_168", aliases=["alpha191_168"])

@FactorRegistry.register("alpha191_168", aliases=["alpha191_168"])
class Alpha191_168(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        high = ctx["high"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)
        rank1 = rank(group_safe_div(1, close)) * volume / rolling_mean(volume, labels, 20)
        rank2 = rank(group_safe_div(1, close)) * volume / rolling_mean(volume, labels, 20)
        high_rank = high * rank(high - close)
        sum_high_5 = rolling_sum(high, labels, 5) / 5
        result = rank1 * group_safe_div(high_rank, sum_high_5) - rank(vw - shift(vw, labels, 5))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_169", aliases=["alpha191_169"])

@FactorRegistry.register("alpha191_169", aliases=["alpha191_169"])
class Alpha191_169(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        result = -1 * (low - close) * (openn**5) / ((close - high) * (close**5))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_170", aliases=["alpha191_170"])

@FactorRegistry.register("alpha191_170", aliases=["alpha191_170"])
class Alpha191_170(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #170: Complex A/D indicator
        # Alpha170: MEAN of complex A/D formula
        d_high = high - shift(high, labels, 1)
        d_low = low - shift(low, labels, 1)
        close_d1 = shift(close, labels, 1)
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
        diff = rolling_mean(val_up - val_down, labels, 6)
        result = rolling_mean(np.abs(diff), labels, 6)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_171", aliases=["alpha191_171"])

@FactorRegistry.register("alpha191_171", aliases=["alpha191_171"])
class Alpha191_171(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    # BLOCKED_BY_OP: complex logic with pandas/for-loops
    def evaluate(self, ctx):
        from .compute_fallback_factor import _evaluate_via_compute
        return _evaluate_via_compute(self, ctx)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_172", aliases=["alpha191_172"])

@FactorRegistry.register("alpha191_172", aliases=["alpha191_172"])
class Alpha191_172(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        cond = close > shift(close, labels, 1)
        std20 = rolling_std(close, labels, 20)
        upside_std = pd.Series(np.where(cond, std20, 0.0), index=close.index)
        result = rolling_mean(upside_std, 20, labels, 1)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_173", aliases=["alpha191_173"])

@FactorRegistry.register("alpha191_173", aliases=["alpha191_173"])
class Alpha191_173(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        high = ctx["high"]
        low = ctx["low"]
        prev_close = shift(close, labels, 1)
        hl = high - low
        hpc = np.abs(prev_close - high)
        lpc = np.abs(prev_close - low)
        tr = np.maximum(np.maximum(hl, hpc), lpc)
        result = rolling_mean(tr, labels, 6)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_174", aliases=["alpha191_174"])

@FactorRegistry.register("alpha191_174", aliases=["alpha191_174"])
class Alpha191_174(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        stoch = group_safe_div(close - rolling_min(low, labels, 12), rolling_max(high, labels, 12) - rolling_min(low, labels, 12))
        result = rolling_corr(rank(stoch), rank(volume), labels, 6)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_175", aliases=["alpha191_175"])

@FactorRegistry.register("alpha191_175", aliases=["alpha191_175"])
class Alpha191_175(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        result = (20 - rolling_max(high, labels, 20)) * 100 / 20
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_176", aliases=["alpha191_176"])

@FactorRegistry.register("alpha191_176", aliases=["alpha191_176"])
class Alpha191_176(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]
        result = group_safe_div(close - shift(close, labels, 1), shift(close, labels, 1)) * volume
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_177", aliases=["alpha191_177"])

@FactorRegistry.register("alpha191_177", aliases=["alpha191_177"])
class Alpha191_177(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)
        result = rank(rolling_corr(vw, volume, labels, 4)) * rank(
        rolling_corr(rank(low), rank(rolling_mean(volume, 50)), labels, 12)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_178", aliases=["alpha191_178"])

@FactorRegistry.register("alpha191_178", aliases=["alpha191_178"])
class Alpha191_178(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        volume = ctx["volume"]
        cond = rolling_mean(volume, labels, 20) < volume
        delta_close = (close - shift(close, labels, 7))
        tsr = rolling_rank(np.abs(delta_close), labels, 60) * np.np.sign(delta_close)
        result = pd.Series(np.where(cond, -1 * tsr, -1 * volume), index=close.index)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_179", aliases=["alpha191_179"])

@FactorRegistry.register("alpha191_179", aliases=["alpha191_179"])
class Alpha191_179(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        vw = vwap_from_ctx(ctx)

        # Alpha191 #179: Benchmark-relative volatility (needs external data)
        # Alpha179: Benchmark-relative formula - using close volatility as fallback
        ret = group_safe_div(close - shift(close, labels, 1), shift(close, labels, 1))
        ret_dev = ret - rolling_mean(ret, labels, 20)
        result = rolling_mean(ret_dev**2, labels, 20)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_180", aliases=["alpha191_180"])

@FactorRegistry.register("alpha191_180", aliases=["alpha191_180"])
class Alpha191_180(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "open": ("ohlcv", "open", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    # BLOCKED_BY_OP: complex logic with pandas/for-loops
    def evaluate(self, ctx):
        from .compute_fallback_factor import _evaluate_via_compute
        return _evaluate_via_compute(self, ctx)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_181", aliases=["alpha191_181"])

@FactorRegistry.register("alpha191_181", aliases=["alpha191_181"])
class Alpha191_181(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        mean_close = rolling_mean(close, labels, 24)
        diff = close - mean_close
        sumac_val = rolling_sum(diff, labels, 24)
        result = group_safe_div(
        rolling_max(sumac_val, labels, 24) - rolling_min(sumac_val, labels, 24), rolling_std(close, labels, 24)
        )
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_182", aliases=["alpha191_182"])

@FactorRegistry.register("alpha191_182", aliases=["alpha191_182"])
class Alpha191_182(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        oc_diff = openn - close
        result = rank(rolling_corr(shift(oc_diff, labels, 1), close, labels, 200)) + rank(oc_diff)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_183", aliases=["alpha191_183"])

@FactorRegistry.register("alpha191_183", aliases=["alpha191_183"])
class Alpha191_183(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        delta = close - shift(close, labels, 1)
        pos_ret = pd.Series(np.where(delta > 0, delta, 0.0), index=close.index)
        sum_pos = rolling_sum(pos_ret, labels, 20)
        ratio = group_safe_div(pos_ret, sum_pos)
        result = rolling_sum(ratio > 0.5, labels, 20) / 20
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_184", aliases=["alpha191_184"])

@FactorRegistry.register("alpha191_184", aliases=["alpha191_184"])
class Alpha191_184(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        openn = ctx["open"]
        result = rank(-1 * (1 - group_safe_div(openn, close)) ** 2)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_185", aliases=["alpha191_185"])

@FactorRegistry.register("alpha191_185", aliases=["alpha191_185"])
class Alpha191_185(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        high = ctx["high"]
        low = ctx["low"]
        prev_close = shift(close, labels, 1)
        hl = high - low
        hpcc = np.abs(prev_close - high)
        lpcc = np.abs(prev_close - low)
        tr = np.maximum(np.maximum(hl, hpcc), lpcc)
        result = rolling_mean(tr, labels, 14)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_186", aliases=["alpha191_186"])

@FactorRegistry.register("alpha191_186", aliases=["alpha191_186"])
class Alpha191_186(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "open": ("ohlcv", "open", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        openn = ctx["open"]
        high = ctx["high"]
        cond = openn <= shift(openn, labels, 1)
        range_val = np.maximum(high - openn, openn - shift(openn, labels, 1))
        bullish_range = pd.Series(np.where(cond, 0.0, range_val), index=openn.index)
        result = rolling_sum(bullish_range, labels, 20)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_187", aliases=["alpha191_187"])

@FactorRegistry.register("alpha191_187", aliases=["alpha191_187"])
class Alpha191_187(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        high = ctx["high"]
        low = ctx["low"]
        hl = high - low
        result = group_safe_div(hl - rolling_mean(hl, 11, labels, 2), rolling_mean(hl, 11, labels, 2)) * 100
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_188", aliases=["alpha191_188"])

@FactorRegistry.register("alpha191_188", aliases=["alpha191_188"])
class Alpha191_188(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        result = rolling_mean(np.abs(close - rolling_mean(close, 6)), labels, 6)
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_189", aliases=["alpha191_189"])

@FactorRegistry.register("alpha191_189", aliases=["alpha191_189"])
class Alpha191_189(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        ret = group_safe_div(close - shift(close, labels, 1), shift(close, labels, 1))
        result = np.np.log(rolling_mean(np.abs(ret), labels, 20))
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_190", aliases=["alpha191_190"])

@FactorRegistry.register("alpha191_190", aliases=["alpha191_190"])
class Alpha191_190(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "volume": ("ohlcv", "volume", "qfq")
    }

    def evaluate(self, ctx):
        import numpy as np
        labels = ctx.group_labels
        close = ctx["close"]
        high = ctx["high"]
        low = ctx["low"]
        volume = ctx["volume"]
        result = rolling_corr(rolling_mean(volume, 20), low, labels, 5) + (high + low) / 2 - close
        return result.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
@FactorRegistry.register("alpha191_191", aliases=["alpha191_191"])

@FactorRegistry.register("alpha191_191", aliases=["alpha191_191"])
class Alpha191_191(Factor):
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

    inputs = {
        "close": ("ohlcv", "close", "qfq")
    }

    # BLOCKED_BY_OP: complex logic with pandas/for-loops
    def evaluate(self, ctx):
        from .compute_fallback_factor import _evaluate_via_compute
        return _evaluate_via_compute(self, ctx)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs):
        return Factor.compute(self, symbol, end_date=end_date, **kwargs)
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
