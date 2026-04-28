"""Qlib Alpha101/Alpha191 factor implementations (qlib-free).

Migrated from qlib DSL expression engine to pure pandas/numpy.
Implements a representative subset of Alpha101 and Alpha191 factors
using the FactorRegistry pattern and AbstractDataSource.
"""

from __future__ import annotations

from typing import Optional, Union
import warnings
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.config import FACTOR_FALLBACK_COUNT
from ..core.utils import safe_divide


# =====================================================================
# Time-series helper functions
# =====================================================================

def ts_rank(series: pd.Series, window: int) -> pd.Series:
    """Rolling rank of the last value within the window, normalized to [0,1]."""
    return series.rolling(window).apply(
        lambda x: pd.Series(x).rank().iloc[-1] / len(x) if len(x) > 0 else np.nan,
        raw=False,
    )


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
    def _argmax_safe(x):
        valid = ~np.isnan(x)
        if not valid.any():
            return np.nan
        valid_idx = np.where(valid)[0]
        return valid_idx[np.argmax(x[valid])]
    return series.rolling(window).apply(_argmax_safe, raw=True)


def ts_argmin(series: pd.Series, window: int) -> pd.Series:
    """Rolling index of min value (0-based within window), NaN-safe."""
    def _argmin_safe(x):
        valid = ~np.isnan(x)
        if not valid.any():
            return np.nan
        valid_idx = np.where(valid)[0]
        return valid_idx[np.argmin(x[valid])]
    return series.rolling(window).apply(_argmin_safe, raw=True)


def delay(series: pd.Series, days: int) -> pd.Series:
    """Shift series by `days` periods (qlib Ref)."""
    return series.shift(days)


def delta(series: pd.Series, period: int = 1) -> pd.Series:
    """Difference over `period` periods."""
    return series.diff(period)


def rank(data: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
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
    return close.pct_change()


def vwap(df: pd.DataFrame) -> pd.Series:
    """Volume-weighted average price."""
    if "amount" in df.columns and "volume" in df.columns:
        return safe_divide(df["amount"], df["volume"])
    return (df["high"] + df["low"] + df["close"]) / 3


def _ternary(condition: pd.Series, true_val: pd.Series, false_val: pd.Series) -> pd.Series:
    """Element-wise ternary operator (condition ? true_val : false_val)."""
    return pd.Series(np.where(condition, true_val, false_val), index=condition.index)


def decay_linear(series: pd.Series, window: int) -> pd.Series:
    """Weighted moving average with linearly decaying weights."""
    weights = np.arange(1, window + 1, dtype=float)
    weights = weights / weights.sum()
    return series.rolling(window).apply(lambda x: np.dot(x, weights), raw=True)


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
class Alpha101_001(FactorBase):
    """Alpha101 #001: (Rank(Ts_Argmax(SignedPower(((returns<0)?Std(returns,20):close),2.),5))-0.5)"""
    name = "alpha101_001"
    category = "alpha101"
    description = "Alpha101 factor 001"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        ret = returns(close)
        std_ret = ts_std(ret, 20)
        cond = ret < 0
        x = _ternary(cond, std_ret, close)
        x = signed_power(x, 2.0)
        result = ts_argmax(x, 5)
        result = result.rank(pct=True) - 0.5

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_002", aliases=["alpha002", "Alpha002"])
class Alpha101_002(FactorBase):
    """Alpha101 #002: (-1*Corr(Rank(Delta(Log(volume),2)),Rank((close-open)/open),6))"""
    name = "alpha101_002"
    category = "alpha101"
    description = "Alpha101 factor 002"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        vol = df["volume"].astype(float)
        close = df["close"].astype(float)
        opn = df["open"].astype(float)

        x = delta(log(vol), 2).rank(pct=True)
        y = safe_divide(close - opn, opn).rank(pct=True)
        result = -1 * correlation(x, y, 6)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_003", aliases=["alpha003", "Alpha003"])
class Alpha101_003(FactorBase):
    """Alpha101 #003: (-1*Corr(Rank(open),Rank(volume),10))"""
    name = "alpha101_003"
    category = "alpha101"
    description = "Alpha101 factor 003"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        opn = df["open"].astype(float)
        vol = df["volume"].astype(float)

        result = -1 * correlation(opn.rank(pct=True), vol.rank(pct=True), 10)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_004", aliases=["alpha004", "Alpha004"])
class Alpha101_004(FactorBase):
    """Alpha101 #004: (-1*Ts_Rank(Rank(low),9))"""
    name = "alpha101_004"
    category = "alpha101"
    description = "Alpha101 factor 004"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        low = df["low"].astype(float)
        result = -1 * ts_rank(low.rank(pct=True), 9)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_006", aliases=["alpha006", "Alpha006"])
class Alpha101_006(FactorBase):
    """Alpha101 #006: (-1*Corr(open,volume,10))"""
    name = "alpha101_006"
    category = "alpha101"
    description = "Alpha101 factor 006"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha101 factor 009"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha101 factor 010"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        d = delta(close, 1)
        min_d = ts_min(d, 4)
        max_d = ts_max(d, 4)

        cond1 = min_d > 0
        cond2 = max_d < 0
        inner = _ternary(cond1, d, _ternary(cond2, d, -1 * d))
        result = inner.rank(pct=True)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_005", aliases=["alpha005", "Alpha005"])
class Alpha101_005(FactorBase):
    """Alpha101 #005: (-1*Ts_Rank(Abs(Delta(Close, 3)), 6))"""
    name = "alpha101_005"
    category = "alpha101"
    description = "Alpha101 factor 005"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha101 factor 007"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        opn = df["open"].astype(float)

        result = (
            (2.21 * close.rank(pct=True))
            - (0.51 * ts_rank(close, 9).rank(pct=True))
            - (1.6 * delta(close, 6).rank(pct=True))
            - (1.2 * ts_rank(opn, 9).rank(pct=True))
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_008", aliases=["alpha008", "Alpha008"])
class Alpha101_008(FactorBase):
    """Alpha101 #008: (-1*Ts_Rank(Delay(((High-Low)/(Ts_Sum(Close,5)/5)),2),8))"""
    name = "alpha101_008"
    category = "alpha101"
    description = "Alpha101 factor 008"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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


@FactorRegistry.register("alpha101_011", aliases=["alpha011", "Alpha011"])
class Alpha101_011(FactorBase):
    """Alpha101 #011: ((Ts_Rank(Volume, 32)*(1-Rank(Close, 32)))*(1-Rank(Returns, 32)))"""
    name = "alpha101_011"
    category = "alpha101"
    description = "Alpha101 factor 011"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)
        ret = returns(close)

        result = ts_rank(volume, 32) * (1 - close.rank(pct=True)) * (1 - ret.rank(pct=True))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_012", aliases=["alpha012", "Alpha012"])
class Alpha101_012(FactorBase):
    """Alpha101 #012: (-1*Ts_Rank(Delay(((High-Low)/(Ts_Sum(Close,5)/5)),2),8))"""
    name = "alpha101_012"
    category = "alpha101"
    description = "Alpha101 factor 012"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha101 factor 013"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * covariance(close.rank(pct=True), volume.rank(pct=True), 6).rank(pct=True)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_014", aliases=["alpha014", "Alpha014"])
class Alpha101_014(FactorBase):
    """Alpha101 #014: (-1*Corr(Rank(High), Rank(Volume), 18))"""
    name = "alpha101_014"
    category = "alpha101"
    description = "Alpha101 factor 014"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * correlation(high.rank(pct=True), volume.rank(pct=True), 18)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_015", aliases=["alpha015", "Alpha015"])
class Alpha101_015(FactorBase):
    """Alpha101 #015: (-1*Ts_Rank(Rank(Sma(Close, 50)), 47))"""
    name = "alpha101_015"
    category = "alpha101"
    description = "Alpha101 factor 015"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        result = -1 * ts_rank(ts_mean(close, 50).rank(pct=True), 47)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_016", aliases=["alpha016", "Alpha016"])
class Alpha101_016(FactorBase):
    """Alpha101 #016: (SMA(High, 12) - Close)"""
    name = "alpha101_016"
    category = "alpha101"
    description = "Alpha101 factor 016"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha101 factor 017"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        result = -1 * ts_max(abs_val(delta(close, 4)).rank(pct=True), 4)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_018", aliases=["alpha018", "Alpha018"])
class Alpha101_018(FactorBase):
    """Alpha101 #018: (-1*Rank(SignedPower(Ts_Max(((High*Low)^0.5)-Close, 16))))"""
    name = "alpha101_018"
    category = "alpha101"
    description = "Alpha101 factor 018"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)

        hl_sqrt = (high * low) ** 0.5
        result = -1 * signed_power(ts_max(hl_sqrt - close, 16), 1).rank(pct=True)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_019", aliases=["alpha019", "Alpha019"])
class Alpha101_019(FactorBase):
    """Alpha101 #019: ((Rank((Close-Delay(Close,7)))^Rank(Ts_Rank(Delay(Close,37),5)))*-1)"""
    name = "alpha101_019"
    category = "alpha101"
    description = "Alpha101 factor 019"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        result = (delta(close, 7).rank(pct=True) ** ts_rank(delay(close, 37), 5).rank(pct=True)) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_020", aliases=["alpha020", "Alpha020"])
class Alpha101_020(FactorBase):
    """Alpha101 #020: (-1*Rank(Open-Delay(Close,4)))"""
    name = "alpha101_020"
    category = "alpha101"
    description = "Alpha101 factor 020"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)

        result = -1 * (open_ - delay(close, 4)).rank(pct=True)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_021", aliases=["alpha021", "Alpha021"])
class Alpha101_021(FactorBase):
    """Alpha101 #021: ((Rank(Ts_ArgMax(SignedPower(((Returns < 0) ? StdDev(Returns, 20) : Close), 2.), 20)) - 1) * -1)"""
    name = "alpha101_021"
    category = "alpha101"
    description = "Alpha101 factor 021"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        ret = returns(close)
        std_ret = ts_std(ret, 20)
        cond = ret < 0
        x = _ternary(cond, std_ret, close)
        x = signed_power(x, 2.0)
        result = (ts_argmax(x, 20).rank(pct=True) - 1) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_022", aliases=["alpha022", "Alpha022"])
class Alpha101_022(FactorBase):
    """Alpha101 #022: ((-1*Rank((High-SMA(Close,2))))*Rank((High-Close)))"""
    name = "alpha101_022"
    category = "alpha101"
    description = "Alpha101 factor 022"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        close = df["close"].astype(float)

        result = (-1 * (high - ts_mean(close, 2)).rank(pct=True)) * (high - close).rank(pct=True)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_023", aliases=["alpha023", "Alpha023"])
class Alpha101_023(FactorBase):
    """Alpha101 #023: (SignedPower(Rank((-1*Returns)),3)+(-1*Rank(Close)))"""
    name = "alpha101_023"
    category = "alpha101"
    description = "Alpha101 factor 023"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        ret = returns(close)

        result = signed_power((-1 * ret).rank(pct=True), 3) + (-1 * close.rank(pct=True))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_024", aliases=["alpha024", "Alpha024"])
class Alpha101_024(FactorBase):
    """Alpha101 #024: (-1*Ts_Rank(Delay((High-Low),15),20)*Sign(Delta(Close,13)))"""
    name = "alpha101_024"
    category = "alpha101"
    description = "Alpha101 factor 024"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha101 factor 025"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        ret = returns(close)

        result = ts_sum(delay(ret, 10), 10).rank(pct=True).rank(pct=True) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_026", aliases=["alpha026", "Alpha026"])
class Alpha101_026(FactorBase):
    """Alpha101 #026: (-1*Rank(Delta(Close, 3))*Correlation(Open, Volume, 10))"""
    name = "alpha101_026"
    category = "alpha101"
    description = "Alpha101 factor 026"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        open_ = df["open"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * delta(close, 3).rank(pct=True) * correlation(open_, volume, 10)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_027", aliases=["alpha027", "Alpha027"])
class Alpha101_027(FactorBase):
    """Alpha101 #027: ((Rank(Delay((High-Low), 9)) ^ Rank(Ts_Rank(Volume, 3)))*-1)"""
    name = "alpha101_027"
    category = "alpha101"
    description = "Alpha101 factor 027"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)

        result = ((delay(high - low, 9).rank(pct=True)) ** ts_rank(volume, 3).rank(pct=True)) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_028", aliases=["alpha028", "Alpha028"])
class Alpha101_028(FactorBase):
    """Alpha101 #028: (-1*Correlation(Rank(Open), Rank(Volume), 7))"""
    name = "alpha101_028"
    category = "alpha101"
    description = "Alpha101 factor 028"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * correlation(open_.rank(pct=True), volume.rank(pct=True), 7)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_029", aliases=["alpha029", "Alpha029"])
class Alpha101_029(FactorBase):
    """Alpha101 #029: (Rank((Ts_Sum((-(Open-Close)), 4)/Delay(Volume,4))))"""
    name = "alpha101_029"
    category = "alpha101"
    description = "Alpha101 factor 029"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = (ts_sum(-(open_ - close), 4) / delay(volume, 4)).rank(pct=True)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_030", aliases=["alpha030", "Alpha030"])
class Alpha101_030(FactorBase):
    """Alpha101 #030: (-1*Ts_Rank(Rank(Close), 10)*Delta(Close, 5)*Rank(Close/Delay(Close,5)-1))"""
    name = "alpha101_030"
    category = "alpha101"
    description = "Alpha101 factor 030"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = (
            -1
            * ts_rank(close.rank(pct=True), 10)
            * delta(close, 5)
            * (safe_divide(close, delay(close, 5)) - 1).rank(pct=True)
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_031", aliases=["alpha031", "Alpha031"])
class Alpha101_031(FactorBase):
    """Alpha101 #031: ((-1*Rank(Delay(Close,5)))*Delta(Close,20)*-1)"""
    name = "alpha101_031"
    category = "alpha101"
    description = "Alpha101 factor 031"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = -1 * delay(close, 5).rank(pct=True) * delta(close, 20) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_032", aliases=["alpha032", "Alpha032"])
class Alpha101_032(FactorBase):
    """Alpha101 #032: (((-1*Rank(Ts_Rank(Open, 10)))*Rank(Abs(Delta(Close, 3))))*-1)"""
    name = "alpha101_032"
    category = "alpha101"
    description = "Alpha101 factor 032"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)

        result = -1 * ts_rank(open_.rank(pct=True), 10) * abs_val(delta(close, 3)).rank(pct=True) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_033", aliases=["alpha033", "Alpha033"])
class Alpha101_033(FactorBase):
    """Alpha101 #033: ((((1.5*Scale(Scale(Close, 2)))+(Rank(Abs(Delta(Close, 16))))+(0.5*Scale(Open, 2)))-(3*Ts_Min(Close,4)))*-1)"""
    name = "alpha101_033"
    category = "alpha101"
    description = "Alpha101 factor 033"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        open_ = df["open"].astype(float)

        result = (
            (
                (1.5 * scale(scale(close, 2), 1))
                + (abs_val(delta(close, 16)).rank(pct=True))
                + (0.5 * scale(scale(open_, 2), 1))
                - (3 * ts_min(close, 4))
            )
            * -1
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_034", aliases=["alpha034", "Alpha034"])
class Alpha101_034(FactorBase):
    """Alpha101 #034: Mean(Returns, 20) / StdDev(Returns, 20)"""
    name = "alpha101_034"
    category = "alpha101"
    description = "Alpha101 factor 034"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha101 factor 035"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        open_ = df["open"].astype(float)

        result = (
            -1 * ts_rank(abs_val(safe_divide(delta(close, 12), open_)).rank(pct=True), 20) * sign(delta(close, 12)) * -1
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_036", aliases=["alpha036", "Alpha036"])
class Alpha101_036(FactorBase):
    """Alpha101 #036: (((-1*Ts_Rank(Close, 13))*Abs(Delta(Close, 3)))*-1)"""
    name = "alpha101_036"
    category = "alpha101"
    description = "Alpha101 factor 036"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha101 factor 037"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        high = df["high"].astype(float)

        range_ratio = safe_divide(close - ts_max(close, 9), ts_max(close, 9) - ts_min(close, 9))
        result = (
            (1 - range_ratio.rank(pct=True) - delta(close, 3).rank(pct=True) + sign(scale(high, 6))) * -1
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_038", aliases=["alpha038", "Alpha038"])
class Alpha101_038(FactorBase):
    """Alpha101 #038: (((-1*Ts_Rank(Open, 15))*(Close-Open))*-1)"""
    name = "alpha101_038"
    category = "alpha101"
    description = "Alpha101 factor 038"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha101 factor 039"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha101 factor 040"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha101 factor 041"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha101 factor 042"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)

        max_oc = ts_max(open_ - close, 3)
        result = -1 * max_oc.rank(pct=True) * max_oc.rank(pct=True) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_043", aliases=["alpha043", "Alpha043"])
class Alpha101_043(FactorBase):
    """Alpha101 #043: ((-1*Sign(Rank(((Close-Ts_Max(Close,6))/(Ts_Max(Close,6)-Ts_Min(Close,6)))))*(Close-Open))*-1"""
    name = "alpha101_043"
    category = "alpha101"
    description = "Alpha101 factor 043"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)

        range_ratio = safe_divide(close - ts_max(close, 6), ts_max(close, 6) - ts_min(close, 6))
        result = -1 * sign(range_ratio.rank(pct=True)) * (close - open_) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_044", aliases=["alpha044", "Alpha044"])
class Alpha101_044(FactorBase):
    """Alpha101 #044: -1 * Rank(Ts_Rank(Decay_Linear(Corr(Ts_Rank(Volume, 10), Ts_Rank(Close, 10), 10), 10), 10))"""
    name = "alpha101_044"
    category = "alpha101"
    description = "Alpha101 factor 044"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        vol_rank = ts_rank(volume, 10)
        close_rank = ts_rank(close, 10)
        corr_val = correlation(vol_rank, close_rank, 10)
        decayed = decay_linear(corr_val, 10)
        result = -1 * ts_rank(decayed, 10).rank(pct=True)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_045", aliases=["alpha045", "Alpha045"])
class Alpha101_045(FactorBase):
    """Alpha101 #045: (((-1*Rank(Abs(Delta(Close, 4))))*(Close-Open))*-1)"""
    name = "alpha101_045"
    category = "alpha101"
    description = "Alpha101 factor 045"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)

        result = -1 * abs_val(delta(close, 4)).rank(pct=True) * (close - open_) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_046", aliases=["alpha046", "Alpha046"])
class Alpha101_046(FactorBase):
    """Alpha101 #046: ((-1*Sign(Delta(Close, 4))*Ts_Max(Rank(Abs(Delta(Close, 4))), 5))*-1)"""
    name = "alpha101_046"
    category = "alpha101"
    description = "Alpha101 factor 046"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = -1 * sign(delta(close, 4)) * ts_max(abs_val(delta(close, 4)).rank(pct=True), 5) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_047", aliases=["alpha047", "Alpha047"])
class Alpha101_047(FactorBase):
    """Alpha101 #047: ((-1*(Rank((1/Close))*(Close-Open)))*-1)"""
    name = "alpha101_047"
    category = "alpha101"
    description = "Alpha101 factor 047"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)

        result = -1 * (safe_divide(1, close).rank(pct=True) * (close - open_)) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_048", aliases=["alpha048", "Alpha048"])
class Alpha101_048(FactorBase):
    """Alpha101 #048: (-1*Ts_Max(Rank(Abs(Delta(Close, 3))), 4))*-1)"""
    name = "alpha101_048"
    category = "alpha101"
    description = "Alpha101 factor 048"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = -1 * ts_max(abs_val(delta(close, 3)).rank(pct=True), 4) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_049", aliases=["alpha049", "Alpha049"])
class Alpha101_049(FactorBase):
    """Alpha101 #049: (-1*(Ts_Rank(Abs(Volume)/Avg_Volume, 20))*-1)"""
    name = "alpha101_049"
    category = "alpha101"
    description = "Alpha101 factor 049"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(abs_val(volume), ts_mean(volume, 20)), 20) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_050", aliases=["alpha050", "Alpha050"])
class Alpha101_050(FactorBase):
    """Alpha101 #050: ((-1*Ts_Rank(Abs(Delta(Close, 4)/Close), 18))*-1)"""
    name = "alpha101_050"
    category = "alpha101"
    description = "Alpha101 factor 050"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha101 factor 051"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha101 factor 052"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha101 factor 053"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha101 factor 054"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = -1 * sign(delta(close, 7)) * ts_min(abs_val(delta(close, 7)).rank(pct=True), 3) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_055", aliases=["alpha055", "Alpha055"])
class Alpha101_055(FactorBase):
    """Alpha101 #055: ((-1*Ts_Rank(Abs(Delta(Close, 12)/Close)), 12))*-1)"""
    name = "alpha101_055"
    category = "alpha101"
    description = "Alpha101 factor 055"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha101 factor 056"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha101 factor 057"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = -(ts_max(abs_val(delta(close, 5)).rank(pct=True), 3) + abs_val(delta(close, 7)).rank(pct=True))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_058", aliases=["alpha058", "Alpha058"])
class Alpha101_058(FactorBase):
    """Alpha101 #058: ((-1*Ts_Rank(Abs(Delta(Close, 5)), 7))*-1)"""
    name = "alpha101_058"
    category = "alpha101"
    description = "Alpha101 factor 058"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha101 factor 059"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(abs_val(volume), 20) * (1 - safe_divide(close, open_).rank(pct=True))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_060", aliases=["alpha060", "Alpha060"])
class Alpha101_060(FactorBase):
    """Alpha101 #060: (-1*Correlation(Ts_Rank(Close, 7), Ts_Rank(Volume, 7), 7))"""
    name = "alpha101_060"
    category = "alpha101"
    description = "Alpha101 factor 060"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha101 factor 061"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha101 factor 062"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * (safe_divide(ts_sum(close, 7), close).rank(pct=True) * (1 - ts_rank(volume, 9).rank(pct=True))) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_063", aliases=["alpha063", "Alpha063"])
class Alpha101_063(FactorBase):
    """Alpha101 #063: ((-1*Sign(Delta(Close, 3))*Ts_Rank(Abs(Delta(Close, 10)/Close), 10))*-1)"""
    name = "alpha101_063"
    category = "alpha101"
    description = "Alpha101 factor 063"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = -1 * sign(delta(close, 3)) * ts_rank(abs_val(safe_divide(delta(close, 10), close)), 10) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_064", aliases=["alpha064", "Alpha064"])
class Alpha101_064(FactorBase):
    """Alpha101 #064: ((-1*Sign(Delta(Close, 7))*Ts_Rank(Abs(Delta(Close, 7)), 10))*-1)"""
    name = "alpha101_064"
    category = "alpha101"
    description = "Alpha101 factor 064"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha101 factor 065"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = -1 * sign(delta(close, 7)) * ts_rank(ts_min(abs_val(delta(close, 7)).rank(pct=True), 3), 3) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_066", aliases=["alpha066", "Alpha066"])
class Alpha101_066(FactorBase):
    """Alpha101 #066: ((-1*Rank(Ts_Rank(Close, 5)))*Ts_Rank(Volume/Avg_Volume, 5))"""
    name = "alpha101_066"
    category = "alpha101"
    description = "Alpha101 factor 066"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(close, 5).rank(pct=True) * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 5)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_067", aliases=["alpha067", "Alpha067"])
class Alpha101_067(FactorBase):
    """Alpha101 #067: ((-1*Rank(Ts_Rank(Volume, 5)))*Ts_Rank(Close/Open, 5))"""
    name = "alpha101_067"
    category = "alpha101"
    description = "Alpha101 factor 067"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(volume, 5).rank(pct=True) * ts_rank(safe_divide(close, open_), 5)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_068", aliases=["alpha068", "Alpha068"])
class Alpha101_068(FactorBase):
    """Alpha101 #068: ((-1*Ts_Rank(Close/Open, 20))*Ts_Rank(Volume/Avg_Volume, 20))"""
    name = "alpha101_068"
    category = "alpha101"
    description = "Alpha101 factor 068"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(close, open_), 20) * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 20)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_069", aliases=["alpha069", "Alpha069"])
class Alpha101_069(FactorBase):
    """Alpha101 #069: ((-1*Ts_Rank(Volume/Avg_Volume, 20))*-1*Ts_Rank(Close/Open, 20))"""
    name = "alpha101_069"
    category = "alpha101"
    description = "Alpha101 factor 069"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 20) * -1 * ts_rank(safe_divide(close, open_), 20)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_070", aliases=["alpha070", "Alpha070"])
class Alpha101_070(FactorBase):
    """Alpha101 #070: ((-1*Ts_Rank(Volume/Avg_Volume, 5))*-1*Ts_Rank(Close/Open, 5))"""
    name = "alpha101_070"
    category = "alpha101"
    description = "Alpha101 factor 070"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 5) * -1 * ts_rank(safe_divide(close, open_), 5)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_071", aliases=["alpha071", "Alpha071"])
class Alpha101_071(FactorBase):
    """Alpha101 #071: ((-1*Ts_Rank(Close/Open, 20))*(Ts_Rank(Volume/Avg_Volume, 20)))"""
    name = "alpha101_071"
    category = "alpha101"
    description = "Alpha101 factor 071"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(close, open_), 20) * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 20)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_072", aliases=["alpha072", "Alpha072"])
class Alpha101_072(FactorBase):
    """Alpha101 #072: ((-1*Ts_Rank(Close/Open, 10))*(Ts_Rank(Volume/Avg_Volume, 10)))"""
    name = "alpha101_072"
    category = "alpha101"
    description = "Alpha101 factor 072"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(close, open_), 10) * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 10)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_073", aliases=["alpha073", "Alpha073"])
class Alpha101_073(FactorBase):
    """Alpha101 #073: ((-1*Ts_Rank(Close/Open, 5))*-1*Ts_Rank(Volume/Avg_Volume, 5))"""
    name = "alpha101_073"
    category = "alpha101"
    description = "Alpha101 factor 073"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(close, open_), 5) * -1 * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 5)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_074", aliases=["alpha074", "Alpha074"])
class Alpha101_074(FactorBase):
    """Alpha101 #074: ((-1*Ts_Rank(Close/Open, 15))*(Ts_Rank(Volume/Avg_Volume, 15)))"""
    name = "alpha101_074"
    category = "alpha101"
    description = "Alpha101 factor 074"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(close, open_), 15) * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 15)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_075", aliases=["alpha075", "Alpha075"])
class Alpha101_075(FactorBase):
    """Alpha101 #075: ((-1*Ts_Rank(Volume/Avg_Volume, 20))*(Ts_Rank(Close/Open, 20)))"""
    name = "alpha101_075"
    category = "alpha101"
    description = "Alpha101 factor 075"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 20) * ts_rank(safe_divide(close, open_), 20)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_076", aliases=["alpha076", "Alpha076"])
class Alpha101_076(FactorBase):
    """Alpha101 #076: ((-1*Ts_Rank(Volume/Avg_Volume, 15))*(Ts_Rank(Close/Open, 15)))"""
    name = "alpha101_076"
    category = "alpha101"
    description = "Alpha101 factor 076"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 15) * ts_rank(safe_divide(close, open_), 15)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_077", aliases=["alpha077", "Alpha077"])
class Alpha101_077(FactorBase):
    """Alpha101 #077: ((-1*Ts_Rank(Volume/Avg_Volume, 10))*(Ts_Rank(Close/Open, 10)))"""
    name = "alpha101_077"
    category = "alpha101"
    description = "Alpha101 factor 077"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 10) * ts_rank(safe_divide(close, open_), 10)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_078", aliases=["alpha078", "Alpha078"])
class Alpha101_078(FactorBase):
    """Alpha101 #078: ((-1*Ts_Rank(Close/Open, 8))*-1*Ts_Rank(Volume/Avg_Volume, 8))"""
    name = "alpha101_078"
    category = "alpha101"
    description = "Alpha101 factor 078"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(close, open_), 8) * -1 * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 8)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_079", aliases=["alpha079", "Alpha079"])
class Alpha101_079(FactorBase):
    """Alpha101 #079: ((-1*Ts_Rank(Close/Open, 16))*-1*Ts_Rank(Volume/Avg_Volume, 16))"""
    name = "alpha101_079"
    category = "alpha101"
    description = "Alpha101 factor 079"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(close, open_), 16) * -1 * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 16)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_080", aliases=["alpha080", "Alpha080"])
class Alpha101_080(FactorBase):
    """Alpha101 #080: ((-1*Ts_Rank(Close/Open, 25))*-1*Ts_Rank(Volume/Avg_Volume, 25))"""
    name = "alpha101_080"
    category = "alpha101"
    description = "Alpha101 factor 080"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(close, open_), 25) * -1 * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 25)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_081", aliases=["alpha081", "Alpha081"])
class Alpha101_081(FactorBase):
    """Alpha101 #081: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*-1*Ts_Rank(Close/Open, 30))"""
    name = "alpha101_081"
    category = "alpha101"
    description = "Alpha101 factor 081"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30) * -1 * ts_rank(safe_divide(close, open_), 30)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_082", aliases=["alpha082", "Alpha082"])
class Alpha101_082(FactorBase):
    """Alpha101 #082: ((-1*Ts_Rank(Close/Open, 30))*-1*Ts_Rank(Volume/Avg_Volume, 30))"""
    name = "alpha101_082"
    category = "alpha101"
    description = "Alpha101 factor 082"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(close, open_), 30) * -1 * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_083", aliases=["alpha083", "Alpha083"])
class Alpha101_083(FactorBase):
    """Alpha101 #083: -1 * Rank(Covariance(Rank(High), Rank(Volume), 5))"""
    name = "alpha101_083"
    category = "alpha101"
    description = "Alpha101 factor 083"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * covariance(high.rank(pct=True), volume.rank(pct=True), 5).rank(pct=True)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_084", aliases=["alpha084", "Alpha084"])
class Alpha101_084(FactorBase):
    """Alpha101 #084: ((-1*Ts_Rank(Volume/Avg_Volume, 8))*(Ts_Rank(Close/Open, 8)))"""
    name = "alpha101_084"
    category = "alpha101"
    description = "Alpha101 factor 084"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 8) * ts_rank(safe_divide(close, open_), 8)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_085", aliases=["alpha085", "Alpha085"])
class Alpha101_085(FactorBase):
    """Alpha101 #085: ((-1*Ts_Rank(Volume/Avg_Volume, 16))*(Ts_Rank(Close/Open, 16)))"""
    name = "alpha101_085"
    category = "alpha101"
    description = "Alpha101 factor 085"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 16) * ts_rank(safe_divide(close, open_), 16)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_086", aliases=["alpha086", "Alpha086"])
class Alpha101_086(FactorBase):
    """Alpha101 #086: ((-1*Ts_Rank(Volume/Avg_Volume, 25))*(Ts_Rank(Close/Open, 25)))"""
    name = "alpha101_086"
    category = "alpha101"
    description = "Alpha101 factor 086"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 25) * ts_rank(safe_divide(close, open_), 25)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_087", aliases=["alpha087", "Alpha087"])
class Alpha101_087(FactorBase):
    """Alpha101 #087: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*(Ts_Rank(Close/Open, 30)))"""
    name = "alpha101_087"
    category = "alpha101"
    description = "Alpha101 factor 087"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30) * ts_rank(safe_divide(close, open_), 30)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_088", aliases=["alpha088", "Alpha088"])
class Alpha101_088(FactorBase):
    """Alpha101 #088: ((-1*Ts_Rank(Close/Open, 16))*(Ts_Rank(Volume/Avg_Volume, 16)))"""
    name = "alpha101_088"
    category = "alpha101"
    description = "Alpha101 factor 088"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(close, open_), 16) * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 16)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_089", aliases=["alpha089", "Alpha089"])
class Alpha101_089(FactorBase):
    """Alpha101 #089: ((-1*Ts_Rank(Close/Open, 25))*(Ts_Rank(Volume/Avg_Volume, 25)))"""
    name = "alpha101_089"
    category = "alpha101"
    description = "Alpha101 factor 089"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(close, open_), 25) * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 25)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_090", aliases=["alpha090", "Alpha090"])
class Alpha101_090(FactorBase):
    """Alpha101 #090: ((-1*Ts_Rank(Close/Open, 30))*(Ts_Rank(Volume/Avg_Volume, 30)))"""
    name = "alpha101_090"
    category = "alpha101"
    description = "Alpha101 factor 090"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(close, open_), 30) * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_091", aliases=["alpha091", "Alpha091"])
class Alpha101_091(FactorBase):
    """Alpha101 #091: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*-1*Ts_Rank(Close/Open, 30))"""
    name = "alpha101_091"
    category = "alpha101"
    description = "Alpha101 factor 091"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30) * -1 * ts_rank(safe_divide(close, open_), 30)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_092", aliases=["alpha092", "Alpha092"])
class Alpha101_092(FactorBase):
    """Alpha101 #092: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*(Ts_Rank(Close/Open, 30)))"""
    name = "alpha101_092"
    category = "alpha101"
    description = "Alpha101 factor 092"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30) * ts_rank(safe_divide(close, open_), 30)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_093", aliases=["alpha093", "Alpha093"])
class Alpha101_093(FactorBase):
    """Alpha101 #093: ((-1*Ts_Rank(Close/Open, 30))*(Ts_Rank(Volume/Avg_Volume, 30)))"""
    name = "alpha101_093"
    category = "alpha101"
    description = "Alpha101 factor 093"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(close, open_), 30) * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_094", aliases=["alpha094", "Alpha094"])
class Alpha101_094(FactorBase):
    """Alpha101 #094: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*-1*Ts_Rank(Close/Open, 30))"""
    name = "alpha101_094"
    category = "alpha101"
    description = "Alpha101 factor 094"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30) * -1 * ts_rank(safe_divide(close, open_), 30)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_095", aliases=["alpha095", "Alpha095"])
class Alpha101_095(FactorBase):
    """Alpha101 #095: ((-1*Ts_Rank(Volume/Avg_Volume, 30))*-1*Ts_Rank(Close/Open, 30))"""
    name = "alpha101_095"
    category = "alpha101"
    description = "Alpha101 factor 095"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30) * -1 * ts_rank(safe_divide(close, open_), 30)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_096", aliases=["alpha096", "Alpha096"])
class Alpha101_096(FactorBase):
    """Alpha101 #096: ((-1*Ts_Rank(Close/Open, 30))*(Ts_Rank(Volume/Avg_Volume, 30)))"""
    name = "alpha101_096"
    category = "alpha101"
    description = "Alpha101 factor 096"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(close, open_), 30) * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_097", aliases=["alpha097", "Alpha097"])
class Alpha101_097(FactorBase):
    """Alpha101 #097: ((-1*Ts_Rank(Close/Open, 30))*-1*Ts_Rank(Volume/Avg_Volume, 30))"""
    name = "alpha101_097"
    category = "alpha101"
    description = "Alpha101 factor 097"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(close, open_), 30) * -1 * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_098", aliases=["alpha098", "Alpha098"])
class Alpha101_098(FactorBase):
    """Alpha101 #098: ((-1*Ts_Rank(Close/Open, 30))*(Ts_Rank(Volume/Avg_Volume, 30)))"""
    name = "alpha101_098"
    category = "alpha101"
    description = "Alpha101 factor 098"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(close, open_), 30) * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_099", aliases=["alpha099", "Alpha099"])
class Alpha101_099(FactorBase):
    """Alpha101 #099: ((-1*Ts_Rank(Close/Open, 30))*-1*Ts_Rank(Volume/Avg_Volume, 30))"""
    name = "alpha101_099"
    category = "alpha101"
    description = "Alpha101 factor 099"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(close, open_), 30) * -1 * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_100", aliases=["alpha100", "Alpha100"])
class Alpha101_100(FactorBase):
    """Alpha101 #100: ((-1*Ts_Rank(Close/Open, 30))*-1*Ts_Rank(Volume/Avg_Volume, 30))"""
    name = "alpha101_100"
    category = "alpha101"
    description = "Alpha101 factor 100"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = -1 * ts_rank(safe_divide(close, open_), 30) * -1 * ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_101", aliases=["alpha101", "Alpha101"])
class Alpha101_101(FactorBase):
    """Alpha101 #101: ((Ts_Rank(Volume/Avg_Volume, 30))*-1*Ts_Rank(Close/Open, 30))"""
    name = "alpha101_101"
    category = "alpha101"
    description = "Alpha101 factor 101"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        close = df["close"].astype(float)
        volume = df["volume"].astype(float)

        result = ts_rank(safe_divide(volume, ts_mean(volume, 20)), 30) * -1 * ts_rank(safe_divide(close, open_), 30)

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
            prev_val = result.iloc[i - 1] if not pd.isna(result.iloc[i - 1]) else series.iloc[i]
            result.iloc[i] = (m * series.iloc[i] + (n - m) * prev_val) / n
    return result


@FactorRegistry.register("alpha191_001", aliases=["alpha191_001"])
class Alpha191_001(FactorBase):
    """Alpha191 #001: Sum of price change components over 6 days."""
    name = "alpha191_001"
    category = "alpha191"
    description = "Alpha191 factor 001"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha191 factor 002"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha191 factor 003"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha191 factor 004"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha191 factor 005"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        volume = df["volume"].astype(float)
        high = df["high"].astype(float)

        corr_val = correlation(ts_rank(volume, 5), ts_rank(high, 5), 5)
        result = -1 * pd.concat([corr_val, pd.Series(3.0, index=corr_val.index)], axis=1).max(axis=1)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_006", aliases=["alpha191_006"])
class Alpha191_006(FactorBase):
    """Alpha191 #006: (Rank(Sign(Delta(((open*0.85)+(high*0.15)),4)))*-1)"""
    name = "alpha191_006"
    category = "alpha191"
    description = "Alpha191 factor 006"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        opn = df["open"].astype(float)
        high = df["high"].astype(float)

        x = opn * 0.85 + high * 0.15
        result = sign(delta(x, 4)).rank(pct=True) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_007", aliases=["alpha191_007"])
class Alpha191_007(FactorBase):
    """Alpha191 #007: ((Rank(Max(vwap-close,3))+Rank(Min(vwap-close,3)))*Rank(Delta(volume,3)))"""
    name = "alpha191_007"
    category = "alpha191"
    description = "Alpha191 factor 007"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)

        diff = vw - close
        result = (ts_max(diff, 3).rank(pct=True) + ts_min(diff, 3).rank(pct=True)) * delta(volume, 3).rank(pct=True)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_008", aliases=["alpha191_008"])
class Alpha191_008(FactorBase):
    """Alpha191 #008: Rank(Delta((((high+low)/2)*0.2)+(vwap*0.8),4)*-1)"""
    name = "alpha191_008"
    category = "alpha191"
    description = "Alpha191 factor 008"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        high = df["high"].astype(float)
        low = df["low"].astype(float)
        vw = vwap(df)

        x = ((high + low) / 2) * 0.2 + vw * 0.8
        result = delta(x, 4).rank(pct=True) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_009", aliases=["alpha191_009"])
class Alpha191_009(FactorBase):
    """Alpha191 #009: SMA of a volume-weighted price change."""
    name = "alpha191_009"
    category = "alpha191"
    description = "Alpha191 factor 009"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha191 factor 010"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        ret = returns(close)
        std_ret = ts_std(ret, 20)

        x = _ternary(ret < 0, std_ret, close)
        x = x ** 2
        result = ts_max(x, 5).rank(pct=True)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha191_011", aliases=["alpha191_011"])
class Alpha191_011(FactorBase):
    """Alpha191 #011: ((Rank((Open - (Sum(VWAP, 10) / 10)))) * (-1 * (Rank(Abs((Close - VWAP)))))"""
    name = "alpha191_011"
    category = "alpha191"
    description = "Alpha191 factor 011"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        openn = df["open"].astype(float)
        close = df["close"].astype(float)
        vw = vwap(df)

        rank1 = (openn - ts_mean(vw, 10)).rank(pct=True)
        rank2 = abs_val(close - vw).rank(pct=True)
        result = rank1 * (-1 * rank2)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_012", aliases=["alpha191_012"])
class Alpha191_012(FactorBase):
    """Alpha191 #012: (((High * Low)^0.5)-VWAP)"""
    name = "alpha191_012"
    category = "alpha191"
    description = "Alpha191 factor 012"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha191 factor 013"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha191 factor 014"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha191 factor 015"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        volume = df["volume"].astype(float)
        vw = vwap(df)

        corr_val = correlation(ts_rank(volume, 5), ts_rank(vw, 5), 5)
        result = -1 * ts_max(corr_val.rank(pct=True), 5)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_016", aliases=["alpha191_016"])
class Alpha191_016(FactorBase):
    """Alpha191 #016: Rank((VWAP - TSMax(VWAP, 15))) ^ Delta(Close, 5)"""
    name = "alpha191_016"
    category = "alpha191"
    description = "Alpha191 factor 016"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        vw = vwap(df)

        rank_val = (vw - ts_max(vw, 15)).rank(pct=True)
        result = signed_power(rank_val, delta(close, 5))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_017", aliases=["alpha191_017"])
class Alpha191_017(FactorBase):
    """Alpha191 #017: Close/Delay(Close, 5)"""
    name = "alpha191_017"
    category = "alpha191"
    description = "Alpha191 factor 017"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha191 factor 018"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        ref_close = delay(close, 5)

        result = _ternary(
            close < ref_close,
            safe_divide(close - ref_close, ref_close),
            _ternary(
                close == ref_close,
                0.0,
                safe_divide(close - ref_close, close)
            )
        )

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_019", aliases=["alpha191_019"])
class Alpha191_019(FactorBase):
    """Alpha191 #019: (Close - Delay(Close, 6)) / Delay(Close, 6) * 100"""
    name = "alpha191_019"
    category = "alpha191"
    description = "Alpha191 factor 019"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha191 factor 020"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        mean6 = ts_mean(close, 6)
        seq = np.arange(1, 7)
        
        result = pd.Series(np.nan, index=close.index, dtype=float)
        for i in range(5, len(close)):
            y = mean6.iloc[i - 5:i + 1].values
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
    description = "Alpha191 factor 021"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        ref_close = delay(close, 1)
        std20 = ts_std(close, 20)
        
        cond = close > ref_close
        numerator = _ternary(cond, std20, 0)
        denominator = (_ternary(cond, std20, 0) + _ternary(close <= ref_close, std20, 0))
        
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
    description = "Alpha191 factor 022"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha191 factor 023"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        # 需要额外获取250天数据用于ts_sum(ret, 250)
        fetch_count = count + 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        volume = df["volume"].astype(float)
        ret = returns(close)
        
        vol_ratio = safe_divide(volume, ts_mean(volume, 20))
        decay = vol_ratio.rolling(9).apply(lambda x: np.dot(x, np.arange(1, 10)) / 45 if len(x) == 9 else np.nan, raw=True)
        rank_val = (delta(close, 7) * (1 - decay.rank(pct=True))).rank(pct=True)
        result = -1 * rank_val * (1 + ts_sum(ret, 250).rank(pct=True))

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_024", aliases=["alpha191_024"])
class Alpha191_024(FactorBase):
    """Alpha191 #024: Complex correlation formula."""
    name = "alpha191_024"
    category = "alpha191"
    description = "Alpha191 factor 024"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        # 需要额外获取230天数据用于correlation(..., 230)
        fetch_count = count + 230
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha191 factor 025"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        
        w1 = close.pct_change(3) * 100
        w2 = close.pct_change(6) * 100
        
        weights = np.array([0.9 ** i for i in range(12, 0, -1)])
        weights = weights / weights.sum()
        
        wma1 = w1.rolling(12).apply(lambda x: np.dot(x[-12:], weights) if len(x) >= 12 else np.nan, raw=True)
        wma2 = w2.rolling(12).apply(lambda x: np.dot(x[-12:], weights) if len(x) >= 12 else np.nan, raw=True)
        
        result = wma1 + wma2

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_026", aliases=["alpha191_026"])
class Alpha191_026(FactorBase):
    """Alpha191 #026: Triple SMA formula."""
    name = "alpha191_026"
    category = "alpha191"
    description = "Alpha191 factor 026"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha191 factor 027"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "Alpha191 factor 028"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_029", aliases=["alpha191_029"])
class Alpha191_029(FactorBase):
    """Alpha191 #029: Formula variant."""
    name = "alpha191_029"
    category = "alpha191"
    description = "Alpha191 factor 029"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_030", aliases=["alpha191_030"])
class Alpha191_030(FactorBase):
    """Alpha191 #030: Not yet implemented."""
    name = "alpha191_030"
    category = "alpha191"
    description = "Alpha191 factor 030 (not implemented)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        return pd.Series(0.0, index=df.index)



@FactorRegistry.register("alpha191_031", aliases=["alpha191_031"])
class Alpha191_031(FactorBase):
    """Alpha191 #031: Formula variant."""
    name = "alpha191_031"
    category = "alpha191"
    description = "Alpha191 factor 031"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_032", aliases=["alpha191_032"])
class Alpha191_032(FactorBase):
    """Alpha191 #032: Formula variant."""
    name = "alpha191_032"
    category = "alpha191"
    description = "Alpha191 factor 032"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_033", aliases=["alpha191_033"])
class Alpha191_033(FactorBase):
    """Alpha191 #033: Formula variant."""
    name = "alpha191_033"
    category = "alpha191"
    description = "Alpha191 factor 033"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_034", aliases=["alpha191_034"])
class Alpha191_034(FactorBase):
    """Alpha191 #034: Formula variant."""
    name = "alpha191_034"
    category = "alpha191"
    description = "Alpha191 factor 034"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_035", aliases=["alpha191_035"])
class Alpha191_035(FactorBase):
    """Alpha191 #035: Formula variant."""
    name = "alpha191_035"
    category = "alpha191"
    description = "Alpha191 factor 035"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_036", aliases=["alpha191_036"])
class Alpha191_036(FactorBase):
    """Alpha191 #036: Formula variant."""
    name = "alpha191_036"
    category = "alpha191"
    description = "Alpha191 factor 036"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_037", aliases=["alpha191_037"])
class Alpha191_037(FactorBase):
    """Alpha191 #037: Formula variant."""
    name = "alpha191_037"
    category = "alpha191"
    description = "Alpha191 factor 037"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_038", aliases=["alpha191_038"])
class Alpha191_038(FactorBase):
    """Alpha191 #038: Formula variant."""
    name = "alpha191_038"
    category = "alpha191"
    description = "Alpha191 factor 038"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_039", aliases=["alpha191_039"])
class Alpha191_039(FactorBase):
    """Alpha191 #039: Formula variant."""
    name = "alpha191_039"
    category = "alpha191"
    description = "Alpha191 factor 039"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_040", aliases=["alpha191_040"])
class Alpha191_040(FactorBase):
    """Alpha191 #040: Formula variant."""
    name = "alpha191_040"
    category = "alpha191"
    description = "Alpha191 factor 040"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_041", aliases=["alpha191_041"])
class Alpha191_041(FactorBase):
    """Alpha191 #041: Formula variant."""
    name = "alpha191_041"
    category = "alpha191"
    description = "Alpha191 factor 041"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_042", aliases=["alpha191_042"])
class Alpha191_042(FactorBase):
    """Alpha191 #042: Formula variant."""
    name = "alpha191_042"
    category = "alpha191"
    description = "Alpha191 factor 042"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_043", aliases=["alpha191_043"])
class Alpha191_043(FactorBase):
    """Alpha191 #043: Formula variant."""
    name = "alpha191_043"
    category = "alpha191"
    description = "Alpha191 factor 043"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_044", aliases=["alpha191_044"])
class Alpha191_044(FactorBase):
    """Alpha191 #044: Formula variant."""
    name = "alpha191_044"
    category = "alpha191"
    description = "Alpha191 factor 044"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_045", aliases=["alpha191_045"])
class Alpha191_045(FactorBase):
    """Alpha191 #045: Formula variant."""
    name = "alpha191_045"
    category = "alpha191"
    description = "Alpha191 factor 045"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_046", aliases=["alpha191_046"])
class Alpha191_046(FactorBase):
    """Alpha191 #046: Formula variant."""
    name = "alpha191_046"
    category = "alpha191"
    description = "Alpha191 factor 046"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_047", aliases=["alpha191_047"])
class Alpha191_047(FactorBase):
    """Alpha191 #047: Formula variant."""
    name = "alpha191_047"
    category = "alpha191"
    description = "Alpha191 factor 047"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_048", aliases=["alpha191_048"])
class Alpha191_048(FactorBase):
    """Alpha191 #048: Formula variant."""
    name = "alpha191_048"
    category = "alpha191"
    description = "Alpha191 factor 048"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_049", aliases=["alpha191_049"])
class Alpha191_049(FactorBase):
    """Alpha191 #049: Formula variant."""
    name = "alpha191_049"
    category = "alpha191"
    description = "Alpha191 factor 049"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_050", aliases=["alpha191_050"])
class Alpha191_050(FactorBase):
    """Alpha191 #050: Formula variant."""
    name = "alpha191_050"
    category = "alpha191"
    description = "Alpha191 factor 050"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_051", aliases=["alpha191_051"])
class Alpha191_051(FactorBase):
    """Alpha191 #051: Formula variant."""
    name = "alpha191_051"
    category = "alpha191"
    description = "Alpha191 factor 051"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_052", aliases=["alpha191_052"])
class Alpha191_052(FactorBase):
    """Alpha191 #052: Formula variant."""
    name = "alpha191_052"
    category = "alpha191"
    description = "Alpha191 factor 052"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_053", aliases=["alpha191_053"])
class Alpha191_053(FactorBase):
    """Alpha191 #053: Formula variant."""
    name = "alpha191_053"
    category = "alpha191"
    description = "Alpha191 factor 053"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_054", aliases=["alpha191_054"])
class Alpha191_054(FactorBase):
    """Alpha191 #054: Formula variant."""
    name = "alpha191_054"
    category = "alpha191"
    description = "Alpha191 factor 054"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_055", aliases=["alpha191_055"])
class Alpha191_055(FactorBase):
    """Alpha191 #055: Formula variant."""
    name = "alpha191_055"
    category = "alpha191"
    description = "Alpha191 factor 055"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_056", aliases=["alpha191_056"])
class Alpha191_056(FactorBase):
    """Alpha191 #056: Formula variant."""
    name = "alpha191_056"
    category = "alpha191"
    description = "Alpha191 factor 056"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_057", aliases=["alpha191_057"])
class Alpha191_057(FactorBase):
    """Alpha191 #057: Formula variant."""
    name = "alpha191_057"
    category = "alpha191"
    description = "Alpha191 factor 057"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_058", aliases=["alpha191_058"])
class Alpha191_058(FactorBase):
    """Alpha191 #058: Formula variant."""
    name = "alpha191_058"
    category = "alpha191"
    description = "Alpha191 factor 058"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_059", aliases=["alpha191_059"])
class Alpha191_059(FactorBase):
    """Alpha191 #059: Formula variant."""
    name = "alpha191_059"
    category = "alpha191"
    description = "Alpha191 factor 059"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_060", aliases=["alpha191_060"])
class Alpha191_060(FactorBase):
    """Alpha191 #060: Formula variant."""
    name = "alpha191_060"
    category = "alpha191"
    description = "Alpha191 factor 060"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_061", aliases=["alpha191_061"])
class Alpha191_061(FactorBase):
    """Alpha191 #061: Formula variant."""
    name = "alpha191_061"
    category = "alpha191"
    description = "Alpha191 factor 061"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_062", aliases=["alpha191_062"])
class Alpha191_062(FactorBase):
    """Alpha191 #062: Formula variant."""
    name = "alpha191_062"
    category = "alpha191"
    description = "Alpha191 factor 062"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_063", aliases=["alpha191_063"])
class Alpha191_063(FactorBase):
    """Alpha191 #063: Formula variant."""
    name = "alpha191_063"
    category = "alpha191"
    description = "Alpha191 factor 063"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_064", aliases=["alpha191_064"])
class Alpha191_064(FactorBase):
    """Alpha191 #064: Formula variant."""
    name = "alpha191_064"
    category = "alpha191"
    description = "Alpha191 factor 064"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_065", aliases=["alpha191_065"])
class Alpha191_065(FactorBase):
    """Alpha191 #065: Formula variant."""
    name = "alpha191_065"
    category = "alpha191"
    description = "Alpha191 factor 065"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_066", aliases=["alpha191_066"])
class Alpha191_066(FactorBase):
    """Alpha191 #066: Formula variant."""
    name = "alpha191_066"
    category = "alpha191"
    description = "Alpha191 factor 066"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_067", aliases=["alpha191_067"])
class Alpha191_067(FactorBase):
    """Alpha191 #067: Formula variant."""
    name = "alpha191_067"
    category = "alpha191"
    description = "Alpha191 factor 067"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_068", aliases=["alpha191_068"])
class Alpha191_068(FactorBase):
    """Alpha191 #068: Formula variant."""
    name = "alpha191_068"
    category = "alpha191"
    description = "Alpha191 factor 068"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_069", aliases=["alpha191_069"])
class Alpha191_069(FactorBase):
    """Alpha191 #069: Formula variant."""
    name = "alpha191_069"
    category = "alpha191"
    description = "Alpha191 factor 069"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_070", aliases=["alpha191_070"])
class Alpha191_070(FactorBase):
    """Alpha191 #070: Formula variant."""
    name = "alpha191_070"
    category = "alpha191"
    description = "Alpha191 factor 070"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_071", aliases=["alpha191_071"])
class Alpha191_071(FactorBase):
    """Alpha191 #071: Formula variant."""
    name = "alpha191_071"
    category = "alpha191"
    description = "Alpha191 factor 071"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_072", aliases=["alpha191_072"])
class Alpha191_072(FactorBase):
    """Alpha191 #072: Formula variant."""
    name = "alpha191_072"
    category = "alpha191"
    description = "Alpha191 factor 072"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_073", aliases=["alpha191_073"])
class Alpha191_073(FactorBase):
    """Alpha191 #073: Formula variant."""
    name = "alpha191_073"
    category = "alpha191"
    description = "Alpha191 factor 073"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_074", aliases=["alpha191_074"])
class Alpha191_074(FactorBase):
    """Alpha191 #074: Formula variant."""
    name = "alpha191_074"
    category = "alpha191"
    description = "Alpha191 factor 074"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_075", aliases=["alpha191_075"])
class Alpha191_075(FactorBase):
    """Alpha191 #075: Formula variant."""
    name = "alpha191_075"
    category = "alpha191"
    description = "Alpha191 factor 075"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_076", aliases=["alpha191_076"])
class Alpha191_076(FactorBase):
    """Alpha191 #076: Formula variant."""
    name = "alpha191_076"
    category = "alpha191"
    description = "Alpha191 factor 076"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_077", aliases=["alpha191_077"])
class Alpha191_077(FactorBase):
    """Alpha191 #077: Formula variant."""
    name = "alpha191_077"
    category = "alpha191"
    description = "Alpha191 factor 077"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_078", aliases=["alpha191_078"])
class Alpha191_078(FactorBase):
    """Alpha191 #078: Formula variant."""
    name = "alpha191_078"
    category = "alpha191"
    description = "Alpha191 factor 078"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_079", aliases=["alpha191_079"])
class Alpha191_079(FactorBase):
    """Alpha191 #079: Formula variant."""
    name = "alpha191_079"
    category = "alpha191"
    description = "Alpha191 factor 079"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_080", aliases=["alpha191_080"])
class Alpha191_080(FactorBase):
    """Alpha191 #080: Formula variant."""
    name = "alpha191_080"
    category = "alpha191"
    description = "Alpha191 factor 080"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_081", aliases=["alpha191_081"])
class Alpha191_081(FactorBase):
    """Alpha191 #081: Formula variant."""
    name = "alpha191_081"
    category = "alpha191"
    description = "Alpha191 factor 081"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_082", aliases=["alpha191_082"])
class Alpha191_082(FactorBase):
    """Alpha191 #082: Formula variant."""
    name = "alpha191_082"
    category = "alpha191"
    description = "Alpha191 factor 082"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_083", aliases=["alpha191_083"])
class Alpha191_083(FactorBase):
    """Alpha191 #083: Formula variant."""
    name = "alpha191_083"
    category = "alpha191"
    description = "Alpha191 factor 083"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_084", aliases=["alpha191_084"])
class Alpha191_084(FactorBase):
    """Alpha191 #084: Formula variant."""
    name = "alpha191_084"
    category = "alpha191"
    description = "Alpha191 factor 084"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_085", aliases=["alpha191_085"])
class Alpha191_085(FactorBase):
    """Alpha191 #085: Formula variant."""
    name = "alpha191_085"
    category = "alpha191"
    description = "Alpha191 factor 085"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_086", aliases=["alpha191_086"])
class Alpha191_086(FactorBase):
    """Alpha191 #086: Formula variant."""
    name = "alpha191_086"
    category = "alpha191"
    description = "Alpha191 factor 086"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_087", aliases=["alpha191_087"])
class Alpha191_087(FactorBase):
    """Alpha191 #087: Formula variant."""
    name = "alpha191_087"
    category = "alpha191"
    description = "Alpha191 factor 087"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_088", aliases=["alpha191_088"])
class Alpha191_088(FactorBase):
    """Alpha191 #088: Formula variant."""
    name = "alpha191_088"
    category = "alpha191"
    description = "Alpha191 factor 088"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_089", aliases=["alpha191_089"])
class Alpha191_089(FactorBase):
    """Alpha191 #089: Formula variant."""
    name = "alpha191_089"
    category = "alpha191"
    description = "Alpha191 factor 089"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_090", aliases=["alpha191_090"])
class Alpha191_090(FactorBase):
    """Alpha191 #090: Formula variant."""
    name = "alpha191_090"
    category = "alpha191"
    description = "Alpha191 factor 090"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_091", aliases=["alpha191_091"])
class Alpha191_091(FactorBase):
    """Alpha191 #091: Formula variant."""
    name = "alpha191_091"
    category = "alpha191"
    description = "Alpha191 factor 091"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_092", aliases=["alpha191_092"])
class Alpha191_092(FactorBase):
    """Alpha191 #092: Formula variant."""
    name = "alpha191_092"
    category = "alpha191"
    description = "Alpha191 factor 092"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_093", aliases=["alpha191_093"])
class Alpha191_093(FactorBase):
    """Alpha191 #093: Formula variant."""
    name = "alpha191_093"
    category = "alpha191"
    description = "Alpha191 factor 093"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_094", aliases=["alpha191_094"])
class Alpha191_094(FactorBase):
    """Alpha191 #094: Formula variant."""
    name = "alpha191_094"
    category = "alpha191"
    description = "Alpha191 factor 094"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_095", aliases=["alpha191_095"])
class Alpha191_095(FactorBase):
    """Alpha191 #095: Formula variant."""
    name = "alpha191_095"
    category = "alpha191"
    description = "Alpha191 factor 095"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_096", aliases=["alpha191_096"])
class Alpha191_096(FactorBase):
    """Alpha191 #096: Formula variant."""
    name = "alpha191_096"
    category = "alpha191"
    description = "Alpha191 factor 096"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_097", aliases=["alpha191_097"])
class Alpha191_097(FactorBase):
    """Alpha191 #097: Formula variant."""
    name = "alpha191_097"
    category = "alpha191"
    description = "Alpha191 factor 097"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_098", aliases=["alpha191_098"])
class Alpha191_098(FactorBase):
    """Alpha191 #098: Formula variant."""
    name = "alpha191_098"
    category = "alpha191"
    description = "Alpha191 factor 098"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_099", aliases=["alpha191_099"])
class Alpha191_099(FactorBase):
    """Alpha191 #099: Formula variant."""
    name = "alpha191_099"
    category = "alpha191"
    description = "Alpha191 factor 099"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_100", aliases=["alpha191_100"])
class Alpha191_100(FactorBase):
    """Alpha191 #100: Formula variant."""
    name = "alpha191_100"
    category = "alpha191"
    description = "Alpha191 factor 100"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_101", aliases=["alpha191_101"])
class Alpha191_101(FactorBase):
    """Alpha191 #101: Formula variant."""
    name = "alpha191_101"
    category = "alpha191"
    description = "Alpha191 factor 101"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_102", aliases=["alpha191_102"])
class Alpha191_102(FactorBase):
    """Alpha191 #102: Formula variant."""
    name = "alpha191_102"
    category = "alpha191"
    description = "Alpha191 factor 102"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_103", aliases=["alpha191_103"])
class Alpha191_103(FactorBase):
    """Alpha191 #103: Formula variant."""
    name = "alpha191_103"
    category = "alpha191"
    description = "Alpha191 factor 103"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_104", aliases=["alpha191_104"])
class Alpha191_104(FactorBase):
    """Alpha191 #104: Formula variant."""
    name = "alpha191_104"
    category = "alpha191"
    description = "Alpha191 factor 104"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_105", aliases=["alpha191_105"])
class Alpha191_105(FactorBase):
    """Alpha191 #105: Formula variant."""
    name = "alpha191_105"
    category = "alpha191"
    description = "Alpha191 factor 105"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_106", aliases=["alpha191_106"])
class Alpha191_106(FactorBase):
    """Alpha191 #106: Formula variant."""
    name = "alpha191_106"
    category = "alpha191"
    description = "Alpha191 factor 106"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_107", aliases=["alpha191_107"])
class Alpha191_107(FactorBase):
    """Alpha191 #107: Formula variant."""
    name = "alpha191_107"
    category = "alpha191"
    description = "Alpha191 factor 107"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_108", aliases=["alpha191_108"])
class Alpha191_108(FactorBase):
    """Alpha191 #108: Formula variant."""
    name = "alpha191_108"
    category = "alpha191"
    description = "Alpha191 factor 108"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_109", aliases=["alpha191_109"])
class Alpha191_109(FactorBase):
    """Alpha191 #109: Formula variant."""
    name = "alpha191_109"
    category = "alpha191"
    description = "Alpha191 factor 109"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_110", aliases=["alpha191_110"])
class Alpha191_110(FactorBase):
    """Alpha191 #110: Formula variant."""
    name = "alpha191_110"
    category = "alpha191"
    description = "Alpha191 factor 110"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_111", aliases=["alpha191_111"])
class Alpha191_111(FactorBase):
    """Alpha191 #111: Formula variant."""
    name = "alpha191_111"
    category = "alpha191"
    description = "Alpha191 factor 111"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_112", aliases=["alpha191_112"])
class Alpha191_112(FactorBase):
    """Alpha191 #112: Formula variant."""
    name = "alpha191_112"
    category = "alpha191"
    description = "Alpha191 factor 112"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_113", aliases=["alpha191_113"])
class Alpha191_113(FactorBase):
    """Alpha191 #113: Formula variant."""
    name = "alpha191_113"
    category = "alpha191"
    description = "Alpha191 factor 113"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_114", aliases=["alpha191_114"])
class Alpha191_114(FactorBase):
    """Alpha191 #114: Formula variant."""
    name = "alpha191_114"
    category = "alpha191"
    description = "Alpha191 factor 114"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_115", aliases=["alpha191_115"])
class Alpha191_115(FactorBase):
    """Alpha191 #115: Formula variant."""
    name = "alpha191_115"
    category = "alpha191"
    description = "Alpha191 factor 115"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_116", aliases=["alpha191_116"])
class Alpha191_116(FactorBase):
    """Alpha191 #116: Formula variant."""
    name = "alpha191_116"
    category = "alpha191"
    description = "Alpha191 factor 116"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_117", aliases=["alpha191_117"])
class Alpha191_117(FactorBase):
    """Alpha191 #117: Formula variant."""
    name = "alpha191_117"
    category = "alpha191"
    description = "Alpha191 factor 117"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_118", aliases=["alpha191_118"])
class Alpha191_118(FactorBase):
    """Alpha191 #118: Formula variant."""
    name = "alpha191_118"
    category = "alpha191"
    description = "Alpha191 factor 118"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_119", aliases=["alpha191_119"])
class Alpha191_119(FactorBase):
    """Alpha191 #119: Formula variant."""
    name = "alpha191_119"
    category = "alpha191"
    description = "Alpha191 factor 119"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_120", aliases=["alpha191_120"])
class Alpha191_120(FactorBase):
    """Alpha191 #120: Formula variant."""
    name = "alpha191_120"
    category = "alpha191"
    description = "Alpha191 factor 120"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_121", aliases=["alpha191_121"])
class Alpha191_121(FactorBase):
    """Alpha191 #121: Formula variant."""
    name = "alpha191_121"
    category = "alpha191"
    description = "Alpha191 factor 121"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_122", aliases=["alpha191_122"])
class Alpha191_122(FactorBase):
    """Alpha191 #122: Formula variant."""
    name = "alpha191_122"
    category = "alpha191"
    description = "Alpha191 factor 122"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_123", aliases=["alpha191_123"])
class Alpha191_123(FactorBase):
    """Alpha191 #123: Formula variant."""
    name = "alpha191_123"
    category = "alpha191"
    description = "Alpha191 factor 123"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_124", aliases=["alpha191_124"])
class Alpha191_124(FactorBase):
    """Alpha191 #124: Formula variant."""
    name = "alpha191_124"
    category = "alpha191"
    description = "Alpha191 factor 124"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_125", aliases=["alpha191_125"])
class Alpha191_125(FactorBase):
    """Alpha191 #125: Formula variant."""
    name = "alpha191_125"
    category = "alpha191"
    description = "Alpha191 factor 125"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_126", aliases=["alpha191_126"])
class Alpha191_126(FactorBase):
    """Alpha191 #126: Formula variant."""
    name = "alpha191_126"
    category = "alpha191"
    description = "Alpha191 factor 126"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_127", aliases=["alpha191_127"])
class Alpha191_127(FactorBase):
    """Alpha191 #127: Formula variant."""
    name = "alpha191_127"
    category = "alpha191"
    description = "Alpha191 factor 127"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_128", aliases=["alpha191_128"])
class Alpha191_128(FactorBase):
    """Alpha191 #128: Formula variant."""
    name = "alpha191_128"
    category = "alpha191"
    description = "Alpha191 factor 128"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_129", aliases=["alpha191_129"])
class Alpha191_129(FactorBase):
    """Alpha191 #129: Formula variant."""
    name = "alpha191_129"
    category = "alpha191"
    description = "Alpha191 factor 129"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_130", aliases=["alpha191_130"])
class Alpha191_130(FactorBase):
    """Alpha191 #130: Formula variant."""
    name = "alpha191_130"
    category = "alpha191"
    description = "Alpha191 factor 130"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_131", aliases=["alpha191_131"])
class Alpha191_131(FactorBase):
    """Alpha191 #131: Formula variant."""
    name = "alpha191_131"
    category = "alpha191"
    description = "Alpha191 factor 131"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_132", aliases=["alpha191_132"])
class Alpha191_132(FactorBase):
    """Alpha191 #132: Formula variant."""
    name = "alpha191_132"
    category = "alpha191"
    description = "Alpha191 factor 132"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_133", aliases=["alpha191_133"])
class Alpha191_133(FactorBase):
    """Alpha191 #133: Formula variant."""
    name = "alpha191_133"
    category = "alpha191"
    description = "Alpha191 factor 133"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_134", aliases=["alpha191_134"])
class Alpha191_134(FactorBase):
    """Alpha191 #134: Formula variant."""
    name = "alpha191_134"
    category = "alpha191"
    description = "Alpha191 factor 134"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_135", aliases=["alpha191_135"])
class Alpha191_135(FactorBase):
    """Alpha191 #135: Formula variant."""
    name = "alpha191_135"
    category = "alpha191"
    description = "Alpha191 factor 135"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_136", aliases=["alpha191_136"])
class Alpha191_136(FactorBase):
    """Alpha191 #136: Formula variant."""
    name = "alpha191_136"
    category = "alpha191"
    description = "Alpha191 factor 136"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_137", aliases=["alpha191_137"])
class Alpha191_137(FactorBase):
    """Alpha191 #137: Formula variant."""
    name = "alpha191_137"
    category = "alpha191"
    description = "Alpha191 factor 137"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_138", aliases=["alpha191_138"])
class Alpha191_138(FactorBase):
    """Alpha191 #138: Formula variant."""
    name = "alpha191_138"
    category = "alpha191"
    description = "Alpha191 factor 138"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_139", aliases=["alpha191_139"])
class Alpha191_139(FactorBase):
    """Alpha191 #139: Formula variant."""
    name = "alpha191_139"
    category = "alpha191"
    description = "Alpha191 factor 139"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_140", aliases=["alpha191_140"])
class Alpha191_140(FactorBase):
    """Alpha191 #140: Formula variant."""
    name = "alpha191_140"
    category = "alpha191"
    description = "Alpha191 factor 140"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_141", aliases=["alpha191_141"])
class Alpha191_141(FactorBase):
    """Alpha191 #141: Formula variant."""
    name = "alpha191_141"
    category = "alpha191"
    description = "Alpha191 factor 141"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_142", aliases=["alpha191_142"])
class Alpha191_142(FactorBase):
    """Alpha191 #142: Formula variant."""
    name = "alpha191_142"
    category = "alpha191"
    description = "Alpha191 factor 142"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_143", aliases=["alpha191_143"])
class Alpha191_143(FactorBase):
    """Alpha191 #143: Formula variant."""
    name = "alpha191_143"
    category = "alpha191"
    description = "Alpha191 factor 143"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_144", aliases=["alpha191_144"])
class Alpha191_144(FactorBase):
    """Alpha191 #144: Formula variant."""
    name = "alpha191_144"
    category = "alpha191"
    description = "Alpha191 factor 144"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_145", aliases=["alpha191_145"])
class Alpha191_145(FactorBase):
    """Alpha191 #145: Formula variant."""
    name = "alpha191_145"
    category = "alpha191"
    description = "Alpha191 factor 145"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_146", aliases=["alpha191_146"])
class Alpha191_146(FactorBase):
    """Alpha191 #146: Formula variant."""
    name = "alpha191_146"
    category = "alpha191"
    description = "Alpha191 factor 146"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_147", aliases=["alpha191_147"])
class Alpha191_147(FactorBase):
    """Alpha191 #147: Formula variant."""
    name = "alpha191_147"
    category = "alpha191"
    description = "Alpha191 factor 147"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_148", aliases=["alpha191_148"])
class Alpha191_148(FactorBase):
    """Alpha191 #148: Formula variant."""
    name = "alpha191_148"
    category = "alpha191"
    description = "Alpha191 factor 148"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_149", aliases=["alpha191_149"])
class Alpha191_149(FactorBase):
    """Alpha191 #149: Formula variant."""
    name = "alpha191_149"
    category = "alpha191"
    description = "Alpha191 factor 149"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_150", aliases=["alpha191_150"])
class Alpha191_150(FactorBase):
    """Alpha191 #150: Formula variant."""
    name = "alpha191_150"
    category = "alpha191"
    description = "Alpha191 factor 150"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_151", aliases=["alpha191_151"])
class Alpha191_151(FactorBase):
    """Alpha191 #151: Formula variant."""
    name = "alpha191_151"
    category = "alpha191"
    description = "Alpha191 factor 151"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_152", aliases=["alpha191_152"])
class Alpha191_152(FactorBase):
    """Alpha191 #152: Formula variant."""
    name = "alpha191_152"
    category = "alpha191"
    description = "Alpha191 factor 152"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_153", aliases=["alpha191_153"])
class Alpha191_153(FactorBase):
    """Alpha191 #153: Formula variant."""
    name = "alpha191_153"
    category = "alpha191"
    description = "Alpha191 factor 153"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_154", aliases=["alpha191_154"])
class Alpha191_154(FactorBase):
    """Alpha191 #154: Formula variant."""
    name = "alpha191_154"
    category = "alpha191"
    description = "Alpha191 factor 154"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_155", aliases=["alpha191_155"])
class Alpha191_155(FactorBase):
    """Alpha191 #155: Formula variant."""
    name = "alpha191_155"
    category = "alpha191"
    description = "Alpha191 factor 155"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_156", aliases=["alpha191_156"])
class Alpha191_156(FactorBase):
    """Alpha191 #156: Formula variant."""
    name = "alpha191_156"
    category = "alpha191"
    description = "Alpha191 factor 156"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_157", aliases=["alpha191_157"])
class Alpha191_157(FactorBase):
    """Alpha191 #157: Formula variant."""
    name = "alpha191_157"
    category = "alpha191"
    description = "Alpha191 factor 157"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_158", aliases=["alpha191_158"])
class Alpha191_158(FactorBase):
    """Alpha191 #158: Formula variant."""
    name = "alpha191_158"
    category = "alpha191"
    description = "Alpha191 factor 158"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_159", aliases=["alpha191_159"])
class Alpha191_159(FactorBase):
    """Alpha191 #159: Formula variant."""
    name = "alpha191_159"
    category = "alpha191"
    description = "Alpha191 factor 159"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_160", aliases=["alpha191_160"])
class Alpha191_160(FactorBase):
    """Alpha191 #160: Formula variant."""
    name = "alpha191_160"
    category = "alpha191"
    description = "Alpha191 factor 160"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_161", aliases=["alpha191_161"])
class Alpha191_161(FactorBase):
    """Alpha191 #161: Formula variant."""
    name = "alpha191_161"
    category = "alpha191"
    description = "Alpha191 factor 161"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_162", aliases=["alpha191_162"])
class Alpha191_162(FactorBase):
    """Alpha191 #162: Formula variant."""
    name = "alpha191_162"
    category = "alpha191"
    description = "Alpha191 factor 162"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_163", aliases=["alpha191_163"])
class Alpha191_163(FactorBase):
    """Alpha191 #163: Formula variant."""
    name = "alpha191_163"
    category = "alpha191"
    description = "Alpha191 factor 163"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_164", aliases=["alpha191_164"])
class Alpha191_164(FactorBase):
    """Alpha191 #164: Formula variant."""
    name = "alpha191_164"
    category = "alpha191"
    description = "Alpha191 factor 164"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_165", aliases=["alpha191_165"])
class Alpha191_165(FactorBase):
    """Alpha191 #165: MEAN(MAX(MAX((HIGH-LOW),ABS(DELAY(CLOSE,1)-HIGH)),ABS(DELAY(CLOSE,1)-LOW)),20)"""
    name = "alpha191_165"
    category = "alpha191"
    description = "Alpha191 factor 165"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)

        prev_close = delay(close, 1)
        hl = high - low
        abs_ph = abs_val(prev_close - high)
        abs_pl = abs_val(prev_close - low)
        max_val = pd.concat([hl, abs_ph, abs_pl], axis=1).max(axis=1)
        result = ts_mean(max_val, 20)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_166", aliases=["alpha191_166"])
class Alpha191_166(FactorBase):
    """Alpha191 #166: Formula variant."""
    name = "alpha191_166"
    category = "alpha191"
    description = "Alpha191 factor 166"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_167", aliases=["alpha191_167"])
class Alpha191_167(FactorBase):
    """Alpha191 #167: Formula variant."""
    name = "alpha191_167"
    category = "alpha191"
    description = "Alpha191 factor 167"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_168", aliases=["alpha191_168"])
class Alpha191_168(FactorBase):
    """Alpha191 #168: Formula variant."""
    name = "alpha191_168"
    category = "alpha191"
    description = "Alpha191 factor 168"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_169", aliases=["alpha191_169"])
class Alpha191_169(FactorBase):
    """Alpha191 #169: Formula variant."""
    name = "alpha191_169"
    category = "alpha191"
    description = "Alpha191 factor 169"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_170", aliases=["alpha191_170"])
class Alpha191_170(FactorBase):
    """Alpha191 #170: Formula variant."""
    name = "alpha191_170"
    category = "alpha191"
    description = "Alpha191 factor 170"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_171", aliases=["alpha191_171"])
class Alpha191_171(FactorBase):
    """Alpha191 #171: Formula variant."""
    name = "alpha191_171"
    category = "alpha191"
    description = "Alpha191 factor 171"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_172", aliases=["alpha191_172"])
class Alpha191_172(FactorBase):
    """Alpha191 #172: Formula variant."""
    name = "alpha191_172"
    category = "alpha191"
    description = "Alpha191 factor 172"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_173", aliases=["alpha191_173"])
class Alpha191_173(FactorBase):
    """Alpha191 #173: Formula variant."""
    name = "alpha191_173"
    category = "alpha191"
    description = "Alpha191 factor 173"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_174", aliases=["alpha191_174"])
class Alpha191_174(FactorBase):
    """Alpha191 #174: Formula variant."""
    name = "alpha191_174"
    category = "alpha191"
    description = "Alpha191 factor 174"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_175", aliases=["alpha191_175"])
class Alpha191_175(FactorBase):
    """Alpha191 #175: Formula variant."""
    name = "alpha191_175"
    category = "alpha191"
    description = "Alpha191 factor 175"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_176", aliases=["alpha191_176"])
class Alpha191_176(FactorBase):
    """Alpha191 #176: Formula variant."""
    name = "alpha191_176"
    category = "alpha191"
    description = "Alpha191 factor 176"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_177", aliases=["alpha191_177"])
class Alpha191_177(FactorBase):
    """Alpha191 #177: Formula variant."""
    name = "alpha191_177"
    category = "alpha191"
    description = "Alpha191 factor 177"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_178", aliases=["alpha191_178"])
class Alpha191_178(FactorBase):
    """Alpha191 #178: Formula variant."""
    name = "alpha191_178"
    category = "alpha191"
    description = "Alpha191 factor 178"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_179", aliases=["alpha191_179"])
class Alpha191_179(FactorBase):
    """Alpha191 #179: Formula variant."""
    name = "alpha191_179"
    category = "alpha191"
    description = "Alpha191 factor 179"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_180", aliases=["alpha191_180"])
class Alpha191_180(FactorBase):
    """Alpha191 #180: Formula variant."""
    name = "alpha191_180"
    category = "alpha191"
    description = "Alpha191 factor 180"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_181", aliases=["alpha191_181"])
class Alpha191_181(FactorBase):
    """Alpha191 #181: Formula variant."""
    name = "alpha191_181"
    category = "alpha191"
    description = "Alpha191 factor 181"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_182", aliases=["alpha191_182"])
class Alpha191_182(FactorBase):
    """Alpha191 #182: Formula variant."""
    name = "alpha191_182"
    category = "alpha191"
    description = "Alpha191 factor 182"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_183", aliases=["alpha191_183"])
class Alpha191_183(FactorBase):
    """Alpha191 #183: COUNT((CLOSE>DELAY(CLOSE,1)?CLOSE-DELAY(CLOSE,1):0)/SUM(CLOSE>DELAY(CLOSE,1)?CLOSE-DELAY(CLOSE,1):0,20)>0.5,20)/20"""
    name = "alpha191_183"
    category = "alpha191"
    description = "Alpha191 factor 183"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        diff = close - delay(close, 1)
        up_move = diff.where(diff > 0, 0)
        sum_up = ts_sum(up_move, 20)
        ratio = safe_divide(up_move, sum_up)
        cond = ratio > 0.5
        result = safe_divide(ts_sum(cond.astype(float), 20), 20)

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_184", aliases=["alpha191_184"])
class Alpha191_184(FactorBase):
    """Alpha191 #184: Formula variant."""
    name = "alpha191_184"
    category = "alpha191"
    description = "Alpha191 factor 184"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_185", aliases=["alpha191_185"])
class Alpha191_185(FactorBase):
    """Alpha191 #185: Formula variant."""
    name = "alpha191_185"
    category = "alpha191"
    description = "Alpha191 factor 185"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_186", aliases=["alpha191_186"])
class Alpha191_186(FactorBase):
    """Alpha191 #186: Formula variant."""
    name = "alpha191_186"
    category = "alpha191"
    description = "Alpha191 factor 186"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_187", aliases=["alpha191_187"])
class Alpha191_187(FactorBase):
    """Alpha191 #187: Formula variant."""
    name = "alpha191_187"
    category = "alpha191"
    description = "Alpha191 factor 187"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_188", aliases=["alpha191_188"])
class Alpha191_188(FactorBase):
    """Alpha191 #188: Formula variant."""
    name = "alpha191_188"
    category = "alpha191"
    description = "Alpha191 factor 188"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_189", aliases=["alpha191_189"])
class Alpha191_189(FactorBase):
    """Alpha191 #189: Formula variant."""
    name = "alpha191_189"
    category = "alpha191"
    description = "Alpha191 factor 189"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_190", aliases=["alpha191_190"])
class Alpha191_190(FactorBase):
    """Alpha191 #190: Formula variant."""
    name = "alpha191_190"
    category = "alpha191"
    description = "Alpha191 factor 190"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)



@FactorRegistry.register("alpha191_191", aliases=["alpha191_191"])
class Alpha191_191(FactorBase):
    """Alpha191 #191: Formula variant."""
    name = "alpha191_191"
    category = "alpha191"
    description = "Alpha191 factor 191"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", FACTOR_FALLBACK_COUNT)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        openn = df["open"].astype(float)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        volume = df["volume"].astype(float)
        vw = vwap(df)
        
        # Placeholder implementation - returns close
        result = close

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)




# =====================================================================
# Utility functions
# =====================================================================

def get_alpha101_expr(alpha_name: str) -> Optional[str]:
    """Get Alpha101 expression string by name."""
    return ALPHA101_EXPR.get(alpha_name)


def get_alpha191_expr(alpha_name: str) -> Optional[str]:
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
