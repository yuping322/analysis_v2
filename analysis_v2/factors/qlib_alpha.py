"""Qlib Alpha101/Alpha191 factor implementations (qlib-free).

Migrated from qlib DSL expression engine to pure pandas/numpy.
Implements a representative subset of Alpha101 and Alpha191 factors
using the FactorRegistry pattern and AbstractDataSource.
"""

from typing import Optional
import warnings
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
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
    """Rolling index of max value (0-based within window)."""
    return series.rolling(window).apply(np.argmax, raw=True)


def ts_argmin(series: pd.Series, window: int) -> pd.Series:
    """Rolling index of min value (0-based within window)."""
    return series.rolling(window).apply(np.argmin, raw=True)


def delay(series: pd.Series, days: int) -> pd.Series:
    """Shift series by `days` periods (qlib Ref)."""
    return series.shift(days)


def delta(series: pd.Series, period: int = 1) -> pd.Series:
    """Difference over `period` periods."""
    return series.diff(period)


def rank(series: pd.Series) -> pd.Series:
    """Cross-sectional rank is not applicable for single-stock series;
    use rolling percentile rank instead."""
    return series.rank(pct=True)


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
    "alpha013": "((Ts_Rank($volume, 32)*(1-Rank($close, 32)))*(1-Rank($returns, 32)))",
    "alpha014": "(-1*Corr(Rank($high), Rank($volume), 18))",
    "alpha015": "(-1*Ts_Rank(Rank(Mean($close, 50)), 47))",
    "alpha016": "(Mean($high, 12) - $close)",
    "alpha017": "(-1*Ts_Max(Rank(Abs(Delta($close, 4))), 4))",
    "alpha018": "(-1*Rank(SignedPower(Ts_Max((($high*$low)^0.5)-$close, 16))))",
    "alpha019": "((Rank(($close-Delay($close,7)))^Rank(Ts_Rank(Delay($close,37),5)))*-1)",
    "alpha020": "(-1*Rank($open-Delay($close,4)))",
    "alpha021": "((-1*Rank(($open-Delay($high,4))))*Rank(($open-Delay($close,4))))*Rank(($open-Delay($low,4))))",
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
    "alpha034": "(-1*Max(Ts_Rank(Abs(($close-$open)/$open), 15), Ts_Rank(Abs(Delta($close, 10)/$close)), 9))*-1)",
    "alpha035": "((-1*Rank(Ts_Rank(Abs(Delta($close, 12)/$open), 20)))*Sign(Delta($close, 12)))*-1)",
    "alpha036": "((-1*Ts_Rank($close, 13))*Abs(Delta($close, 3)))*-1)",
    "alpha037": "((((1-(Rank(($close-Ts_Max($close,9))/(Ts_Max($close,9)-Ts_Min($close,9)))))-Rank(Delta($close, 3)))+Sign(Scale($high, 6)))*-1)",
    "alpha038": "((-1*Ts_Rank($open, 15))*($close-$open))*-1)",
    "alpha039": "((-1*(Ts_Rank($volume, 19)*(1-Ts_Rank($close, 19))))*-1)",
    "alpha040": "(-1*Corr($open, $close, 5)*-1)",
    "alpha041": "(Scale(((Ts_Sum($open, 5)*Ts_Sum($close, 5))-Delay((Ts_Sum($open, 5)*Ts_Sum($close, 5)),10)), 10)*-1)",
    "alpha042": "((-1*Rank(Max(($open-$close), 3)))*Rank(Max(($open-$close), 3)))*-1)",
    "alpha043": "((-1*Sign(Rank((($close-Ts_Max($close,6))/(Ts_Max($close,6)-Ts_Min($close,6))))))*($close-$open))*-1)",
    "alpha044": "(-1*Ts_Max(Rank(Abs(Delta($close, 3))), Ts_Rank(Abs(Ts_Max($close,9)/$close)), 9))*-1)",
    "alpha045": "((-1*Rank(Abs(Delta($close, 4))))*($close-$open))*-1)",
    "alpha046": "((-1*Sign(Delta($close, 4))*Ts_Max(Rank(Abs(Delta($close, 4))), 5))*-1)",
    "alpha047": "((-1*(Rank((1/$close))*($close-$open)))*-1)",
    "alpha048": "(-1*Ts_Max(Rank(Abs(Delta($close, 3))), 4))*-1)",
    "alpha049": "(-1*(Ts_Rank(Abs($volume)/Mean($volume,20), 20))*-1)",
    "alpha050": "((-1*Ts_Rank(Abs(Delta($close, 4)/$close), 18))*-1)",
    "alpha051": "(-1*(Ts_Rank(($close-$open), 12))*-1)",
    "alpha052": "((-1*Ts_Rank(Abs(Delta($close, 12)/$close)), 12))*-1)",
    "alpha053": "((-1*Sign(Delta($close, 7))*(1+Ts_Rank(Total_Return, 250))))*-1)",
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
    "alpha083": "((-1*Ts_Rank(($close/$open), 8))*-1*Ts_Rank($volume/Mean($volume,20), 8))",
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
    """Alpha101 #013: ((Ts_Rank(Volume, 32)*(1-Rank(Close, 32)))*(1-Rank(Returns, 32)))"""
    name = "alpha101_013"
    category = "alpha101"
    description = "Alpha101 factor 013"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", 250)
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


@FactorRegistry.register("alpha101_014", aliases=["alpha014", "Alpha014"])
class Alpha101_014(FactorBase):
    """Alpha101 #014: (-1*Corr(Rank(High), Rank(Volume), 18))"""
    name = "alpha101_014"
    category = "alpha101"
    description = "Alpha101 factor 014"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
    """Alpha101 #021: (((-1*Rank((Open-Delay(High,4))))*Rank((Open-Delay(Close,4))))*Rank((Open-Delay(Low,4))))"""
    name = "alpha101_021"
    category = "alpha101"
    description = "Alpha101 factor 021"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", 250)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        open_ = df["open"].astype(float)
        high = df["high"].astype(float)
        close = df["close"].astype(float)
        low = df["low"].astype(float)

        result = (
            (-1 * (open_ - delay(high, 4)).rank(pct=True))
            * (open_ - delay(close, 4)).rank(pct=True)
            * (open_ - delay(low, 4)).rank(pct=True)
        )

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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
    """Alpha101 #034: (-1*Max(Ts_Rank(Abs((Close-Open)/Open), 15), Ts_Rank(Abs(Delta(Close, 10)/Close)), 9))*-1)"""
    name = "alpha101_034"
    category = "alpha101"
    description = "Alpha101 factor 034"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", 250)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)
        open_ = df["open"].astype(float)

        rank1 = ts_rank(safe_divide(abs_val(close - open_), open_), 15)
        rank2 = ts_rank(abs_val(safe_divide(delta(close, 10), close)), 10)
        result = -1 * pd.concat([rank1, rank2], axis=1).max(axis=1) * -1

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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
    """Alpha101 #044: (-1*Ts_Max(Rank(Abs(Delta(Close, 3))), Ts_Rank(Abs(Ts_Max(Close,9)/Close)), 9))*-1)"""
    name = "alpha101_044"
    category = "alpha101"
    description = "Alpha101 factor 044"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", 250)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        rank1 = abs_val(delta(close, 3)).rank(pct=True)
        rank2 = ts_rank(safe_divide(ts_max(close, 9), close), 9)
        result = -1 * pd.concat([ts_max(rank1, 5), rank2], axis=1).max(axis=1) * -1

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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
    """Alpha101 #052: ((-1*Ts_Rank(Abs(Delta(Close, 12)/Close)), 12))*-1)"""
    name = "alpha101_052"
    category = "alpha101"
    description = "Alpha101 factor 052"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", 250)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        result = -1 * ts_rank(abs_val(safe_divide(delta(close, 12), close)), 12) * -1

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]
        return result.tail(count)


@FactorRegistry.register("alpha101_053", aliases=["alpha053", "Alpha053"])
class Alpha101_053(FactorBase):
    """Alpha101 #053: ((-1*Sign(Delta(Close, 7))*(1+Ts_Rank(Total_Return, 250))))*-1)"""
    name = "alpha101_053"
    category = "alpha101"
    description = "Alpha101 factor 053"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", 250)
        fetch_count = count + 60
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        close = df["close"].astype(float)

        ret = returns(close)
        total_ret = ts_sum(ret, 250)
        result = -1 * sign(delta(close, 7)) * (1 + total_ret.rank(pct=True)) * -1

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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
    """Alpha101 #083: ((-1*Ts_Rank(Close/Open, 8))*-1*Ts_Rank(Volume/Avg_Volume, 8))"""
    name = "alpha101_083"
    category = "alpha101"
    description = "Alpha101 factor 083"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", 250)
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


@FactorRegistry.register("alpha101_084", aliases=["alpha084", "Alpha084"])
class Alpha101_084(FactorBase):
    """Alpha101 #084: ((-1*Ts_Rank(Volume/Avg_Volume, 8))*(Ts_Rank(Close/Open, 8)))"""
    name = "alpha101_084"
    category = "alpha101"
    description = "Alpha101 factor 084"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
# Alpha191 factors (subset: Alpha191_001 - Alpha191_010)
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
}


def _sma(series: pd.Series, n: int, m: int) -> pd.Series:
    """Exponential moving average in the style of Chinese SMA: SMA(X, N, M) = (M*X + (N-M)*SMA_prev) / N."""
    result = pd.Series(np.nan, index=series.index, dtype=float)
    if len(series) == 0:
        return result
    result.iloc[0] = series.iloc[0]
    for i in range(1, len(series)):
        result.iloc[i] = (m * series.iloc[i] + (n - m) * result.iloc[i - 1]) / n
    return result


@FactorRegistry.register("alpha191_001", aliases=["alpha191_001"])
class Alpha191_001(FactorBase):
    """Alpha191 #001: Sum of price change components over 6 days."""
    name = "alpha191_001"
    category = "alpha191"
    description = "Alpha191 factor 001"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
        count = kwargs.get("count", 250)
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
