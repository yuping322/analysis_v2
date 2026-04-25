"""
动量因子扩展

基于日K线OHLCV数据计算的动量类因子，category="momentum"
"""
from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry


def _fetch_ohlcv(self, symbol, end_date, kwargs):
    """Fetch OHLCV data respecting kwargs count with warmup buffer."""
    count = kwargs.get("count")
    fetch_count = max(count + 50, 250) if count else 300
    return self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq"), count


def _trim_result(result, count):
    """Trim result to requested count."""
    if count is not None and count > 0:
        return result.tail(count)
    return result


def _safe_ema(series, span):
    """Compute EMA with span."""
    return series.ewm(span=span, adjust=False).mean()


def _safe_divide(numerator, denominator, default=np.nan):
    """Safe division avoiding divide by zero."""
    result = numerator / denominator.replace(0, np.nan)
    result = result.replace([np.inf, -np.inf], default)
    return result


# =============================================================================
# Aroon指标
# =============================================================================

@FactorRegistry.register("aroon_up_25", aliases=["AROON_UP_25", "aroon_up_25"])
class AroonUp25Factor(FactorBase):
    name = "aroon_up_25"
    category = "momentum"
    description = "Aroon指标上轨，N=25"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 25
        rolling_high = df['high'].rolling(window=window)
        result = (window - rolling_high.apply(lambda x: (window - 1) - np.argmax(x), raw=True)) / window * 100
        return _trim_result(result, count)


@FactorRegistry.register("aroon_down_25", aliases=["AROON_DOWN_25", "aroon_down_25"])
class AroonDown25Factor(FactorBase):
    name = "aroon_down_25"
    category = "momentum"
    description = "Aroon指标下轨，N=25"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 25
        rolling_low = df['low'].rolling(window=window)
        result = (window - rolling_low.apply(lambda x: (window - 1) - np.argmin(x), raw=True)) / window * 100
        return _trim_result(result, count)


# =============================================================================
# BBI动量
# =============================================================================

@FactorRegistry.register("bbic", aliases=["BBIC", "bbic"])
class BBICFactor(FactorBase):
    name = "bbic"
    category = "momentum"
    description = "BBI动量 = BBI(3,6,12,24) / 收盘价"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ma3 = df['close'].rolling(window=3).mean()
        ma6 = df['close'].rolling(window=6).mean()
        ma12 = df['close'].rolling(window=12).mean()
        ma24 = df['close'].rolling(window=24).mean()
        bbi = (ma3 + ma6 + ma12 + ma24) / 4
        result = _safe_divide(bbi, df['close'])
        return _trim_result(result, count)


# =============================================================================
# 力道指标
# =============================================================================

@FactorRegistry.register("bear_power", aliases=["BEAR_POWER"])
class BearPowerFactor(FactorBase):
    name = "bear_power"
    category = "momentum"
    description = "空头力道 = (最低价 - EMA(close, 13)) / close"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ema13 = _safe_ema(df['close'], 13)
        result = (df['low'] - ema13) / df['close']
        return _trim_result(result, count)


@FactorRegistry.register("bull_power", aliases=["BULL_POWER"])
class BullPowerFactor(FactorBase):
    name = "bull_power"
    category = "momentum"
    description = "多头力道 = (最高价 - EMA(close, 13)) / close"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ema13 = _safe_ema(df['close'], 13)
        result = (df['high'] - ema13) / df['close']
        return _trim_result(result, count)


# =============================================================================
# BIAS乖离率
# =============================================================================

@FactorRegistry.register("bias_5", aliases=["BIAS5"])
class BIAS5Factor(FactorBase):
    name = "bias_5"
    category = "momentum"
    description = "5日乖离率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ma5 = df['close'].rolling(window=5).mean()
        result = (df['close'] - ma5) / ma5 * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_10", aliases=["BIAS10"])
class BIAS10Factor(FactorBase):
    name = "bias_10"
    category = "momentum"
    description = "10日乖离率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ma10 = df['close'].rolling(window=10).mean()
        result = (df['close'] - ma10) / ma10 * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_20", aliases=["BIAS20"])
class BIAS20Factor(FactorBase):
    name = "bias_20"
    category = "momentum"
    description = "20日乖离率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ma20 = df['close'].rolling(window=20).mean()
        result = (df['close'] - ma20) / ma20 * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_60", aliases=["BIAS60"])
class BIAS60Factor(FactorBase):
    name = "bias_60"
    category = "momentum"
    description = "60日乖离率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ma60 = df['close'].rolling(window=60).mean()
        result = (df['close'] - ma60) / ma60 * 100
        return _trim_result(result, count)


# =============================================================================
# CCI顺势指标
# =============================================================================

def _cci(high, low, close, window):
    """CCI = (TYP - MA(TYP, N)) / (0.015 * AVEDEV(TYP, N))"""
    tp = (high + low + close) / 3
    tp_mean = tp.rolling(window=window).mean()
    tp_mad = tp.rolling(window=window).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    tp_mad_safe = tp_mad.replace(0, np.nan)
    return (tp - tp_mean) / (0.015 * tp_mad_safe)


@FactorRegistry.register("cci_10", aliases=["CCI10"])
class CCI10Factor(FactorBase):
    name = "cci_10"
    category = "momentum"
    description = "10日顺势指标"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = _cci(df['high'], df['low'], df['close'], 10)
        return _trim_result(result, count)


@FactorRegistry.register("cci_15", aliases=["CCI15"])
class CCI15Factor(FactorBase):
    name = "cci_15"
    category = "momentum"
    description = "15日顺势指标"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = _cci(df['high'], df['low'], df['close'], 15)
        return _trim_result(result, count)


@FactorRegistry.register("cci_20", aliases=["CCI20"])
class CCI20Factor(FactorBase):
    name = "cci_20"
    category = "momentum"
    description = "20日顺势指标"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = _cci(df['high'], df['low'], df['close'], 20)
        return _trim_result(result, count)


@FactorRegistry.register("cci_88", aliases=["CCI88"])
class CCI88Factor(FactorBase):
    name = "cci_88"
    category = "momentum"
    description = "88日顺势指标"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = _cci(df['high'], df['low'], df['close'], 88)
        return _trim_result(result, count)


# =============================================================================
# CR指标
# =============================================================================

@FactorRegistry.register("cr_20", aliases=["CR20"])
class CR20Factor(FactorBase):
    name = "cr_20"
    category = "momentum"
    description = "CR指标，N=20"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 20
        prev_mid = (df['high'] + df['low']).shift(1) / 2
        rise = np.maximum(df['high'] - prev_mid, 0)
        fall = np.maximum(prev_mid - df['low'], 0)
        result = rise.rolling(window=window).sum() / fall.rolling(window=window).sum() * 100
        return _trim_result(result, count)


# =============================================================================
# 价格位置
# =============================================================================

@FactorRegistry.register("fifty_two_week_close_rank", aliases=["FIFTY_TWO_WEEK_CLOSE_RANK"])
class FiftyTwoWeekCloseRankFactor(FactorBase):
    name = "fifty_two_week_close_rank"
    category = "momentum"
    description = "当前价格处于过去1年股价的位置（百分位）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)

        def _percentile_rank(x):
            if len(x) < 2:
                return np.nan
            current = x[-1]
            past = x[:-1]
            return (past <= current).sum() / len(past) * 100

        result = df['close'].rolling(window=250).apply(_percentile_rank, raw=True)
        return _trim_result(result, count)


# =============================================================================
# 梅斯线
# =============================================================================

@FactorRegistry.register("mass", aliases=["MASS"])
class MASSFactor(FactorBase):
    name = "mass"
    category = "momentum"
    description = "梅斯线 = MASS(N1=9, N2=25, M=6)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        n1, n2, m = 9, 25, 6
        ema1 = _safe_ema(df['high'] - df['low'], n1)
        ema2 = _safe_ema(ema1, n2)
        ratio = _safe_divide(ema1, ema2)
        result = ratio.rolling(window=m).sum()
        return _trim_result(result, count)


# =============================================================================
# 线性回归系数
# =============================================================================

def _plrc(close_series, window):
    """(close / mean(close)) = beta * t + alpha, 计算beta"""
    def _slope(x):
        if len(x) < 2:
            return np.nan
        y = x / np.mean(x)
        t = np.arange(len(y))
        coeffs = np.polyfit(t, y, 1)
        return coeffs[0]
    return close_series.rolling(window=window).apply(_slope, raw=True)


@FactorRegistry.register("plrc_6", aliases=["PLRC6"])
class PLRC6Factor(FactorBase):
    name = "plrc_6"
    category = "momentum"
    description = "6日收盘价格与日期线性回归系数"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = _plrc(df['close'], 6)
        return _trim_result(result, count)


@FactorRegistry.register("plrc_12", aliases=["PLRC12"])
class PLRC12Factor(FactorBase):
    name = "plrc_12"
    category = "momentum"
    description = "12日收盘价格与日期线性回归系数"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = _plrc(df['close'], 12)
        return _trim_result(result, count)


@FactorRegistry.register("plrc_24", aliases=["PLRC24"])
class PLRC24Factor(FactorBase):
    name = "plrc_24"
    category = "momentum"
    description = "24日收盘价格与日期线性回归系数"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = _plrc(df['close'], 24)
        return _trim_result(result, count)


# =============================================================================
# 价格相对均值
# =============================================================================

@FactorRegistry.register("price_1m", aliases=["PRICE_1M"])
class Price1mFactor(FactorBase):
    name = "price_1m"
    category = "momentum"
    description = "当前股价除以过去一个月股价均值再减1"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ma21 = df['close'].rolling(window=21).mean()
        result = _safe_divide(df['close'], ma21) - 1
        return _trim_result(result, count)


@FactorRegistry.register("price_3m", aliases=["PRICE_3M"])
class Price3mFactor(FactorBase):
    name = "price_3m"
    category = "momentum"
    description = "当前股价除以过去三个月股价均值再减1"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ma61 = df['close'].rolling(window=61).mean()
        result = _safe_divide(df['close'], ma61) - 1
        return _trim_result(result, count)


@FactorRegistry.register("price_1y", aliases=["PRICE_1Y"])
class Price1yFactor(FactorBase):
    name = "price_1y"
    category = "momentum"
    description = "当前股价除以过去一年股价均值再减1"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ma250 = df['close'].rolling(window=250).mean()
        result = _safe_divide(df['close'], ma250) - 1
        return _trim_result(result, count)


# =============================================================================
# 排名
# =============================================================================

@FactorRegistry.register("rank_1m", aliases=["RANK_1M", "Rank1M"])
class Rank1mFactor(FactorBase):
    name = "rank_1m"
    category = "momentum"
    description = "1减去过去一个月收益率排名与股票总数的比值（单股票滚动百分位近似）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 20
        returns = df['close'].pct_change()

        def _rank_percentile(x):
            if len(x) < 2:
                return np.nan
            current = x[-1]
            rank = (x <= current).sum()
            return 1 - rank / len(x)

        result = returns.rolling(window=window).apply(_rank_percentile, raw=True)
        return _trim_result(result, count)


# =============================================================================
# ROC变动速率
# =============================================================================

@FactorRegistry.register("roc_6", aliases=["ROC6"])
class ROC6Factor(FactorBase):
    name = "roc_6"
    category = "momentum"
    description = "6日变动速率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = (df['close'] - df['close'].shift(6)) / df['close'].shift(6) * 100
        return _trim_result(result, count)


@FactorRegistry.register("roc_12", aliases=["ROC12"])
class ROC12Factor(FactorBase):
    name = "roc_12"
    category = "momentum"
    description = "12日变动速率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = (df['close'] - df['close'].shift(12)) / df['close'].shift(12) * 100
        return _trim_result(result, count)


@FactorRegistry.register("roc_20", aliases=["ROC20"])
class ROC20Factor(FactorBase):
    name = "roc_20"
    category = "momentum"
    description = "20日变动速率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = (df['close'] - df['close'].shift(20)) / df['close'].shift(20) * 100
        return _trim_result(result, count)


@FactorRegistry.register("roc_60", aliases=["ROC60"])
class ROC60Factor(FactorBase):
    name = "roc_60"
    category = "momentum"
    description = "60日变动速率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = (df['close'] - df['close'].shift(60)) / df['close'].shift(60) * 100
        return _trim_result(result, count)


@FactorRegistry.register("roc_120", aliases=["ROC120"])
class ROC120Factor(FactorBase):
    name = "roc_120"
    category = "momentum"
    description = "120日变动速率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = (df['close'] - df['close'].shift(120)) / df['close'].shift(120) * 100
        return _trim_result(result, count)


# =============================================================================
# 价量趋势
# =============================================================================

@FactorRegistry.register("single_day_vpt", aliases=["VPT"])
class SingleDayVPTFactor(FactorBase):
    name = "single_day_vpt"
    category = "momentum"
    description = "单日价量趋势 = (今日收盘价 - 昨日收盘价) / 昨日收盘价 * 当日成交量"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = df['close'].pct_change() * df['volume']
        return _trim_result(result, count)


@FactorRegistry.register("single_day_vpt_6", aliases=["VPT6"])
class SingleDayVPT6Factor(FactorBase):
    name = "single_day_vpt_6"
    category = "momentum"
    description = "单日价量趋势6日均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        vpt = df['close'].pct_change() * df['volume']
        result = vpt.rolling(window=6).mean()
        return _trim_result(result, count)


@FactorRegistry.register("single_day_vpt_12", aliases=["VPT12"])
class SingleDayVPT12Factor(FactorBase):
    name = "single_day_vpt_12"
    category = "momentum"
    description = "单日价量趋势12均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        vpt = df['close'].pct_change() * df['volume']
        result = vpt.rolling(window=12).mean()
        return _trim_result(result, count)


# =============================================================================
# TRIX终极指标
# =============================================================================

@FactorRegistry.register("trix_5", aliases=["TRIX5"])
class TRIX5Factor(FactorBase):
    name = "trix_5"
    category = "momentum"
    description = "5日终极指标TRIX"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        tr1 = _safe_ema(df['close'], 5)
        tr2 = _safe_ema(tr1, 5)
        tr3 = _safe_ema(tr2, 5)
        result = (tr3 - tr3.shift(1)) / tr3.shift(1) * 100
        return _trim_result(result, count)


@FactorRegistry.register("trix_10", aliases=["TRIX10"])
class TRIX10Factor(FactorBase):
    name = "trix_10"
    category = "momentum"
    description = "10日终极指标TRIX"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        tr1 = _safe_ema(df['close'], 10)
        tr2 = _safe_ema(tr1, 10)
        tr3 = _safe_ema(tr2, 10)
        result = (tr3 - tr3.shift(1)) / tr3.shift(1) * 100
        return _trim_result(result, count)


# =============================================================================
# 量价
# =============================================================================

@FactorRegistry.register("volume_1m", aliases=["VOLUME_1M"])
class Volume1mFactor(FactorBase):
    name = "volume_1m"
    category = "momentum"
    description = "当前交易量相比过去1个月日均交易量与过去20日日均收益率乘积"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        vol_ma = df['volume'].rolling(window=20).mean()
        ret_ma = df['close'].pct_change().rolling(window=20).mean()
        result = _safe_divide(df['volume'], vol_ma) * ret_ma
        return _trim_result(result, count)


__all__ = [
    "AroonUp25Factor",
    "AroonDown25Factor",
    "BBICFactor",
    "BearPowerFactor",
    "BullPowerFactor",
    "BIAS5Factor",
    "BIAS10Factor",
    "BIAS20Factor",
    "BIAS60Factor",
    "CCI10Factor",
    "CCI15Factor",
    "CCI20Factor",
    "CCI88Factor",
    "CR20Factor",
    "FiftyTwoWeekCloseRankFactor",
    "MASSFactor",
    "PLRC6Factor",
    "PLRC12Factor",
    "PLRC24Factor",
    "Price1mFactor",
    "Price3mFactor",
    "Price1yFactor",
    "Rank1mFactor",
    "ROC6Factor",
    "ROC12Factor",
    "ROC20Factor",
    "ROC60Factor",
    "ROC120Factor",
    "SingleDayVPTFactor",
    "SingleDayVPT6Factor",
    "SingleDayVPT12Factor",
    "TRIX5Factor",
    "TRIX10Factor",
    "Volume1mFactor",
]
