"""
技术因子

基于 core.indicators 实现的技术因子
"""
from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import trim_result as _trim_result
from ..indicators import (
    ma, ema, macd, rsi, kdj, boll, atr, obv,
    bias, roc, momentum, adx, dmi, mfi
)


def _plrc_slope(close_series, window):
    """Normalized linear regression slope: (close / mean(close)) = beta * t + alpha"""
    def _slope(x):
        if len(x) < 2:
            return np.nan
        y = x / np.mean(x)
        t = np.arange(len(y))
        coeffs = np.polyfit(t, y, 1)
        return coeffs[0]
    return close_series.rolling(window=window).apply(_slope, raw=True)


@FactorRegistry.register("ma_5", aliases=["MA5", "ma5"])
class MA5Factor(FactorBase):
    name = "ma_5"
    category = "technical"
    description = "5日移动平均线"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['close'], 5)
        return _trim_result(result, count)


@FactorRegistry.register("ma_10", aliases=["MA10", "ma10"])
class MA10Factor(FactorBase):
    name = "ma_10"
    category = "technical"
    description = "10日移动平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['close'], 10)
        return _trim_result(result, count)


@FactorRegistry.register("ma_20", aliases=["MA20", "ma20"])
class MA20Factor(FactorBase):
    name = "ma_20"
    category = "technical"
    description = "20日移动平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['close'], 20)
        return _trim_result(result, count)


@FactorRegistry.register("ema_12", aliases=["EMA12", "ema12"])
class EMA12Factor(FactorBase):
    name = "ema_12"
    category = "technical"
    description = "12日指数移动平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = ema(df['close'], 12)
        return _trim_result(result, count)


@FactorRegistry.register("ema_26", aliases=["EMA26", "ema26"])
class EMA26Factor(FactorBase):
    name = "ema_26"
    category = "technical"
    description = "26日指数移动平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = ema(df['close'], 26)
        return _trim_result(result, count)


@FactorRegistry.register("macd", aliases=["MACD"])
class MACDFactor(FactorBase):
    name = "macd"
    category = "technical"
    description = "MACD指标"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.DataFrame:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.DataFrame()

        dif, dea, hist = macd(df['close'])
        result = pd.DataFrame({
            'macd_dif': dif,
            'macd_dea': dea,
            'macd_hist': hist
        })
        return _trim_result(result, count)


@FactorRegistry.register("rsi_6", aliases=["RSI6", "rsi6"])
class RSI6Factor(FactorBase):
    name = "rsi_6"
    category = "technical"
    description = "6日RSI"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = rsi(df['close'], 6)
        return _trim_result(result, count)


@FactorRegistry.register("rsi_14", aliases=["RSI14", "rsi14"])
class RSI14Factor(FactorBase):
    name = "rsi_14"
    category = "technical"
    description = "14日RSI"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = rsi(df['close'], 14)
        return _trim_result(result, count)


@FactorRegistry.register("kdj", aliases=["KDJ"])
class KDJFactor(FactorBase):
    name = "kdj"
    category = "technical"
    description = "KDJ指标"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.DataFrame:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.DataFrame()

        k, d, j = kdj(df['high'], df['low'], df['close'])
        result = pd.DataFrame({
            'kdj_k': k,
            'kdj_d': d,
            'kdj_j': j
        })
        return _trim_result(result, count)


@FactorRegistry.register("boll", aliases=["BOLL"])
class BollFactor(FactorBase):
    name = "boll"
    category = "technical"
    description = "布林带"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.DataFrame:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.DataFrame()

        upper, mid, lower = boll(df['close'])
        result = pd.DataFrame({
            'boll_upper': upper,
            'boll_mid': mid,
            'boll_lower': lower
        })
        return _trim_result(result, count)


@FactorRegistry.register("atr_14", aliases=["ATR14", "atr14"])
class ATR14Factor(FactorBase):
    name = "atr_14"
    category = "technical"
    description = "14日平均真实波幅"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = atr(df['high'], df['low'], df['close'], 14)
        return _trim_result(result, count)


@FactorRegistry.register("aroon_down", aliases=["AROON_DOWN", "aroon_down"])
class AroonDownFactor(FactorBase):
    name = "aroon_down"
    category = "technical"
    description = "阿隆下降指标"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 25
        rolling_low = df['low'].rolling(window=window)
        result = (window - rolling_low.apply(lambda x: (window - 1) - np.argmin(x), raw=True)) / window * 100
        return _trim_result(result, count)


def _cci(high, low, close, window):
    tp = (high + low + close) / 3
    tp_mean = tp.rolling(window=window).mean()
    tp_mad = tp.rolling(window=window).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
    return (tp - tp_mean) / (0.015 * tp_mad.replace(0, np.nan))


@FactorRegistry.register("mac_60", aliases=["MAC60", "mac60"])
class MAC60Factor(FactorBase):
    name = "mac_60"
    category = "technical"
    description = "60日长周期均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['close'], 60)
        return _trim_result(result, count)


@FactorRegistry.register("mac_120", aliases=["MAC120", "mac120"])
class MAC120Factor(FactorBase):
    name = "mac_120"
    category = "technical"
    description = "120日长周期均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['close'], 120)
        return _trim_result(result, count)


@FactorRegistry.register("average_share_turnover_annual", aliases=["AVERAGE_SHARE_TURNOVER_ANNUAL"])
class AverageShareTurnoverAnnualFactor(FactorBase):
    name = "average_share_turnover_annual"
    category = "technical"
    description = "年均换手率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        if 'turnover_rate' not in df.columns:
            return pd.Series(dtype=float)
        result = df['turnover_rate'].rolling(window=240).mean()
        return _trim_result(result, count)


@FactorRegistry.register("share_turnover_monthly", aliases=["SHARE_TURNOVER_MONTHLY"])
class ShareTurnoverMonthlyFactor(FactorBase):
    name = "share_turnover_monthly"
    category = "technical"
    description = "月均换手率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        if 'turnover_rate' not in df.columns:
            return pd.Series(dtype=float)
        result = df['turnover_rate'].rolling(window=20).mean()
        return _trim_result(result, count)


@FactorRegistry.register("boll_up", aliases=["BOLL_UP"])
class BollUpFactor(FactorBase):
    name = "boll_up"
    category = "technical"
    description = "布林带上轨"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        upper, mid, lower = boll(df['close'])
        return _trim_result(upper, count)


@FactorRegistry.register("boll_down", aliases=["BOLL_DOWN"])
class BollDownFactor(FactorBase):
    name = "boll_down"
    category = "technical"
    description = "布林带下轨"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        upper, mid, lower = boll(df['close'])
        return _trim_result(lower, count)


@FactorRegistry.register("atr_6", aliases=["ATR6", "atr6"])
class ATR6Factor(FactorBase):
    name = "atr_6"
    category = "technical"
    description = "6日ATR"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = atr(df['high'], df['low'], df['close'], 6)
        return _trim_result(result, count)


@FactorRegistry.register("boll_width", aliases=["BOLL_WIDTH"])
class BollWidthFactor(FactorBase):
    name = "boll_width"
    category = "technical"
    description = "布林带宽度"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        upper, mid, lower = boll(df['close'])
        mid_safe = mid.replace(0, np.nan)
        result = (upper - lower) / mid_safe
        return _trim_result(result, count)


@FactorRegistry.register("vol_ratio", aliases=["VOL_RATIO"])
class VolRatioFactor(FactorBase):
    name = "vol_ratio"
    category = "technical"
    description = "成交量比率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 5
        vol_ma = df['volume'].rolling(window=window).mean()
        result = df['volume'] / vol_ma
        return _trim_result(result, count)


@FactorRegistry.register("vwap", aliases=["VWAP"])
class VWAPFactor(FactorBase):
    name = "vwap"
    category = "technical"
    description = "成交量加权平均价"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 20
        cv = df['close'] * df['volume']
        vol_sum = df['volume'].rolling(window=window).sum()
        vol_sum = vol_sum.replace(0, np.nan)
        result = cv.rolling(window=window).sum() / vol_sum
        return _trim_result(result, count)


@FactorRegistry.register("amount_ratio", aliases=["AMOUNT_RATIO"])
class AmountRatioFactor(FactorBase):
    name = "amount_ratio"
    category = "technical"
    description = "成交额比率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        if 'turnover_rate' not in df.columns:
            return pd.Series(dtype=float)
        window = 5
        tr_ma = df['turnover_rate'].rolling(window=window).mean()
        result = df['turnover_rate'] / tr_ma
        return _trim_result(result, count)


# =============================================================================
# ROC变动速率（统一使用 indicators.roc）
# =============================================================================

@FactorRegistry.register("roc_6", aliases=["ROC6"])
class ROC6Factor(FactorBase):
    name = "roc_6"
    category = "technical"
    description = "6日变动速率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df['close'], 6)
        return _trim_result(result, count)


@FactorRegistry.register("roc_10", aliases=["ROC_10"])
class ROC10Factor(FactorBase):
    name = "roc_10"
    category = "technical"
    description = "10日变动速率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df['close'], 10)
        return _trim_result(result, count)


@FactorRegistry.register("roc_12", aliases=["ROC12"])
class ROC12Factor(FactorBase):
    name = "roc_12"
    category = "technical"
    description = "12日变动速率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df['close'], 12)
        return _trim_result(result, count)


@FactorRegistry.register("roc_20", aliases=["ROC20"])
class ROC20Factor(FactorBase):
    name = "roc_20"
    category = "technical"
    description = "20日变动速率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df['close'], 20)
        return _trim_result(result, count)


@FactorRegistry.register("roc_60", aliases=["ROC60"])
class ROC60Factor(FactorBase):
    name = "roc_60"
    category = "technical"
    description = "60日变动速率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df['close'], 60)
        return _trim_result(result, count)


@FactorRegistry.register("roc_120", aliases=["ROC120"])
class ROC120Factor(FactorBase):
    name = "roc_120"
    category = "technical"
    description = "120日变动速率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = self._fetch_ohlcv(symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df['close'], 120)
        return _trim_result(result, count)
