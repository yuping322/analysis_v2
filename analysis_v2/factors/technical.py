"""
技术因子

基于 core.indicators 实现的技术因子
"""
from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..indicators import (
    ma, ema, macd, rsi, kdj, boll, atr, obv,
    bias, roc, momentum, adx, dmi, mfi
)


def _fetch_ohlcv(self, symbol, end_date, kwargs):
    """Fetch OHLCV data respecting kwargs count with warmup buffer."""
    count = kwargs.get("count")
    fetch_count = max(count + 50, 100) if count else 100
    return self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq"), count


def _trim_result(result, count):
    """Trim result to requested count."""
    if count is not None and count > 0:
        return result.tail(count)
    return result


@FactorRegistry.register("ma_5", aliases=["MA5", "ma5"])
class MA5Factor(FactorBase):
    name = "ma_5"
    category = "technical"
    description = "5日移动平均线"
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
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
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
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
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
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
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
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
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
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
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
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
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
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
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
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
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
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
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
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
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = atr(df['high'], df['low'], df['close'], 14)
        return _trim_result(result, count)


@FactorRegistry.register("bias_6", aliases=["BIAS6", "bias6"])
class BIAS6Factor(FactorBase):
    name = "bias_6"
    category = "technical"
    description = "6日乖离率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = bias(df['close'], 6)
        return _trim_result(result, count)


@FactorRegistry.register("bias_12", aliases=["BIAS12", "bias12"])
class BIAS12Factor(FactorBase):
    name = "bias_12"
    category = "technical"
    description = "12日乖离率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = bias(df['close'], 12)
        return _trim_result(result, count)


@FactorRegistry.register("bias_24", aliases=["BIAS24", "bias24"])
class BIAS24Factor(FactorBase):
    name = "bias_24"
    category = "technical"
    description = "24日乖离率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = bias(df['close'], 24)
        return _trim_result(result, count)


@FactorRegistry.register("roc_12", aliases=["ROC12", "roc12"])
class ROC12Factor(FactorBase):
    name = "roc_12"
    category = "technical"
    description = "12日变动率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df['close'], 12)
        return _trim_result(result, count)


@FactorRegistry.register("momentum_10", aliases=["MOM10", "mom10"])
class Momentum10Factor(FactorBase):
    name = "momentum_10"
    category = "technical"
    description = "10日动量"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = momentum(df['close'], 10)
        return _trim_result(result, count)


@FactorRegistry.register("obv", aliases=["OBV"])
class OBVFactor(FactorBase):
    name = "obv"
    category = "technical"
    description = "能量潮指标"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = obv(df['close'], df['volume'])
        return _trim_result(result, count)


@FactorRegistry.register("volatility_20", aliases=["VOL20", "vol20"])
class Volatility20Factor(FactorBase):
    name = "volatility_20"
    category = "technical"
    description = "20日历史波动率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)

        returns = df['close'].pct_change()
        vol = returns.rolling(window=20).std() * np.sqrt(252)
        return _trim_result(vol, count)


@FactorRegistry.register("volatility_60", aliases=["VOL60", "vol60"])
class Volatility60Factor(FactorBase):
    name = "volatility_60"
    category = "technical"
    description = "60日历史波动率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)

        returns = df['close'].pct_change()
        vol = returns.rolling(window=60).std() * np.sqrt(252)
        return _trim_result(vol, count)


@FactorRegistry.register("volatility_120", aliases=["VOL120", "vol120"])
class Volatility120Factor(FactorBase):
    name = "volatility_120"
    category = "technical"
    description = "120日历史波动率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)

        returns = df['close'].pct_change()
        vol = returns.rolling(window=120).std() * np.sqrt(252)
        return _trim_result(vol, count)


@FactorRegistry.register("volatility_250", aliases=["VOL250", "vol250"])
class Volatility250Factor(FactorBase):
    name = "volatility_250"
    category = "technical"
    description = "250日历史波动率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)

        returns = df['close'].pct_change()
        vol = returns.rolling(window=250).std() * np.sqrt(252)
        return _trim_result(vol, count)


@FactorRegistry.register("adx_14", aliases=["ADX14", "adx14"])
class ADX14Factor(FactorBase):
    name = "adx_14"
    category = "technical"
    description = "14日平均趋向指标"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.DataFrame:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.DataFrame()

        adx_val, plus_di, minus_di = adx(df['high'], df['low'], df['close'], 14)
        result = pd.DataFrame({
            'adx': adx_val,
            'plus_di': plus_di,
            'minus_di': minus_di
        })
        return _trim_result(result, count)


@FactorRegistry.register("mfi_14", aliases=["MFI14", "mfi14"])
class MFI14Factor(FactorBase):
    name = "mfi_14"
    category = "technical"
    description = "14日资金流量指标"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = mfi(df['high'], df['low'], df['close'], df['volume'], 14)
        return _trim_result(result, count)


@FactorRegistry.register("bias_5", aliases=["BIAS5", "bias5"])
class BIAS5Factor(FactorBase):
    name = "bias_5"
    category = "technical"
    description = "5日乖离率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ma5 = ma(df['close'], 5)
        result = (df['close'] - ma5) / ma5 * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_10", aliases=["BIAS10", "bias10"])
class BIAS10Factor(FactorBase):
    name = "bias_10"
    category = "technical"
    description = "10日乖离率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ma10 = ma(df['close'], 10)
        result = (df['close'] - ma10) / ma10 * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_20", aliases=["BIAS20", "bias20"])
class BIAS20Factor(FactorBase):
    name = "bias_20"
    category = "technical"
    description = "20日乖离率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ma20 = ma(df['close'], 20)
        result = (df['close'] - ma20) / ma20 * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_60", aliases=["BIAS60", "bias60"])
class BIAS60Factor(FactorBase):
    name = "bias_60"
    category = "technical"
    description = "60日乖离率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ma60 = ma(df['close'], 60)
        result = (df['close'] - ma60) / ma60 * 100
        return _trim_result(result, count)


@FactorRegistry.register("roc_6", aliases=["ROC6", "roc6"])
class ROC6Factor(FactorBase):
    name = "roc_6"
    category = "technical"
    description = "6日变动率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = (df['close'] - df['close'].shift(6)) / df['close'].shift(6) * 100
        return _trim_result(result, count)


@FactorRegistry.register("roc_20", aliases=["ROC20", "roc20"])
class ROC20Factor(FactorBase):
    name = "roc_20"
    category = "technical"
    description = "20日变动率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = (df['close'] - df['close'].shift(20)) / df['close'].shift(20) * 100
        return _trim_result(result, count)


@FactorRegistry.register("roc_60", aliases=["ROC60", "roc60"])
class ROC60Factor(FactorBase):
    name = "roc_60"
    category = "technical"
    description = "60日变动率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = (df['close'] - df['close'].shift(60)) / df['close'].shift(60) * 100
        return _trim_result(result, count)


@FactorRegistry.register("roc_120", aliases=["ROC120", "roc120"])
class ROC120Factor(FactorBase):
    name = "roc_120"
    category = "technical"
    description = "120日变动率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = (df['close'] - df['close'].shift(120)) / df['close'].shift(120) * 100
        return _trim_result(result, count)


@FactorRegistry.register("emac_10", aliases=["EMAC10", "emac10"])
class EMAC10Factor(FactorBase):
    name = "emac_10"
    category = "technical"
    description = "10日指数平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = ema(df['close'], 10)
        return _trim_result(result, count)


@FactorRegistry.register("emac_20", aliases=["EMAC20", "emac20"])
class EMAC20Factor(FactorBase):
    name = "emac_20"
    category = "technical"
    description = "20日指数平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = ema(df['close'], 20)
        return _trim_result(result, count)


@FactorRegistry.register("emac_60", aliases=["EMAC60", "emac60"])
class EMAC60Factor(FactorBase):
    name = "emac_60"
    category = "technical"
    description = "60日指数平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = ema(df['close'], 60)
        return _trim_result(result, count)


@FactorRegistry.register("plrc_6", aliases=["PLRC6", "plrc6"])
class PLRC6Factor(FactorBase):
    name = "plrc_6"
    category = "technical"
    description = "6日价格线性回归归一化斜率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        def _slope(series):
            clean = series.dropna()
            if len(clean) < 2:
                return np.nan
            x = np.arange(len(clean))
            try:
                coeffs = np.polyfit(x, clean.values, 1)
                mean_val = np.mean(clean.values)
                if abs(mean_val) < 1e-12:
                    return np.nan
                return coeffs[0] / mean_val
            except Exception:
                return np.nan
        result = df['close'].rolling(window=6).apply(_slope, raw=False)
        return _trim_result(result, count)


@FactorRegistry.register("plrc_12", aliases=["PLRC12", "plrc12"])
class PLRC12Factor(FactorBase):
    name = "plrc_12"
    category = "technical"
    description = "12日价格线性回归归一化斜率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        def _slope(series):
            clean = series.dropna()
            if len(clean) < 2:
                return np.nan
            x = np.arange(len(clean))
            try:
                coeffs = np.polyfit(x, clean.values, 1)
                mean_val = np.mean(clean.values)
                if abs(mean_val) < 1e-12:
                    return np.nan
                return coeffs[0] / mean_val
            except Exception:
                return np.nan
        result = df['close'].rolling(window=12).apply(_slope, raw=False)
        return _trim_result(result, count)


@FactorRegistry.register("plrc_24", aliases=["PLRC24", "plrc24"])
class PLRC24Factor(FactorBase):
    name = "plrc_24"
    category = "technical"
    description = "24日价格线性回归归一化斜率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        def _slope(series):
            clean = series.dropna()
            if len(clean) < 2:
                return np.nan
            x = np.arange(len(clean))
            try:
                coeffs = np.polyfit(x, clean.values, 1)
                mean_val = np.mean(clean.values)
                if abs(mean_val) < 1e-12:
                    return np.nan
                return coeffs[0] / mean_val
            except Exception:
                return np.nan
        result = df['close'].rolling(window=24).apply(_slope, raw=False)
        return _trim_result(result, count)


@FactorRegistry.register("aroon_up", aliases=["AROON_UP", "aroon_up"])
class AroonUpFactor(FactorBase):
    name = "aroon_up"
    category = "technical"
    description = "阿隆上升指标"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 25
        rolling_high = df['high'].rolling(window=window)
        result = (window - rolling_high.apply(lambda x: x[::-1].argmax(), raw=False)) / window * 100
        return _trim_result(result, count)


@FactorRegistry.register("aroon_down", aliases=["AROON_DOWN", "aroon_down"])
class AroonDownFactor(FactorBase):
    name = "aroon_down"
    category = "technical"
    description = "阿隆下降指标"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 25
        rolling_low = df['low'].rolling(window=window)
        result = (window - rolling_low.apply(lambda x: x[::-1].argmin(), raw=False)) / window * 100
        return _trim_result(result, count)


@FactorRegistry.register("price_1m", aliases=["PRICE_1M", "price_1m"])
class Price1mFactor(FactorBase):
    name = "price_1m"
    category = "technical"
    description = "价格相对1月均线位置"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ma21 = ma(df['close'], 21)
        result = df['close'] / ma21 - 1
        return _trim_result(result, count)


@FactorRegistry.register("price_3m", aliases=["PRICE_3M", "price_3m"])
class Price3mFactor(FactorBase):
    name = "price_3m"
    category = "technical"
    description = "价格相对3月均线位置"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ma61 = ma(df['close'], 61)
        result = df['close'] / ma61 - 1
        return _trim_result(result, count)


@FactorRegistry.register("price_1y", aliases=["PRICE_1Y", "price_1y"])
class Price1yFactor(FactorBase):
    name = "price_1y"
    category = "technical"
    description = "价格相对1年均线位置"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ma250 = ma(df['close'], 250)
        result = df['close'] / ma250 - 1
        return _trim_result(result, count)


@FactorRegistry.register("fifty_two_week_close_rank", aliases=["FIFTY_TWO_WEEK_CLOSE_RANK"])
class FiftyTwoWeekCloseRankFactor(FactorBase):
    name = "fifty_two_week_close_rank"
    category = "technical"
    description = "52周排名"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        def _percentile_rank(x):
            if len(x) < 2:
                return np.nan
            current = x.iloc[-1]
            past = x.iloc[:-1]
            return (past <= current).sum() / len(past) * 100

        result = df['close'].rolling(window=250).apply(_percentile_rank, raw=False)
        return _trim_result(result, count)


@FactorRegistry.register("bull_power", aliases=["BULL_POWER", "bull_power"])
class BullPowerFactor(FactorBase):
    name = "bull_power"
    category = "technical"
    description = "牛熊力量-牛"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ema13 = ema(df['close'], 13)
        result = (df['high'] - ema13) / df['close']
        return _trim_result(result, count)


@FactorRegistry.register("bear_power", aliases=["BEAR_POWER", "bear_power"])
class BearPowerFactor(FactorBase):
    name = "bear_power"
    category = "technical"
    description = "牛熊力量-熊"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ema13 = ema(df['close'], 13)
        result = (df['low'] - ema13) / df['close']
        return _trim_result(result, count)


@FactorRegistry.register("bbic", aliases=["BBIC", "bbic"])
class BBICFactor(FactorBase):
    name = "bbic"
    category = "technical"
    description = "均线比率指标"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ma3 = ma(df['close'], 3)
        ma6 = ma(df['close'], 6)
        ma12 = ma(df['close'], 12)
        ma24 = ma(df['close'], 24)
        result = (ma3 + ma6 + ma12 + ma24) / 4 / df['close']
        return _trim_result(result, count)


def _cci(high, low, close, window):
    tp = (high + low + close) / 3
    tp_mean = tp.rolling(window=window).mean()
    tp_mad = tp.rolling(window=window).apply(lambda x: np.abs(x - x.mean()).mean(), raw=False)
    return (tp - tp_mean) / (0.015 * tp_mad)


@FactorRegistry.register("cci_10", aliases=["CCI10", "cci10"])
class CCI10Factor(FactorBase):
    name = "cci_10"
    category = "technical"
    description = "10日CCI"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = _cci(df['high'], df['low'], df['close'], 10)
        return _trim_result(result, count)


@FactorRegistry.register("cci_15", aliases=["CCI15", "cci15"])
class CCI15Factor(FactorBase):
    name = "cci_15"
    category = "technical"
    description = "15日CCI"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = _cci(df['high'], df['low'], df['close'], 15)
        return _trim_result(result, count)


@FactorRegistry.register("cci_88", aliases=["CCI88", "cci88"])
class CCI88Factor(FactorBase):
    name = "cci_88"
    category = "technical"
    description = "88日CCI"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = _cci(df['high'], df['low'], df['close'], 88)
        return _trim_result(result, count)


@FactorRegistry.register("ar", aliases=["AR"])
class ARFactor(FactorBase):
    name = "ar"
    category = "technical"
    description = "人气指标"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 26
        ho = df['high'] - df['open']
        ol = df['open'] - df['low']
        ol_sum = ol.rolling(window=window).sum()
        ol_sum = ol_sum.replace(0, 1e-12)
        result = ho.rolling(window=window).sum() / ol_sum * 100
        return _trim_result(result, count)


@FactorRegistry.register("br", aliases=["BR"])
class BRFactor(FactorBase):
    name = "br"
    category = "technical"
    description = "意愿指标"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 26
        prev_close = df['close'].shift(1)
        hc = np.maximum(df['high'] - prev_close, 0)
        cl = np.maximum(prev_close - df['low'], 0)
        result = hc.rolling(window=window).sum() / cl.rolling(window=window).sum() * 100
        return _trim_result(result, count)


@FactorRegistry.register("arbr", aliases=["ARBR"])
class ARBRFactor(FactorBase):
    name = "arbr"
    category = "technical"
    description = "ARBR指标"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 26
        ho = df['high'] - df['open']
        ol = df['open'] - df['low']
        ol_sum = ol.rolling(window=window).sum()
        ol_sum = ol_sum.replace(0, 1e-12)
        ar = ho.rolling(window=window).sum() / ol_sum * 100
        prev_close = df['close'].shift(1)
        hc = np.maximum(df['high'] - prev_close, 0)
        cl = np.maximum(prev_close - df['low'], 0)
        br = hc.rolling(window=window).sum() / cl.rolling(window=window).sum() * 100
        result = ar - br
        return _trim_result(result, count)


@FactorRegistry.register("wvad", aliases=["WVAD"])
class WVADFactor(FactorBase):
    name = "wvad"
    category = "technical"
    description = "威廉变异离散量"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 6
        hl = df['high'] - df['low']
        hl = hl.replace(0, np.nan)
        co_vol = (df['close'] - df['open']) / hl * df['volume']
        result = co_vol.rolling(window=window).sum()
        return _trim_result(result, count)


@FactorRegistry.register("mawvad", aliases=["MAWVAD"])
class MAWVADFactor(FactorBase):
    name = "mawvad"
    category = "technical"
    description = "移动WVAD（WVAD的移动平均）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 6
        hl = df['high'] - df['low']
        hl = hl.replace(0, np.nan)
        co_vol = (df['close'] - df['open']) / hl * df['volume']
        wvad_daily = co_vol
        result = wvad_daily.rolling(window=window).mean()
        return _trim_result(result, count)


@FactorRegistry.register("psy", aliases=["PSY"])
class PSYFactor(FactorBase):
    name = "psy"
    category = "technical"
    description = "心理线指标"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        up_days = (df['close'] > df['close'].shift(1)).astype(int)
        result = up_days.rolling(window=12).sum() / 12 * 100
        return _trim_result(result, count)


@FactorRegistry.register("vr", aliases=["VR"])
class VRFactor(FactorBase):
    name = "vr"
    category = "technical"
    description = "成交量比率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 26
        prev_close = df['close'].shift(1)
        avs = (df['close'] > prev_close).astype(int) * df['volume']
        bvs = (df['close'] < prev_close).astype(int) * df['volume']
        cvs = (df['close'] == prev_close).astype(int) * df['volume']
        numerator = avs.rolling(window=window).sum() + 0.5 * cvs.rolling(window=window).sum()
        denominator = bvs.rolling(window=window).sum() + 0.5 * cvs.rolling(window=window).sum()
        denominator = denominator.replace(0, np.nan)
        result = numerator / denominator * 100
        return _trim_result(result, count)


@FactorRegistry.register("trix_5", aliases=["TRIX5", "trix5"])
class TRIX5Factor(FactorBase):
    name = "trix_5"
    category = "technical"
    description = "5日三重指数平滑平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        tr1 = ema(df['close'], 5)
        tr2 = ema(tr1, 5)
        tr3 = ema(tr2, 5)
        result = (tr3 - tr3.shift(1)) / tr3.shift(1) * 100
        return _trim_result(result, count)


@FactorRegistry.register("trix_10", aliases=["TRIX10", "trix10"])
class TRIX10Factor(FactorBase):
    name = "trix_10"
    category = "technical"
    description = "10日三重指数平滑平均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        tr1 = ema(df['close'], 10)
        tr2 = ema(tr1, 10)
        tr3 = ema(tr2, 10)
        result = (tr3 - tr3.shift(1)) / tr3.shift(1) * 100
        return _trim_result(result, count)


@FactorRegistry.register("single_day_vpt", aliases=["VPT", "vpt"])
class SingleDayVPTFactor(FactorBase):
    name = "single_day_vpt"
    category = "technical"
    description = "单日量价趋势"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = df['close'].pct_change() * df['volume']
        return _trim_result(result, count)


@FactorRegistry.register("single_day_vpt_6", aliases=["VPT6", "vpt6"])
class SingleDayVPT6Factor(FactorBase):
    name = "single_day_vpt_6"
    category = "technical"
    description = "6日量价趋势"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = (df['close'].pct_change() * df['volume']).rolling(window=6).sum()
        return _trim_result(result, count)


@FactorRegistry.register("single_day_vpt_12", aliases=["VPT12", "vpt12"])
class SingleDayVPT12Factor(FactorBase):
    name = "single_day_vpt_12"
    category = "technical"
    description = "12日量价趋势"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        result = (df['close'].pct_change() * df['volume']).rolling(window=12).sum()
        return _trim_result(result, count)


@FactorRegistry.register("variance_20", aliases=["VARIANCE_20"])
class Variance20Factor(FactorBase):
    name = "variance_20"
    category = "technical"
    description = "20日年化方差"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        result = returns.rolling(window=20).var() * 252
        return _trim_result(result, count)


@FactorRegistry.register("variance_60", aliases=["VARIANCE_60"])
class Variance60Factor(FactorBase):
    name = "variance_60"
    category = "technical"
    description = "60日年化方差"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        result = returns.rolling(window=60).var() * 252
        return _trim_result(result, count)


@FactorRegistry.register("variance_120", aliases=["VARIANCE_120"])
class Variance120Factor(FactorBase):
    name = "variance_120"
    category = "technical"
    description = "120日年化方差"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        result = returns.rolling(window=120).var() * 252
        return _trim_result(result, count)


@FactorRegistry.register("skewness_20", aliases=["SKEWNESS_20"])
class Skewness20Factor(FactorBase):
    name = "skewness_20"
    category = "technical"
    description = "20日偏度"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        result = returns.rolling(window=20).skew()
        return _trim_result(result, count)


@FactorRegistry.register("skewness_60", aliases=["SKEWNESS_60"])
class Skewness60Factor(FactorBase):
    name = "skewness_60"
    category = "technical"
    description = "60日偏度"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        result = returns.rolling(window=60).skew()
        return _trim_result(result, count)


@FactorRegistry.register("skewness_120", aliases=["SKEWNESS_120"])
class Skewness120Factor(FactorBase):
    name = "skewness_120"
    category = "technical"
    description = "120日偏度"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        result = returns.rolling(window=120).skew()
        return _trim_result(result, count)


@FactorRegistry.register("kurtosis_20", aliases=["KURTOSIS_20"])
class Kurtosis20Factor(FactorBase):
    name = "kurtosis_20"
    category = "technical"
    description = "20日峰度"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        result = returns.rolling(window=20).kurt()
        return _trim_result(result, count)


@FactorRegistry.register("kurtosis_60", aliases=["KURTOSIS_60"])
class Kurtosis60Factor(FactorBase):
    name = "kurtosis_60"
    category = "technical"
    description = "60日峰度"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        result = returns.rolling(window=60).kurt()
        return _trim_result(result, count)


@FactorRegistry.register("kurtosis_120", aliases=["KURTOSIS_120"])
class Kurtosis120Factor(FactorBase):
    name = "kurtosis_120"
    category = "technical"
    description = "120日峰度"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        result = returns.rolling(window=120).kurt()
        return _trim_result(result, count)


@FactorRegistry.register("sharpe_ratio_20", aliases=["SHARPE_RATIO_20"])
class SharpeRatio20Factor(FactorBase):
    name = "sharpe_ratio_20"
    category = "technical"
    description = "20日夏普比率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        rf = 0.03
        ann_mean = returns.rolling(window=20).mean() * 252
        ann_std = returns.rolling(window=20).std() * np.sqrt(252)
        result = (ann_mean - rf) / ann_std
        return _trim_result(result, count)


@FactorRegistry.register("sharpe_ratio_60", aliases=["SHARPE_RATIO_60"])
class SharpeRatio60Factor(FactorBase):
    name = "sharpe_ratio_60"
    category = "technical"
    description = "60日夏普比率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        rf = 0.03
        ann_mean = returns.rolling(window=60).mean() * 252
        ann_std = returns.rolling(window=60).std() * np.sqrt(252)
        result = (ann_mean - rf) / ann_std
        return _trim_result(result, count)


@FactorRegistry.register("sharpe_ratio_120", aliases=["SHARPE_RATIO_120"])
class SharpeRatio120Factor(FactorBase):
    name = "sharpe_ratio_120"
    category = "technical"
    description = "120日夏普比率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        rf = 0.03
        ann_mean = returns.rolling(window=120).mean() * 252
        ann_std = returns.rolling(window=120).std() * np.sqrt(252)
        result = (ann_mean - rf) / ann_std
        return _trim_result(result, count)


@FactorRegistry.register("cr_20", aliases=["CR20", "cr20"])
class CR20Factor(FactorBase):
    name = "cr_20"
    category = "technical"
    description = "20日能量指标"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 20
        prev_mid = (df['high'] + df['low']).shift(1) / 2
        hm = np.maximum(df['high'] - prev_mid, 0)
        ml = np.maximum(prev_mid - df['low'], 0)
        result = hm.rolling(window=window).sum() / ml.rolling(window=window).sum() * 100
        return _trim_result(result, count)


@FactorRegistry.register("volume_1m", aliases=["VOLUME_1M"])
class Volume1mFactor(FactorBase):
    name = "volume_1m"
    category = "technical"
    description = "1月成交量比率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        vol_ma = df['volume'].rolling(window=20).mean()
        vol_ma = vol_ma.replace(0, np.nan)
        pct_ma = df['close'].pct_change().rolling(window=20).mean()
        result = (df['volume'] / vol_ma) * pct_ma
        return _trim_result(result, count)


@FactorRegistry.register("mac_60", aliases=["MAC60", "mac60"])
class MAC60Factor(FactorBase):
    name = "mac_60"
    category = "technical"
    description = "60日长周期均线"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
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
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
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
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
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
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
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
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ma20 = ma(df['close'], 20)
        std20 = df['close'].rolling(window=20).std()
        result = ma20 + 2 * std20
        return _trim_result(result, count)


@FactorRegistry.register("boll_down", aliases=["BOLL_DOWN"])
class BollDownFactor(FactorBase):
    name = "boll_down"
    category = "technical"
    description = "布林带下轨"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ma20 = ma(df['close'], 20)
        std20 = df['close'].rolling(window=20).std()
        result = ma20 - 2 * std20
        return _trim_result(result, count)


@FactorRegistry.register("atr_6", aliases=["ATR6", "atr6"])
class ATR6Factor(FactorBase):
    name = "atr_6"
    category = "technical"
    description = "6日ATR"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        prev_close = df['close'].shift(1)
        tr = pd.concat([
            df['high'] - df['low'],
            (df['high'] - prev_close).abs(),
            (df['low'] - prev_close).abs()
        ], axis=1).max(axis=1)
        result = ema(tr, 6)
        return _trim_result(result, count)


@FactorRegistry.register("boll_width", aliases=["BOLL_WIDTH"])
class BollWidthFactor(FactorBase):
    name = "boll_width"
    category = "technical"
    description = "布林带宽度"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        ma20 = ma(df['close'], 20)
        std20 = df['close'].rolling(window=20).std()
        boll_up = ma20 + 2 * std20
        boll_down = ma20 - 2 * std20
        result = (boll_up - boll_down) / ma20
        return _trim_result(result, count)


@FactorRegistry.register("vol_ratio", aliases=["VOL_RATIO"])
class VolRatioFactor(FactorBase):
    name = "vol_ratio"
    category = "technical"
    description = "成交量比率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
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
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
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
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        if 'turnover_rate' not in df.columns:
            return pd.Series(dtype=float)
        window = 5
        tr_ma = df['turnover_rate'].rolling(window=window).mean()
        result = df['turnover_rate'] / tr_ma
        return _trim_result(result, count)