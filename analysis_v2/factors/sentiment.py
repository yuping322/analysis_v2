"""
情绪因子模块 (Sentiment)
"""
from typing import Optional, List, Dict, Any
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import safe_divide


def _fetch_ohlcv(self, symbol, end_date, kwargs):
    """Fetch OHLCV data respecting kwargs count with warmup buffer."""
    count = kwargs.get("count")
    fetch_count = max(count + 50, 100) if count else 100
    return self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq"), count


def _fetch_turnover(self, symbol, end_date, kwargs):
    """Fetch turnover data (uses get_stock_daily which includes turnover_rate)."""
    count = kwargs.get("count")
    fetch_count = max(count + 50, 100) if count else 100
    return self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq"), count


def _trim_result(result, count):
    """Trim result to requested count."""
    if count is not None and count > 0:
        return result.tail(count)
    return result


@FactorRegistry.register("ar", aliases=["AR", "ar_indicator"])
class ARFactor(FactorBase):
    name = "ar"
    category = "sentiment"
    description = "人气指标 = N日内(最高价-开市价)之和 / N日内(开市价-最低价)之和 * 100"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 26
        ho = df['high'] - df['open']
        ol = np.maximum(df['open'] - df['low'], 0.0001)
        result = ho.rolling(window=window).sum() / ol.rolling(window=window).sum() * 100
        return _trim_result(result, count)

@FactorRegistry.register("arbr", aliases=["ARBR"])
class ARBRFactor(FactorBase):
    name = "arbr"
    category = "sentiment"
    description = "ARBR = AR - BR"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 26
        ho = df['high'] - df['open']
        ol = np.maximum(df['open'] - df['low'], 0.0001)
        ar = ho.rolling(window=window).sum() / ol.rolling(window=window).sum() * 100
        prev_close = df['close'].shift(1)
        hc = np.maximum(df['high'] - prev_close, 0)
        cl = np.maximum(prev_close - df['low'], 0)
        cl_safe = cl.replace(0, 1e-12)
        br = hc.rolling(window=window).sum() / cl_safe.rolling(window=window).sum() * 100
        result = ar - br
        return _trim_result(result, count)

@FactorRegistry.register("average_turnover_120d", aliases=["AVERAGE_TURNOVER_120D", "avg_turnover_120d"])
class AverageTurnover120dFactor(FactorBase):
    name = "average_turnover_120d"
    category = "sentiment"
    description = "120日平均换手率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_turnover(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        if 'turnover_rate' not in df.columns:
            return pd.Series(dtype=float)
        result = df['turnover_rate'].rolling(window=120).mean()
        return _trim_result(result, count)

@FactorRegistry.register("average_turnover_20d", aliases=["AVERAGE_TURNOVER_20D", "avg_turnover_20d"])
class AverageTurnover20dFactor(FactorBase):
    name = "average_turnover_20d"
    category = "sentiment"
    description = "20日平均换手率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_turnover(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        if 'turnover_rate' not in df.columns:
            return pd.Series(dtype=float)
        result = df['turnover_rate'].rolling(window=20).mean()
        return _trim_result(result, count)

@FactorRegistry.register("average_turnover_60d", aliases=["AVERAGE_TURNOVER_60D", "avg_turnover_60d"])
class AverageTurnover60dFactor(FactorBase):
    name = "average_turnover_60d"
    category = "sentiment"
    description = "60日平均换手率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_turnover(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        if 'turnover_rate' not in df.columns:
            return pd.Series(dtype=float)
        result = df['turnover_rate'].rolling(window=60).mean()
        return _trim_result(result, count)

@FactorRegistry.register("br", aliases=["BR", "br_indicator"])
class BRFactor(FactorBase):
    name = "br"
    category = "sentiment"
    description = "意愿指标 = N日内(最高价-昨日收盘价)之和 / N日内(昨日收盘价-最低价)之和 * 100"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 26
        prev_close = df['close'].shift(1)
        hc = np.maximum(df['high'] - prev_close, 0)
        cl = np.maximum(prev_close - df['low'], 0)
        cl_safe = cl.replace(0, 1e-12)
        result = hc.rolling(window=window).sum() / cl_safe.rolling(window=window).sum() * 100
        return _trim_result(result, count)

@FactorRegistry.register("kurtosis_120", aliases=["KURTOSIS_120"])
class Kurtosis120RiskFactor(FactorBase):
    name = "kurtosis_120"
    category = "risk_factors"
    description = "个股收益的120日峰度"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        result = returns.rolling(window=120).kurt()
        return _trim_result(result, count)

@FactorRegistry.register("kurtosis_20", aliases=["KURTOSIS_20"])
class Kurtosis20RiskFactor(FactorBase):
    name = "kurtosis_20"
    category = "risk_factors"
    description = "个股收益的20日峰度"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        result = returns.rolling(window=20).kurt()
        return _trim_result(result, count)

@FactorRegistry.register("kurtosis_60", aliases=["KURTOSIS_60"])
class Kurtosis60RiskFactor(FactorBase):
    name = "kurtosis_60"
    category = "risk_factors"
    description = "个股收益的60日峰度"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        result = returns.rolling(window=60).kurt()
        return _trim_result(result, count)

@FactorRegistry.register("mawvad", aliases=["MAWVAD"])
class MAWVADFactor(FactorBase):
    name = "mawvad"
    category = "sentiment"
    description = "因子WVAD的6日均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 6
        hl = df['high'] - df['low']
        hl_safe = hl.replace(0, np.nan)
        co_vol = (df['close'] - df['open']) / hl_safe * df['volume']
        wvad = co_vol.rolling(window=window).sum()
        result = wvad.rolling(window=6).mean()
        return _trim_result(result, count)

@FactorRegistry.register("psy", aliases=["PSY", "psy_indicator"])
class PSYFactor(FactorBase):
    name = "psy"
    category = "sentiment"
    description = "心理线指标 = 12日内上涨的天数 / 12 * 100"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        up_days = (df['close'] > df['close'].shift(1)).astype(int)
        result = up_days.rolling(window=12).sum() / 12 * 100
        return _trim_result(result, count)

@FactorRegistry.register("share_turnover_20d", aliases=["SHARE_TURNOVER_20D"])
class ShareTurnover20dFactor(FactorBase):
    name = "share_turnover_20d"
    category = "sentiment"
    description = "20日股份换手率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_turnover(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        if 'turnover_rate' not in df.columns:
            return pd.Series(dtype=float)
        result = df['turnover_rate'].rolling(window=20).mean()
        return _trim_result(result, count)

@FactorRegistry.register("share_turnover_60d", aliases=["SHARE_TURNOVER_60D"])
class ShareTurnover60dFactor(FactorBase):
    name = "share_turnover_60d"
    category = "sentiment"
    description = "60日股份换手率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_turnover(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        if 'turnover_rate' not in df.columns:
            return pd.Series(dtype=float)
        result = df['turnover_rate'].rolling(window=60).mean()
        return _trim_result(result, count)

@FactorRegistry.register("sharpe_ratio_120", aliases=["SHARPE_RATIO_120"])
class SharpeRatio120RiskFactor(FactorBase):
    name = "sharpe_ratio_120"
    category = "risk_factors"
    description = "120日夏普比率 = (Rp - Rf) / Sigma_p"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        rf = 0.03
        ann_mean = returns.rolling(window=120).mean() * 252
        ann_std = returns.rolling(window=120).std() * np.sqrt(252)
        ann_std_safe = ann_std.replace(0, np.nan)
        result = (ann_mean - rf) / ann_std_safe
        return _trim_result(result, count)

@FactorRegistry.register("sharpe_ratio_20", aliases=["SHARPE_RATIO_20"])
class SharpeRatio20RiskFactor(FactorBase):
    name = "sharpe_ratio_20"
    category = "risk_factors"
    description = "20日夏普比率 = (Rp - Rf) / Sigma_p"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        rf = 0.03
        ann_mean = returns.rolling(window=20).mean() * 252
        ann_std = returns.rolling(window=20).std() * np.sqrt(252)
        ann_std_safe = ann_std.replace(0, np.nan)
        result = (ann_mean - rf) / ann_std_safe
        return _trim_result(result, count)

@FactorRegistry.register("sharpe_ratio_60", aliases=["SHARPE_RATIO_60"])
class SharpeRatio60RiskFactor(FactorBase):
    name = "sharpe_ratio_60"
    category = "risk_factors"
    description = "60日夏普比率 = (Rp - Rf) / Sigma_p"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        rf = 0.03
        ann_mean = returns.rolling(window=60).mean() * 252
        ann_std = returns.rolling(window=60).std() * np.sqrt(252)
        ann_std_safe = ann_std.replace(0, np.nan)
        result = (ann_mean - rf) / ann_std_safe
        return _trim_result(result, count)

@FactorRegistry.register("skewness_120", aliases=["SKEWNESS_120"])
class Skewness120RiskFactor(FactorBase):
    name = "skewness_120"
    category = "risk_factors"
    description = "个股收益的120日偏度"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        result = returns.rolling(window=120).skew()
        return _trim_result(result, count)

@FactorRegistry.register("skewness_20", aliases=["SKEWNESS_20"])
class Skewness20RiskFactor(FactorBase):
    name = "skewness_20"
    category = "risk_factors"
    description = "个股收益的20日偏度"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        result = returns.rolling(window=20).skew()
        return _trim_result(result, count)

@FactorRegistry.register("skewness_60", aliases=["SKEWNESS_60"])
class Skewness60RiskFactor(FactorBase):
    name = "skewness_60"
    category = "risk_factors"
    description = "个股收益的60日偏度"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        result = returns.rolling(window=60).skew()
        return _trim_result(result, count)

@FactorRegistry.register("turnover_volatility", aliases=["TURNOVER_VOLATILITY"])
class TurnoverVolatilityFactor(FactorBase):
    name = "turnover_volatility"
    category = "sentiment"
    description = "换手率相对波动率 = 20个交易日个股换手率的标准差"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        if 'turnover_rate' not in df.columns:
            return pd.Series(dtype=float)
        result = df['turnover_rate'].rolling(window=20).std()
        return _trim_result(result, count)

@FactorRegistry.register("variance_120", aliases=["VARIANCE_120"])
class Variance120RiskFactor(FactorBase):
    name = "variance_120"
    category = "risk_factors"
    description = "120日年化收益方差"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        result = returns.rolling(window=120).var() * 252
        return _trim_result(result, count)

@FactorRegistry.register("variance_20", aliases=["VARIANCE_20"])
class Variance20RiskFactor(FactorBase):
    name = "variance_20"
    category = "risk_factors"
    description = "20日年化收益方差"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        result = returns.rolling(window=20).var() * 252
        return _trim_result(result, count)

@FactorRegistry.register("variance_60", aliases=["VARIANCE_60"])
class Variance60RiskFactor(FactorBase):
    name = "variance_60"
    category = "risk_factors"
    description = "60日年化收益方差"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        returns = df['close'].pct_change()
        result = returns.rolling(window=60).var() * 252
        return _trim_result(result, count)

@FactorRegistry.register("vdea", aliases=["VDEA"])
class VDEAFactor(FactorBase):
    name = "vdea"
    category = "sentiment"
    description = "VMACD中间变量 = EMA(VDIFF, 9)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        vema12 = df['volume'].ewm(span=12, adjust=False).mean()
        vema26 = df['volume'].ewm(span=26, adjust=False).mean()
        vdiff = vema12 - vema26
        result = vdiff.ewm(span=9, adjust=False).mean()
        return _trim_result(result, count)


# ============================================================================
# 风险因子 (category="risk_factors")
# ============================================================================

@FactorRegistry.register("vdiff", aliases=["VDIFF"])
class VDIFFFactor(FactorBase):
    name = "vdiff"
    category = "sentiment"
    description = "VMACD中间变量 = EMA(VOLUME, 12) - EMA(VOLUME, 26)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        vema12 = df['volume'].ewm(span=12, adjust=False).mean()
        vema26 = df['volume'].ewm(span=26, adjust=False).mean()
        result = vema12 - vema26
        return _trim_result(result, count)

@FactorRegistry.register("vmacd", aliases=["VMACD"])
class VMACDFactor(FactorBase):
    name = "vmacd"
    category = "sentiment"
    description = "成交量指数平滑异同移动平均线 = VDIFF - VDEA"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        vema12 = df['volume'].ewm(span=12, adjust=False).mean()
        vema26 = df['volume'].ewm(span=26, adjust=False).mean()
        vdiff = vema12 - vema26
        vdea = vdiff.ewm(span=9, adjust=False).mean()
        result = vdiff - vdea
        return _trim_result(result, count)

@FactorRegistry.register("vr", aliases=["VR", "volume_ratio"])
class VRFactor(FactorBase):
    name = "vr"
    category = "sentiment"
    description = "成交量比率 = (AVS + 1/2*CVS) / (BVS + 1/2*CVS)"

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
        result = safe_divide(numerator, denominator) * 100
        return _trim_result(result, count)

@FactorRegistry.register("wvad", aliases=["WVAD"])
class WVADFactor(FactorBase):
    name = "wvad"
    category = "sentiment"
    description = "威廉变异离散量 = Σ((收盘价-开盘价)/(最高价-最低价) * 成交量), 过去6个交易日"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df, count = _fetch_ohlcv(self, symbol, end_date, kwargs)
        if df.empty:
            return pd.Series(dtype=float)
        window = 6
        hl = df['high'] - df['low']
        hl_safe = hl.replace(0, np.nan)
        co_vol = (df['close'] - df['open']) / hl_safe * df['volume']
        result = co_vol.rolling(window=window).sum()
        return _trim_result(result, count)


__all__ = [
    # Sentiment factors
    "ARFactor",
    "ARBRFactor",
    "AverageTurnover120dFactor",
    "AverageTurnover20dFactor",
    "AverageTurnover60dFactor",
    "BRFactor",
    "MAWVADFactor",
    "PSYFactor",
    "ShareTurnover20dFactor",
    "ShareTurnover60dFactor",
    "TurnoverVolatilityFactor",
    "VDEAFactor",
    "VDIFFFactor",
    "VMACDFactor",
    "VRFactor",
    "WVADFactor",
    # Risk factors
    "Kurtosis20RiskFactor",
    "Kurtosis60RiskFactor",
    "Kurtosis120RiskFactor",
    "SharpeRatio20RiskFactor",
    "SharpeRatio60RiskFactor",
    "SharpeRatio120RiskFactor",
    "Skewness20RiskFactor",
    "Skewness60RiskFactor",
    "Skewness120RiskFactor",
    "Variance20RiskFactor",
    "Variance60RiskFactor",
    "Variance120RiskFactor",
]

