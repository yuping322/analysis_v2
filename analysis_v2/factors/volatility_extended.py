"""
高阶波动率因子

Parkinson、Garman-Klass 等高效波动率估计
"""
from typing import Optional

import numpy as np
import pandas as pd

from ..core.utils import safe_divide
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry


@FactorRegistry.register("atr_norm", aliases=["ATR_NORM"])
class ATRNormFactor(FactorBase):
    name = "atr_norm"
    category = "volatility"
    description = "ATR标准化（ATR相对价格水平）"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        from ..indicators import atr

        atr_val = atr(df["high"], df["low"], df["close"], 14)
        result = safe_divide(atr_val, df["close"]).clip(lower=0, upper=1).replace([np.inf, -np.inf], np.nan)
        return _trim_result(result, count)


@FactorRegistry.register("parkinson_vol_20", aliases=["PARKINSON_VOL_20"])
class ParkinsonVol20Factor(FactorBase):
    name = "parkinson_vol_20"
    category = "volatility"
    description = "Parkinson波动率（基于高低价的高效波动率估计）"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        hl_ratio = safe_divide(df["high"], df["low"]).clip(lower=1e-10)
        log_hl = np.log(hl_ratio) ** 2
        result = np.sqrt(log_hl.rolling(window=20).mean() / (4 * np.log(2))) * np.sqrt(
            252
        )
        return _trim_result(result, count)


@FactorRegistry.register("garman_klass_vol_20", aliases=["GARMAN_KLASS_VOL_20"])
class GarmanKlassVol20Factor(FactorBase):
    name = "garman_klass_vol_20"
    category = "volatility"
    description = "Garman-Klass波动率（基于OHLC的高效波动率估计）"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        hl_ratio = safe_divide(df["high"], df["low"]).clip(lower=1e-10)
        co_ratio = safe_divide(df["close"], df["open"]).clip(lower=1e-10)
        log_hl = np.log(hl_ratio) ** 2
        log_co = np.log(co_ratio) ** 2
        gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
        gk_mean = gk.rolling(window=20).mean()
        gk_mean = np.maximum(gk_mean, 0)
        result = np.sqrt(gk_mean) * np.sqrt(252)
        return _trim_result(result, count)


@FactorRegistry.register("downside_risk", aliases=["DOWNSIDE_RISK"])
class DownsideRiskFactor(FactorBase):
    name = "downside_risk"
    category = "volatility"
    description = "下行风险（仅计算负收益的标准差）"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        returns = safe_divide(df["close"], df["close"].shift(1))
        with np.errstate(divide="ignore", invalid="ignore"):
            returns = np.where(returns > 0, np.log(returns), np.nan)
        returns = pd.Series(returns, index=df.index)

        def _downside_std(x):
            negative = x[x < 0]
            if len(negative) < 2:
                return 0.0
            return negative.std()

        result = returns.rolling(window=20).apply(_downside_std, raw=False) * np.sqrt(
            252
        )
        return _trim_result(result, count)


@FactorRegistry.register("var_95_20", aliases=["VAR_95_20"])
class VaR95_20Factor(FactorBase):
    name = "var_95_20"
    category = "volatility"
    description = "20日95% VaR（在险价值）"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        returns = safe_divide(df["close"], df["close"].shift(1))
        with np.errstate(divide="ignore", invalid="ignore"):
            returns = np.where(returns > 0, np.log(returns), np.nan)
        returns = pd.Series(returns, index=df.index)
        
        def _safe_quantile(x):
            valid = x[~pd.isna(x)]
            if len(valid) < 2:
                return np.nan
            if valid.nunique() <= 1:
                return np.nan
            return pd.Series(valid).quantile(0.05)
        
        result = returns.rolling(window=20, min_periods=20).apply(_safe_quantile, raw=False)
        return _trim_result(result, count)


@FactorRegistry.register("volatility_20", aliases=["VOLATILITY_20"])
class Volatility20Factor(FactorBase):
    name = "volatility_20"
    category = "volatility"
    description = "20日年化波动率"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        returns = df["close"].pct_change(fill_method=None)
        returns = returns.clip(-10, 10)
        result = returns.rolling(window=20).std() * np.sqrt(252)
        return _trim_result(result, count)


@FactorRegistry.register("volatility_60", aliases=["VOLATILITY_60"])
class Volatility60Factor(FactorBase):
    name = "volatility_60"
    category = "volatility"
    description = "60日年化波动率"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        returns = df["close"].pct_change(fill_method=None)
        returns = returns.clip(-10, 10)
        result = returns.rolling(window=60).std() * np.sqrt(252)
        return _trim_result(result, count)


@FactorRegistry.register("volatility_120", aliases=["VOLATILITY_120"])
class Volatility120Factor(FactorBase):
    name = "volatility_120"
    category = "volatility"
    description = "120日年化波动率"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        returns = df["close"].pct_change(fill_method=None)
        returns = returns.clip(-10, 10)
        result = returns.rolling(window=120).std() * np.sqrt(252)
        return _trim_result(result, count)


@FactorRegistry.register("volatility_250", aliases=["VOLATILITY_250"])
class Volatility250Factor(FactorBase):
    name = "volatility_250"
    category = "volatility"
    description = "250日年化波动率"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        # 需要额外获取250天数据用于warmup
        fetch_count = max(count + 250, 500) if count else 500
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        returns = df["close"].pct_change(fill_method=None)
        returns = returns.clip(-10, 10)
        result = returns.rolling(window=250).std() * np.sqrt(252)
        return _trim_result(result, count)


__all__ = [
    "ATRNormFactor",
    "ParkinsonVol20Factor",
    "GarmanKlassVol20Factor",
    "DownsideRiskFactor",
    "VaR95_20Factor",
    "Volatility20Factor",
    "Volatility60Factor",
    "Volatility120Factor",
    "Volatility250Factor",
]
