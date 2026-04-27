"""
估值因子模块

实现：
- market_cap                总市值
- circulating_market_cap    流通市值
- pe_ratio                  市盈率
- pb_ratio                  市净率
- ps_ratio                  市销率
- pcf_ratio                 市现率
- turnover_ratio            换手率
- capitalization            总股本
- circulating_cap           流通股本
- natural_log_of_market_cap 市值对数
- cube_of_size              规模立方（衍生）

数据通过 AbstractDataSource 抽象接口获取：
- get_valuation() → pe_ratio, pb_ratio, ps_ratio, pcf_ratio, market_cap, circulating_market_cap
- get_stock_daily() → OHLCV + turnover_rate
"""

from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.config import FACTOR_FALLBACK_COUNT
from ..core.utils import safe_divide


def _validate_valuation_data(df: pd.DataFrame, symbol: str) -> dict:
    """验证估值数据质量。"""
    result: dict = {
        "is_valid": True,
        "issues": [],
        "message": "",
        "data_count": len(df) if df is not None else 0,
        "missing_rate": {},
    }

    if df is None or df.empty:
        result["is_valid"] = False
        result["issues"].append("empty_data")
        result["message"] = f"{symbol}: 数据为空"
        return result

    required_cols = ["pe_ratio", "pb_ratio", "market_cap"]
    for col in required_cols:
        if col in df.columns:
            missing_rate = df[col].isna().sum() / len(df)
            result["missing_rate"][col] = missing_rate
            if missing_rate > 0.5:
                result["issues"].append(f"high_missing_{col}")
                result["is_valid"] = False
        else:
            result["issues"].append(f"missing_col_{col}")

    if "pe_ratio" in df.columns:
        pe = df["pe_ratio"].dropna()
        if len(pe) > 0:
            negative_pe_count = (pe < 0).sum()
            extreme_pe_count = (pe > 500).sum()
            if negative_pe_count > len(pe) * 0.3:
                result["issues"].append("excessive_negative_pe")
            if extreme_pe_count > len(pe) * 0.1:
                result["issues"].append("excessive_extreme_pe")

    if "pb_ratio" in df.columns:
        pb = df["pb_ratio"].dropna()
        if len(pb) > 0:
            invalid_pb_count = ((pb < -5) | (pb > 50)).sum()
            if invalid_pb_count > len(pb) * 0.1:
                result["issues"].append("invalid_pb_range")

    if "market_cap" in df.columns:
        mc = df["market_cap"].dropna()
        if len(mc) > 0:
            zero_mc_count = (mc <= 0).sum()
            if zero_mc_count > 0:
                result["issues"].append("zero_market_cap")

    if result["issues"]:
        result["message"] = f"{symbol}: 发现 {len(result['issues'])} 个数据质量问题"

    return result


def _clean_valuation_data(df: pd.DataFrame) -> pd.DataFrame:
    """清理估值数据中的异常值。"""
    if df is None or df.empty:
        return df

    df = df.copy()

    if "pe_ratio" in df.columns:
        df.loc[df["pe_ratio"] < -100, "pe_ratio"] = np.nan
        df.loc[df["pe_ratio"] > 1000, "pe_ratio"] = np.nan

    if "pb_ratio" in df.columns:
        df.loc[df["pb_ratio"] < -10, "pb_ratio"] = np.nan
        df.loc[df["pb_ratio"] > 100, "pb_ratio"] = np.nan

    if "market_cap" in df.columns:
        df.loc[df["market_cap"] <= 0, "market_cap"] = np.nan

    if "circulating_market_cap" in df.columns:
        df.loc[df["circulating_market_cap"] <= 0, "circulating_market_cap"] = np.nan

    if "ps_ratio" in df.columns:
        df.loc[df["ps_ratio"] < -50, "ps_ratio"] = np.nan
        df.loc[df["ps_ratio"] > 500, "ps_ratio"] = np.nan

    if "pcf_ratio" in df.columns:
        df.loc[df["pcf_ratio"] < -100, "pcf_ratio"] = np.nan
        df.loc[df["pcf_ratio"] > 1000, "pcf_ratio"] = np.nan

    return df


@FactorRegistry.register("market_cap", aliases=["market_cap", "MCAP", "总市值"])
class MarketCapFactor(FactorBase):
    name = "market_cap"
    category = "valuation"
    description = "总市值（亿元）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty:
            return pd.Series(dtype=float)

        _validate_valuation_data(df, symbol)
        df = _clean_valuation_data(df)

        if "market_cap" not in df.columns:
            return pd.Series(dtype=float)

        series = df["market_cap"].astype(float)
        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("circulating_market_cap", aliases=["circulating_market_cap", "CMCAP", "流通市值"])
class CirculatingMarketCapFactor(FactorBase):
    name = "circulating_market_cap"
    category = "valuation"
    description = "流通市值（亿元）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty:
            return pd.Series(dtype=float)

        _validate_valuation_data(df, symbol)
        df = _clean_valuation_data(df)

        if "circulating_market_cap" not in df.columns:
            return pd.Series(dtype=float)

        series = df["circulating_market_cap"].astype(float)
        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("pe_ratio", aliases=["pe_ratio", "PE", "市盈率"])
class PERatioFactor(FactorBase):
    name = "pe_ratio"
    category = "valuation"
    description = "市盈率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty:
            return pd.Series(dtype=float)

        _validate_valuation_data(df, symbol)
        df = _clean_valuation_data(df)

        if "pe_ratio" not in df.columns:
            return pd.Series(dtype=float)

        series = df["pe_ratio"].astype(float)
        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("pb_ratio", aliases=["pb_ratio", "PB", "市净率"])
class PBRatioFactor(FactorBase):
    name = "pb_ratio"
    category = "valuation"
    description = "市净率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty:
            return pd.Series(dtype=float)

        _validate_valuation_data(df, symbol)
        df = _clean_valuation_data(df)

        if "pb_ratio" not in df.columns:
            return pd.Series(dtype=float)

        series = df["pb_ratio"].astype(float)
        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("ps_ratio", aliases=["ps_ratio", "PS", "市销率"])
class PSRatioFactor(FactorBase):
    name = "ps_ratio"
    category = "valuation"
    description = "市销率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty:
            return pd.Series(dtype=float)

        _validate_valuation_data(df, symbol)
        df = _clean_valuation_data(df)

        if "ps_ratio" not in df.columns:
            return pd.Series(dtype=float)

        series = df["ps_ratio"].astype(float)
        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("pcf_ratio", aliases=["pcf_ratio", "PCF", "市现率"])
class PCFRatioFactor(FactorBase):
    name = "pcf_ratio"
    category = "valuation"
    description = "市现率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty:
            return pd.Series(dtype=float)

        _validate_valuation_data(df, symbol)
        df = _clean_valuation_data(df)

        if "pcf_ratio" not in df.columns:
            return pd.Series(dtype=float)

        series = df["pcf_ratio"].astype(float)
        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("turnover_ratio", aliases=["turnover_ratio", "turnover", "换手率"])
class TurnoverRatioFactor(FactorBase):
    name = "turnover_ratio"
    category = "valuation"
    description = "换手率（%）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = count if count is not None and count > 0 else FACTOR_FALLBACK_COUNT

        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        if "turnover_rate" not in df.columns:
            return pd.Series(dtype=float)

        series = df["turnover_rate"].astype(float)

        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]

        if count is not None and count > 0:
            series = series.tail(count)

        return series


@FactorRegistry.register("capitalization", aliases=["capitalization", "总股本"])
class CapitalizationFactor(FactorBase):
    name = "capitalization"
    category = "valuation"
    description = "总股本（亿股）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = count if count is not None and count > 0 else FACTOR_FALLBACK_COUNT

        val_df = self.data_source.get_valuation(symbol, end_date=end_date)
        daily_df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="none")

        if val_df.empty or daily_df.empty:
            return pd.Series(dtype=float)

        if "market_cap" not in val_df.columns or "close" not in daily_df.columns:
            return pd.Series(dtype=float)

        _validate_valuation_data(val_df, symbol)
        val_df = _clean_valuation_data(val_df)

        mc = val_df["market_cap"].astype(float)
        close = daily_df["close"].astype(float)

        common_idx = mc.index.intersection(close.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        mc = mc.loc[common_idx]
        close = close.loc[common_idx]

        cap = safe_divide(mc, close)

        if end_date:
            cap = cap[cap.index <= pd.Timestamp(end_date)]

        if count is not None and count > 0:
            cap = cap.tail(count)

        return cap


@FactorRegistry.register("circulating_cap", aliases=["circulating_cap", "流通股本"])
class CirculatingCapFactor(FactorBase):
    name = "circulating_cap"
    category = "valuation"
    description = "流通股本（亿股）"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = count if count is not None and count > 0 else FACTOR_FALLBACK_COUNT

        val_df = self.data_source.get_valuation(symbol, end_date=end_date)
        daily_df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="none")

        if val_df.empty or daily_df.empty:
            return pd.Series(dtype=float)

        if "circulating_market_cap" not in val_df.columns or "close" not in daily_df.columns:
            return pd.Series(dtype=float)

        _validate_valuation_data(val_df, symbol)
        val_df = _clean_valuation_data(val_df)

        cmc = val_df["circulating_market_cap"].astype(float)
        close = daily_df["close"].astype(float)

        common_idx = cmc.index.intersection(close.index)
        if len(common_idx) == 0:
            return pd.Series(dtype=float)

        cmc = cmc.loc[common_idx]
        close = close.loc[common_idx]

        cap = safe_divide(cmc, close)

        if end_date:
            cap = cap[cap.index <= pd.Timestamp(end_date)]

        if count is not None and count > 0:
            cap = cap.tail(count)

        return cap


@FactorRegistry.register("natural_log_of_market_cap", aliases=["natural_log_of_market_cap", "ln_market_cap", "市值对数"])
class NaturalLogOfMarketCapFactor(FactorBase):
    name = "natural_log_of_market_cap"
    category = "valuation"
    description = "市值对数 log(market_cap)"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty:
            return pd.Series(dtype=float)

        _validate_valuation_data(df, symbol)
        df = _clean_valuation_data(df)

        if "market_cap" not in df.columns:
            return pd.Series(dtype=float)

        series = df["market_cap"].astype(float)

        valid = series > 0
        result = pd.Series(dtype=float, index=series.index)
        result[valid] = np.log(series[valid])
        result[~valid] = np.nan

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


@FactorRegistry.register("cube_of_size", aliases=["cube_of_size", "规模立方"])
class CubeOfSizeFactor(FactorBase):
    name = "cube_of_size"
    category = "valuation"
    description = "规模立方 (log(market_cap))^3"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        df = self.data_source.get_valuation(symbol, end_date=end_date)
        if df.empty:
            return pd.Series(dtype=float)

        _validate_valuation_data(df, symbol)
        df = _clean_valuation_data(df)

        if "market_cap" not in df.columns:
            return pd.Series(dtype=float)

        series = df["market_cap"].astype(float)

        valid = series > 0
        result = pd.Series(dtype=float, index=series.index)
        ln_mc = np.log(series[valid])
        result[valid] = ln_mc ** 3
        result[~valid] = np.nan

        if end_date:
            result = result[result.index <= pd.Timestamp(end_date)]

        count = kwargs.get("count")
        if count is not None and count > 0:
            result = result.tail(count)

        return result


__all__ = [
    "MarketCapFactor",
    "CirculatingMarketCapFactor",
    "PERatioFactor",
    "PBRatioFactor",
    "PSRatioFactor",
    "PCFRatioFactor",
    "TurnoverRatioFactor",
    "CapitalizationFactor",
    "CirculatingCapFactor",
    "NaturalLogOfMarketCapFactor",
    "CubeOfSizeFactor",
]
