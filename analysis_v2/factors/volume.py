from __future__ import annotations

from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..indicators import ma, ema
from ..core.utils import safe_divide, trim_result as _trim_result
from ..core.field_mapping import resolve_volume_or_amount, require_columns


def _get_money_series(df, data_source, symbol, end_date, kwargs):
    require_columns(df, "amount")
    col = "money" if "money" in df.columns else resolve_volume_or_amount(df)
    return df[col].astype(float)


@FactorRegistry.register("vol_5", aliases=["VOL5", "vol5"])
class VOL5Factor(FactorBase):
    name = "vol_5"
    category = "volume"
    description = "5日成交量均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        series = df['turnover_rate'] if 'turnover_rate' in df.columns else df['volume']
        result = ma(series, 5)
        return _trim_result(result, count)


@FactorRegistry.register("vol_10", aliases=["VOL10", "vol10"])
class VOL10Factor(FactorBase):
    name = "vol_10"
    category = "volume"
    description = "10日成交量均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        series = df['turnover_rate'] if 'turnover_rate' in df.columns else df['volume']
        result = ma(series, 10)
        return _trim_result(result, count)


@FactorRegistry.register("vol_20", aliases=["VOL_MA20", "vol_ma20"])
class VOL20Factor(FactorBase):
    name = "vol_20"
    category = "volume"
    description = "20日成交量均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        series = df['turnover_rate'] if 'turnover_rate' in df.columns else df['volume']
        result = ma(series, 20)
        return _trim_result(result, count)


@FactorRegistry.register("vol_60", aliases=["VOL_MA60", "vol_ma60"])
class VOL60Factor(FactorBase):
    name = "vol_60"
    category = "volume"
    description = "60日成交量均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        series = df['turnover_rate'] if 'turnover_rate' in df.columns else df['volume']
        result = ma(series, 60)
        return _trim_result(result, count)


@FactorRegistry.register("vol_120", aliases=["VOL_MA120", "vol_ma120"])
class VOL120Factor(FactorBase):
    name = "vol_120"
    category = "volume"
    description = "120日成交量均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        series = df['turnover_rate'] if 'turnover_rate' in df.columns else df['volume']
        result = ma(series, 120)
        return _trim_result(result, count)


@FactorRegistry.register("vol_240", aliases=["VOL240", "vol240"])
class VOL240Factor(FactorBase):
    name = "vol_240"
    category = "volume"
    description = "240日成交量均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        # 需要额外获取240天数据用于warmup
        fetch_count = max(count + 240, 490) if count else 490
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        series = df['turnover_rate'] if 'turnover_rate' in df.columns else df['volume']
        result = ma(series, 240)
        return _trim_result(result, count)


@FactorRegistry.register("davol_5", aliases=["DAVOL5", "davol5"])
class DAVOL5Factor(FactorBase):
    name = "davol_5"
    category = "volume"
    description = "5日成交量偏离度"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        series = df['turnover_rate'] if 'turnover_rate' in df.columns else df['volume']
        vol_ma_long = ma(series, 120).replace(0, np.nan)
        result = ma(series, 5) / vol_ma_long
        return _trim_result(result, count)


@FactorRegistry.register("davol_10", aliases=["DAVOL10", "davol10"])
class DAVOL10Factor(FactorBase):
    name = "davol_10"
    category = "volume"
    description = "10日成交量偏离度"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        series = df['turnover_rate'] if 'turnover_rate' in df.columns else df['volume']
        vol_ma_long = ma(series, 120).replace(0, np.nan)
        result = ma(series, 10) / vol_ma_long
        return _trim_result(result, count)


@FactorRegistry.register("davol_20", aliases=["DAVOL20", "davol20"])
class DAVOL20Factor(FactorBase):
    name = "davol_20"
    category = "volume"
    description = "20日成交量偏离度"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        series = df['turnover_rate'] if 'turnover_rate' in df.columns else df['volume']
        vol_ma_long = ma(series, 120).replace(0, np.nan)
        result = ma(series, 20) / vol_ma_long
        return _trim_result(result, count)


@FactorRegistry.register("a_vstd_10", aliases=["VSTD10", "vstd10"])
class VSTD10Factor(FactorBase):
    name = "a_vstd_10"
    category = "volume"
    description = "10日成交量标准差"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = df['volume'].rolling(window=10).std()
        return _trim_result(result, count)


@FactorRegistry.register("a_vstd_20", aliases=["VSTD20", "vstd20"])
class VSTD20Factor(FactorBase):
    name = "a_vstd_20"
    category = "volume"
    description = "20日成交量标准差"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = df['volume'].rolling(window=20).std()
        return _trim_result(result, count)


@FactorRegistry.register("a_vroc_6", aliases=["VROC6", "vroc6"])
class VROC6Factor(FactorBase):
    name = "a_vroc_6"
    category = "volume"
    description = "6日成交量变动率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        series6 = df['turnover_rate'] if 'turnover_rate' in df.columns else df['volume']
        result = safe_divide(series6 - series6.shift(5), series6.shift(5)) * 100
        return _trim_result(result, count)


@FactorRegistry.register("vroc_12", aliases=["VROC12", "vroc12"])
class VROC12Factor(FactorBase):
    name = "vroc_12"
    category = "volume"
    description = "12日成交量变动率"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        series = df['turnover_rate'] if 'turnover_rate' in df.columns else df['volume']
        result = safe_divide(series - series.shift(11), series.shift(11)) * 100
        return _trim_result(result, count)


@FactorRegistry.register("vema_5", aliases=["VEMA5", "vema5"])
class VEMA5Factor(FactorBase):
    name = "vema_5"
    category = "volume"
    description = "5日成交量指数移动平均"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        series = df['turnover_rate'] if 'turnover_rate' in df.columns else df['volume']
        result = ema(series, 5)
        return _trim_result(result, count)


@FactorRegistry.register("vema_10", aliases=["VEMA10", "vema10"])
class VEMA10Factor(FactorBase):
    name = "vema_10"
    category = "volume"
    description = "10日成交量指数移动平均"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        series = df['turnover_rate'] if 'turnover_rate' in df.columns else df['volume']
        result = ema(series, 10)
        return _trim_result(result, count)


@FactorRegistry.register("vema_12", aliases=["VEMA12", "vema12"])
class VEMA12Factor(FactorBase):
    name = "vema_12"
    category = "volume"
    description = "12日成交量指数移动平均"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        series = df['turnover_rate'] if 'turnover_rate' in df.columns else df['volume']
        result = ema(series, 12)
        return _trim_result(result, count)


@FactorRegistry.register("vema_26", aliases=["VEMA26", "vema26"])
class VEMA26Factor(FactorBase):
    name = "vema_26"
    category = "volume"
    description = "26日成交量指数移动平均"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        series = df['turnover_rate'] if 'turnover_rate' in df.columns else df['volume']
        result = ema(series, 26)
        return _trim_result(result, count)


@FactorRegistry.register("vosc", aliases=["VOSC", "vosc"])
class VOSCFactor(FactorBase):
    name = "vosc"
    category = "volume"
    description = "成交量震荡指标"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        series = df['turnover_rate'] if 'turnover_rate' in df.columns else df['volume']
        vema12 = ema(series, 12)
        vema26 = ema(series, 26)
        vema26_safe = vema26.replace(0, np.nan)
        result = (vema12 - vema26) / vema26_safe * 100
        return _trim_result(result, count)


@FactorRegistry.register("tvma_6", aliases=["TVMA6", "tvma6"])
class TVMA6Factor(FactorBase):
    name = "tvma_6"
    category = "volume"
    description = "6日成交额均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        money = _get_money_series(df, self.data_source, symbol, end_date, kwargs)
        if money.empty:
            return pd.Series(dtype=float)
        result = ma(money, 6)
        return _trim_result(result, count)


@FactorRegistry.register("tvma_20", aliases=["TVMA20", "tvma20"])
class TVMA20Factor(FactorBase):
    name = "tvma_20"
    category = "volume"
    description = "20日成交额均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        money = _get_money_series(df, self.data_source, symbol, end_date, kwargs)
        if money.empty:
            return pd.Series(dtype=float)
        result = ma(money, 20)
        return _trim_result(result, count)


@FactorRegistry.register("tvstd_6", aliases=["TVSTD6", "tvstd6"])
class TVSTD6Factor(FactorBase):
    name = "tvstd_6"
    category = "volume"
    description = "6日成交额标准差"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        money = _get_money_series(df, self.data_source, symbol, end_date, kwargs)
        if money.empty:
            return pd.Series(dtype=float)
        result = money.rolling(window=6).std()
        return _trim_result(result, count)


@FactorRegistry.register("tvstd_20", aliases=["TVSTD20", "tvstd20"])
class TVSTD20Factor(FactorBase):
    name = "tvstd_20"
    category = "volume"
    description = "20日成交额标准差"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        money = _get_money_series(df, self.data_source, symbol, end_date, kwargs)
        if money.empty:
            return pd.Series(dtype=float)
        result = money.rolling(window=20).std()
        return _trim_result(result, count)


@FactorRegistry.register("money_flow_20", aliases=["MONEYFLOW20", "moneyflow20"])
class MoneyFlow20Factor(FactorBase):
    name = "money_flow_20"
    category = "volume"
    description = "20日资金流均值"

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        money = _get_money_series(df, self.data_source, symbol, end_date, kwargs)
        if money.empty:
            return pd.Series(dtype=float)
        result = ma(money, 20)
        return _trim_result(result, count)
