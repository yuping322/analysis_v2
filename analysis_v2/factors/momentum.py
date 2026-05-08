"""
动量因子扩展

基于日K线OHLCV数据计算的动量类因子，category="momentum"
"""
from __future__ import annotations

from typing import Optional, List

import numpy as np
import pandas as pd

from ..core.utils import safe_divide
from ..core.utils import trim_result as _trim_result
from .base import FactorBase, FactorRegistry


def _safe_ema(series, span):
    """Compute EMA with span."""
    return series.ewm(span=span, adjust=False).mean()


# =============================================================================
# Aroon指标
# =============================================================================


@FactorRegistry.register("aroon_up_25", aliases=["AROON_UP_25", "aroon_up_25"])
class AroonUp25Factor(FactorBase):
    name = "aroon_up_25"
    category = "momentum"
    description = "Aroon指标上轨，N=25"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        window = 25
        rolling_high = df["high"].rolling(window=window)
        result = (
            (
                window
                - rolling_high.apply(lambda x: (window - 1) - np.argmax(x), raw=True)
            )
            / window
            * 100
        )
        return _trim_result(result, count)


@FactorRegistry.register("aroon_down_25", aliases=["AROON_DOWN_25", "aroon_down_25"])
class AroonDown25Factor(FactorBase):
    name = "aroon_down_25"
    category = "momentum"
    description = "Aroon指标下轨，N=25"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        window = 25
        rolling_low = df["low"].rolling(window=window)
        result = (
            (
                window
                - rolling_low.apply(lambda x: (window - 1) - np.argmin(x), raw=True)
            )
            / window
            * 100
        )
        return _trim_result(result, count)


# =============================================================================
# 梅斯线
# =============================================================================


@FactorRegistry.register("mass", aliases=["MASS"])
class MASSFactor(FactorBase):
    name = "mass"
    category = "momentum"
    description = "梅斯线 = MASS(N1=9, N2=25, M=6)"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        n1, n2, m = 9, 25, 6
        ema1 = _safe_ema(df["high"] - df["low"], n1)
        ema2 = _safe_ema(ema1, n2)
        ratio = safe_divide(ema1, ema2, fill_value=0)
        result = ratio.rolling(window=m).sum()
        return _trim_result(result, count)


# =============================================================================
# 排名
# =============================================================================


@FactorRegistry.register("rank_1m", aliases=["RANK_1M", "Rank1M"])
class Rank1mFactor(FactorBase):
    name = "rank_1m"
    category = "momentum"
    description = "截面排名：过去20日收益率在所有股票中的百分位"

    def compute_batch(self, symbols: List[str], end_date: Optional[str] = None, **kwargs) -> pd.DataFrame:
        count = kwargs.get("count", 250)
        fetch_count = max(count + 50, 300)
        df = self.data_source.get_stock_daily(symbols, start_date=None, end_date=end_date, count=fetch_count)
        if isinstance(df, dict):
            dfs = [v for v in df.values() if isinstance(v, pd.DataFrame) and not v.empty]
            daily = pd.concat(dfs) if dfs else pd.DataFrame()
        else:
            daily = df if isinstance(df, pd.DataFrame) else pd.DataFrame()
        if daily.empty:
            return pd.DataFrame()
        daily = daily.sort_values(['symbol', 'date']).reset_index(drop=True)
        daily['_ret_20d'] = daily.groupby('symbol')['close'].transform(lambda x: x.pct_change(20))
        max_date = daily['date'].max()
        target = daily[daily['date'] == max_date].copy()
        if target.empty:
            return pd.DataFrame()
        target['_rank'] = target['_ret_20d'].rank(pct=True, ascending=False)
        rank_dict = dict(zip(target['symbol'], target['_rank']))
        result = pd.DataFrame([rank_dict], index=[pd.Timestamp(end_date)] if end_date else [max_date])
        return result

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        window = 20
        returns = df["close"].pct_change(fill_method=None)

        def _rank_percentile(x):
            if len(x) < 2:
                return np.nan
            current = x[-1]
            rank = (x <= current).sum()
            return 1 - rank / len(x)

        result = returns.rolling(window=window).apply(_rank_percentile, raw=True)
        return _trim_result(result, count)


# =============================================================================
# CCI 顺势指标
# =============================================================================

# CCI 函数统一使用 indicators.cci，替换本地重复定义
from ..indicators import cci as _cci


@FactorRegistry.register("cci_10", aliases=["CCI10"])
class CCI10Factor(FactorBase):
    name = "cci_10"
    category = "momentum"
    description = "10日顺势指标"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = _cci(df["high"], df["low"], df["close"], 10)
        return _trim_result(result, count)


@FactorRegistry.register("cci_15", aliases=["CCI15"])
class CCI15Factor(FactorBase):
    name = "cci_15"
    category = "momentum"
    description = "15日顺势指标"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = _cci(df["high"], df["low"], df["close"], 15)
        return _trim_result(result, count)


@FactorRegistry.register("cci_20", aliases=["CCI20"])
class CCI20Factor(FactorBase):
    name = "cci_20"
    category = "momentum"
    description = "20日顺势指标"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = _cci(df["high"], df["low"], df["close"], 20)
        return _trim_result(result, count)


@FactorRegistry.register("cci_88", aliases=["CCI88"])
class CCI88Factor(FactorBase):
    name = "cci_88"
    category = "momentum"
    description = "88日顺势指标"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = _cci(df["high"], df["low"], df["close"], 88)
        return _trim_result(result, count)


# =============================================================================
# CR20 指标
# =============================================================================


@FactorRegistry.register("cr_20", aliases=["CR20"])
class CR20Factor(FactorBase):
    name = "cr_20"
    category = "momentum"
    description = "CR指标，N=20"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        n = 20
        prev_mid = (df["high"] + df["low"]).shift(1) / 2
        rise = (df["high"] - prev_mid).clip(lower=0)
        fall = (prev_mid - df["low"]).clip(lower=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            fall_sum = fall.rolling(window=n).sum()
            result = np.where(fall_sum == 0, 100, rise.rolling(window=n).sum() / fall_sum * 100)
        result = pd.Series(result, index=df.index)
        return _trim_result(result, count)


# =============================================================================
# BBI动量
# =============================================================================


@FactorRegistry.register("bbic", aliases=["BBIC"])
class BBICFactor(FactorBase):
    name = "bbic"
    category = "momentum"
    description = "BBI动量"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ma3 = df["close"].rolling(window=3).mean()
        ma6 = df["close"].rolling(window=6).mean()
        ma12 = df["close"].rolling(window=12).mean()
        ma24 = df["close"].rolling(window=24).mean()
        bbi = (ma3 + ma6 + ma12 + ma24) / 4
        result = safe_divide(bbi, df["close"]).clip(lower=-20, upper=20)
        return _trim_result(result, count)


# =============================================================================
# 力道指标
# =============================================================================


@FactorRegistry.register("bear_power", aliases=["BEAR_POWER"])
class BearPowerFactor(FactorBase):
    name = "bear_power"
    category = "momentum"
    description = "空头力道"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ema13 = _safe_ema(df["close"], 13)
        result = (df["low"] - ema13) / df["close"].replace(0, np.nan)
        result = result.replace([np.inf, -np.inf], np.nan)
        return _trim_result(result, count)


@FactorRegistry.register("bull_power", aliases=["BULL_POWER"])
class BullPowerFactor(FactorBase):
    name = "bull_power"
    category = "momentum"
    description = "多头力道"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        ema13 = _safe_ema(df["close"], 13)
        result = (df["high"] - ema13) / df["close"].replace(0, np.nan)
        result = result.replace([np.inf, -np.inf], np.nan)
        return _trim_result(result, count)


# =============================================================================
# 价格位置因子
# =============================================================================


@FactorRegistry.register(
    "fifty_two_week_close_rank", aliases=["FIFTY_TWO_WEEK_CLOSE_RANK"]
)
class FiftyTwoWeekCloseRankFactor(FactorBase):
    name = "fifty_two_week_close_rank"
    category = "momentum"
    description = "当前价格在过去1年中的位置（百分位排名）"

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

        def _percentile_rank(x):
            if len(x) < 2:
                return np.nan
            current = x[-1]
            past = x[:-1]
            return (past >= current).sum() / len(past) * 100

        result = df["close"].rolling(window=250).apply(_percentile_rank, raw=True)
        return _trim_result(result, count)


@FactorRegistry.register("price_1m", aliases=["PRICE_1M"])
class Price1mFactor(FactorBase):
    name = "price_1m"
    category = "momentum"
    description = "收盘价相对于过去1个月均值的偏离程度"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        from ..core.utils import safe_divide
        ma_21 = df["close"].rolling(window=21).mean()
        result = safe_divide(df["close"], ma_21) - 1
        return _trim_result(result, count)


@FactorRegistry.register("price_3m", aliases=["PRICE_3M"])
class Price3mFactor(FactorBase):
    name = "price_3m"
    category = "momentum"
    description = "收盘价相对于过去3个月均值的偏离程度"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        from ..core.utils import safe_divide
        ma_61 = df["close"].rolling(window=61).mean()
        result = safe_divide(df["close"], ma_61) - 1
        return _trim_result(result, count)


@FactorRegistry.register("price_1y", aliases=["PRICE_1Y"])
class Price1yFactor(FactorBase):
    name = "price_1y"
    category = "momentum"
    description = "收盘价相对于过去1年均值的偏离程度"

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
        from ..core.utils import safe_divide
        ma_250 = df["close"].rolling(window=250).mean()
        result = safe_divide(df["close"], ma_250) - 1
        return _trim_result(result, count)


@FactorRegistry.register("plrc_6", aliases=["PLRC6"])
class Plrc6Factor(FactorBase):
    name = "plrc_6"
    category = "momentum"
    description = "6日收盘价格与日期线性回归系数"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        def _slope(x):
            if len(x) < 2:
                return np.nan
            mean_x = np.mean(x)
            if np.abs(mean_x) < 1e-10:
                return np.nan
            y = x / mean_x
            t = np.arange(len(y))
            coeffs = np.polyfit(t, y, 1)
            return coeffs[0]

        result = df["close"].rolling(window=6).apply(_slope, raw=True)
        return _trim_result(result, count)


@FactorRegistry.register("plrc_12", aliases=["PLRC12"])
class Plrc12Factor(FactorBase):
    name = "plrc_12"
    category = "momentum"
    description = "12日收盘价格与日期线性回归系数"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        def _slope(x):
            if len(x) < 2:
                return np.nan
            mean_x = np.mean(x)
            if np.abs(mean_x) < 1e-10:
                return np.nan
            y = x / mean_x
            t = np.arange(len(y))
            coeffs = np.polyfit(t, y, 1)
            return coeffs[0]

        result = df["close"].rolling(window=12).apply(_slope, raw=True)
        return _trim_result(result, count)


@FactorRegistry.register("plrc_24", aliases=["PLRC24"])
class Plrc24Factor(FactorBase):
    name = "plrc_24"
    category = "momentum"
    description = "24日收盘价格与日期线性回归系数"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        def _slope(x):
            if len(x) < 2:
                return np.nan
            mean_x = np.mean(x)
            if np.abs(mean_x) < 1e-10:
                return np.nan
            y = x / mean_x
            t = np.arange(len(y))
            coeffs = np.polyfit(t, y, 1)
            return coeffs[0]

        result = df["close"].rolling(window=24).apply(_slope, raw=True)
        return _trim_result(result, count)


# =============================================================================
# 价量趋势 VPT
# =============================================================================


@FactorRegistry.register("single_day_vpt", aliases=["VPT"])
class SingleDayVPTFactor(FactorBase):
    name = "single_day_vpt"
    category = "momentum"
    description = "单日价量趋势"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        result = df["close"].pct_change(fill_method=None) * df["volume"]
        return _trim_result(result, count)


@FactorRegistry.register("single_day_vpt_6", aliases=["VPT6"])
class SingleDayVPT6Factor(FactorBase):
    name = "single_day_vpt_6"
    category = "momentum"
    description = "单日价量趋势6日均值"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        vpt = df["close"].pct_change(fill_method=None) * df["volume"]
        result = vpt.rolling(window=6).mean()
        return _trim_result(result, count)


@FactorRegistry.register("single_day_vpt_12", aliases=["VPT12"])
class SingleDayVPT12Factor(FactorBase):
    name = "single_day_vpt_12"
    category = "momentum"
    description = "单日价量趋势12均值"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        vpt = df["close"].pct_change(fill_method=None) * df["volume"]
        result = vpt.rolling(window=12).mean()
        return _trim_result(result, count)


# =============================================================================
# 量价因子 Volume1M
# =============================================================================


@FactorRegistry.register("volume_1m", aliases=["VOLUME_1M"])
class Volume1MFactor(FactorBase):
    name = "volume_1m"
    category = "momentum"
    description = "当前交易量相比过去1个月日均交易量与过去20日日均收益率乘积"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        vol_ma = df["volume"].rolling(window=20).mean()
        ret_ma = df["close"].pct_change(fill_method=None).rolling(window=20).mean()
        result = safe_divide(df["volume"], vol_ma) * ret_ma
        return _trim_result(result, count)


# =============================================================================
# TRIX 终极指标
# =============================================================================


@FactorRegistry.register("trix_5", aliases=["TRIX5"])
class TRIX5Factor(FactorBase):
    name = "trix_5"
    category = "momentum"
    description = "5日终极指标TRIX"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        tr1 = df["close"].ewm(span=5, adjust=False).mean()
        tr2 = tr1.ewm(span=5, adjust=False).mean()
        tr3 = tr2.ewm(span=5, adjust=False).mean()
        tr3_shift = tr3.shift(1)
        result = np.where(
            np.abs(tr3_shift) < 1e-10,
            np.nan,
            (tr3 - tr3_shift) / tr3_shift * 100,
        )
        result = pd.Series(result, index=df.index)
        return _trim_result(result, count)


@FactorRegistry.register("trix_10", aliases=["TRIX10"])
class TRIX10Factor(FactorBase):
    name = "trix_10"
    category = "momentum"
    description = "10日终极指标TRIX"

    def compute(
        self, symbol: str, end_date: Optional[str] = None, **kwargs
    ) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 30, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)
        tr1 = df["close"].ewm(span=10, adjust=False).mean()
        tr2 = tr1.ewm(span=10, adjust=False).mean()
        tr3 = tr2.ewm(span=10, adjust=False).mean()
        tr3_shift = tr3.shift(1)
        result = np.where(
            np.abs(tr3_shift) < 1e-10,
            np.nan,
            (tr3 - tr3_shift) / tr3_shift * 100,
        )
        result = pd.Series(result, index=df.index)
        return _trim_result(result, count)


__all__ = [
    "AroonUp25Factor",
    "AroonDown25Factor",
    "MASSFactor",
    "Rank1mFactor",
    "BBICFactor",
    "BearPowerFactor",
    "BullPowerFactor",
    "TRIX5Factor",
    "TRIX10Factor",
]
