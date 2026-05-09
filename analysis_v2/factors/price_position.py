"""
价格位置因子

价格在历史区间中的相对位置
"""
from __future__ import annotations

from typing import Optional
import pandas as pd
import numpy as np

from .base import FactorBase, FactorRegistry
from ..core.utils import trim_result as _trim_result


@FactorRegistry.register("percentile_20", aliases=["PERCENTILE_20"])
class Percentile20Factor(FactorBase):
    name = "percentile_20"
    category = "price_position"
    description = "20日价格分位数（当前价格在20日区间中的位置）"
    detail = (
        "数据来源：get_stock_daily（个股日线close，前复权）\n"
        "构造/计算方法：当前收盘价在20日滚动区间中的分位数位置 (close-min)/(max-min)\n"
        "经济含义：衡量当前价格在过去20个交易日中的相对高低位置\n"
        "符号处理/解读：取值[0,1]，接近1表示价格在区间高位，接近0表示在低位；区间内价格恒定时返回0.5\n"
        "缺失处理：数据不足20日或close列缺失时返回空Series\n"
        "使用场景/局限：用于判断短期超买超卖状态和价格位置"
    )
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        def _percentile(x):
            clean = x[~np.isnan(x)]
            if len(clean) == 0 or np.isclose(clean.min(), clean.max()):
                return 0.5
            return (x[-1] - x.min()) / (x.max() - x.min())

        result = df['close'].rolling(window=20).apply(_percentile, raw=True)
        return _trim_result(result, count)


@FactorRegistry.register("percentile_60", aliases=["PERCENTILE_60"])
class Percentile60Factor(FactorBase):
    name = "percentile_60"
    category = "price_position"
    description = "60日价格分位数"
    detail = (
        "数据来源：get_stock_daily（个股日线close，前复权）\n"
        "构造/计算方法：当前收盘价在60日滚动区间中的分位数位置 (close-min)/(max-min)\n"
        "经济含义：衡量当前价格在过去60个交易日（约一个季度）中的相对高低位置\n"
        "符号处理/解读：取值[0,1]，接近1表示处于季度高位，接近0表示处于季度低位\n"
        "缺失处理：数据不足60日时返回空Series\n"
        "使用场景/局限：用于中期趋势判断和支撑阻力位识别"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)

        def _percentile(x):
            clean = x[~np.isnan(x)]
            if len(clean) == 0 or np.isclose(clean.min(), clean.max()):
                return 0.5
            return (x[-1] - x.min()) / (x.max() - x.min())

        result = df['close'].rolling(window=60).apply(_percentile, raw=True)
        return _trim_result(result, count)


@FactorRegistry.register("distance_to_high_20", aliases=["DIST_HIGH_20"])
class DistanceToHigh20Factor(FactorBase):
    name = "distance_to_high_20"
    category = "price_position"
    description = "距离20日高点的幅度"
    detail = (
        "数据来源：get_stock_daily（个股日线close/high，前复权）\n"
        "构造/计算方法：(20日最高价 - 当前收盘价) / 20日最高价\n"
        "经济含义：当前价格距离20日最高点的回落幅度，衡量短期回调深度\n"
        "符号处理/解读：取值[0,∞)，0表示接近/达到20日高点，值越大表示距离高点越远\n"
        "缺失处理：20日最高价为0时返回NaN\n"
        "使用场景/局限：用于判断股价是否接近近期阻力位，结合成交量判断突破有效性"
    )
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        high_20 = df['high'].rolling(window=20).max()
        high_20_safe = high_20.replace(0, np.nan)
        result = (high_20 - df['close']) / high_20_safe
        return _trim_result(result, count)


@FactorRegistry.register("distance_to_low_20", aliases=["DIST_LOW_20"])
class DistanceToLow20Factor(FactorBase):
    name = "distance_to_low_20"
    category = "price_position"
    description = "距离20日低点的幅度"
    detail = (
        "数据来源：get_stock_daily（个股日线close/low，前复权）\n"
        "构造/计算方法：(当前收盘价 - 20日最低价) / 20日最低价\n"
        "经济含义：当前价格距离20日最低点的反弹幅度，衡量短期反弹强度\n"
        "符号处理/解读：取值[0,∞)，0表示接近/处于20日低点，值越大表示距离低点越远\n"
        "缺失处理：20日最低价为0时返回NaN\n"
        "使用场景/局限：用于判断股价是否远离近期支撑位，识别趋势反转信号"
    )
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        low_20 = df['low'].rolling(window=20).min()
        low_20_safe = low_20.replace(0, np.nan)
        result = (df['close'] - low_20) / low_20_safe
        return _trim_result(result, count)


@FactorRegistry.register("breakout_strength_20", aliases=["BREAKOUT_STRENGTH_20"])
class BreakoutStrength20Factor(FactorBase):
    name = "breakout_strength_20"
    category = "price_position"
    description = "ATR归一化突破强度"
    detail = (
        "数据来源：get_stock_daily（个股日线close/high/low，前复权）\n"
        "构造/计算方法：(当前收盘价 - 前一日20日最高价) / ATR(14)，突破前日高点后用ATR归一化\n"
        "经济含义：当前价格突破近期高点的力度，经ATR标准化后可在不同股票间比较\n"
        "符号处理/解读：正值表示向上突破，值越大突破力度越强；负值表示未突破\n"
        "缺失处理：数据不足20日+14日时返回空Series\n"
        "使用场景/局限：用于识别和量化趋势突破信号的强度，适用于趋势跟踪策略"
    )
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        from ..indicators import atr
        prev_high_20 = df['high'].shift(1).rolling(window=20).max()
        atr_val = atr(df['high'], df['low'], df['close'], 14)
        result = (df['close'] - prev_high_20) / (atr_val + 1e-12)
        return _trim_result(result, count)


@FactorRegistry.register("max_drawdown_20", aliases=["MAX_DRAWDOWN_20"])
class MaxDrawdown20Factor(FactorBase):
    name = "max_drawdown_20"
    category = "price_position"
    description = "20日最大回撤"
    detail = (
        "数据来源：get_stock_daily（个股日线close，前复权）\n"
        "构造/计算方法：在20日滚动窗口内计算最大回撤率 min((price-cummax)/cummax)\n"
        "经济含义：过去20个交易日内从最高点回落的最大幅度，衡量短期下行风险\n"
        "符号处理/解读：取值[-1,0]（负值或0），越接近-1表示回撤越严重\n"
        "缺失处理：数据不足20日时返回空Series\n"
        "使用场景/局限：用于风险监控和止损参考，短期回撤阈值设定"
    )
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        
        def _max_dd(x):
            cummax = np.maximum.accumulate(x)
            dd = np.where(cummax == 0, 0.0, (x - cummax) / cummax)
            return dd.min()
        
        result = df['close'].rolling(window=20).apply(_max_dd, raw=True)
        return _trim_result(result, count)
