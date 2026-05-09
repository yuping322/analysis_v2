"""
技术因子

基于 core.indicators 实现的技术因子
"""
from __future__ import annotations

import logging
from typing import Optional
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

from .base import FactorBase, FactorRegistry
from ..core.utils import trim_result as _trim_result, safe_divide
from ..indicators import (
    ma, ema, macd, rsi, kdj, boll, boll_width, atr, roc, momentum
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
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：过去5个交易日收盘价的简单算术平均\n"
        "经济含义：反映短期价格趋势，是常用的短线支撑/阻力参考线\n"
        "符号处理/解读：价格在MA5之上为短期多头，之下为短期空头；斜率向上代表短期上涨趋势\n"
        "缺失处理：少于5个有效数据时返回NaN\n"
        "使用场景/局限：适合短线交易，反应灵敏；但在盘整行情中易产生频繁错误信号"
    )
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['close'], 5)
        return _trim_result(result, count)


@FactorRegistry.register("ma_10", aliases=["MA10", "ma10"])
class MA10Factor(FactorBase):
    name = "ma_10"
    category = "technical"
    description = "10日移动平均线"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：过去10个交易日收盘价的简单算术平均\n"
        "经济含义：反映短期价格趋势，是短线交易的重要参考线\n"
        "符号处理/解读：价格在MA10之上为短期多头，之下为短期空头\n"
        "缺失处理：少于10个有效数据时返回NaN\n"
        "使用场景/局限：适合短线至中期趋势判断；存在一定滞后性"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['close'], 10)
        return _trim_result(result, count)


@FactorRegistry.register("ma_20", aliases=["MA20", "ma20"])
class MA20Factor(FactorBase):
    name = "ma_20"
    category = "technical"
    description = "20日移动平均线"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：过去20个交易日收盘价的简单算术平均\n"
        "经济含义：反映中期价格趋势，常被视为月线，是重要的趋势判断线\n"
        "符号处理/解读：价格在MA20之上为中期多头，之下为中期空头；MA20走平往往是趋势转折信号\n"
        "缺失处理：少于20个有效数据时返回NaN\n"
        "使用场景/局限：适合中期趋势跟踪；滞后性较MA5更强"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['close'], 20)
        return _trim_result(result, count)


@FactorRegistry.register("ma_60", aliases=["MA60", "ma60"])
class MA60Factor(FactorBase):
    name = "ma_60"
    category = "technical"
    description = "60日均线"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：过去60个交易日收盘价的简单算术平均\n"
        "经济含义：反映中长期价格趋势，约等于季度线，是牛熊分水岭的重要参考\n"
        "符号处理/解读：价格在MA60之上为中长期多头，之下为空头；MA60方向决定中长期趋势\n"
        "缺失处理：少于60个有效数据时返回NaN\n"
        "使用场景/局限：适合中长期趋势判断；对短期波动不敏感"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['close'], 60)
        return _trim_result(result, count)


@FactorRegistry.register("ma_120", aliases=["MA120", "ma120"])
class MA120Factor(FactorBase):
    name = "ma_120"
    category = "technical"
    description = "120日均线"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：过去120个交易日收盘价的简单算术平均\n"
        "经济含义：反映长期价格趋势，约等于半年线，是长期牛熊的重要参考线\n"
        "符号处理/解读：价格在MA120之上为长期多头，之下为长期空头\n"
        "缺失处理：少于120个有效数据时返回NaN\n"
        "使用场景/局限：适合长期趋势判断，是机构投资者的重要参考线；对价格变化最不敏感"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ma(df['close'], 120)
        return _trim_result(result, count)


@FactorRegistry.register("a_ema_5", aliases=["ema5", "ema_5"])
class EMA5Factor(FactorBase):
    name = "a_ema_5"
    category = "technical"
    description = "5日指数移动平均线"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：对过去5个交易日收盘价进行指数加权移动平均，权重呈指数衰减\n"
        "经济含义：反映短期价格趋势，相比SMA对近期价格变化更敏感\n"
        "符号处理/解读：价格在EMA5之上为短期多头，之下为空头；数值越大趋势越强\n"
        "缺失处理：少于5个有效数据时返回NaN\n"
        "使用场景/局限：适合短线交易，比SMA反应更快；但在剧烈波动时易被误导"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ema(df['close'], 5)
        return _trim_result(result, count)


@FactorRegistry.register("ema_12", aliases=["EMA12", "ema12"])
class EMA12Factor(FactorBase):
    name = "ema_12"
    category = "technical"
    description = "12日指数移动平均线"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：对过去12个交易日收盘价进行指数加权移动平均\n"
        "经济含义：反映短期价格趋势，常用于MACD快线计算\n"
        "符号处理/解读：价格在EMA12之上为短期多头，之下为空头\n"
        "缺失处理：少于12个有效数据时返回NaN\n"
        "使用场景/局限：常作为MACD的DIF快线组成部分；对价格变化较SMA敏感"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ema(df['close'], 12)
        return _trim_result(result, count)


@FactorRegistry.register("ema_10", aliases=["EMA10", "ema10"])
class EMA10Factor(FactorBase):
    name = "ema_10"
    category = "technical"
    description = "10日指数移动平均线"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：对过去10个交易日收盘价进行指数加权移动平均\n"
        "经济含义：反映短期价格趋势，权重偏向近期价格\n"
        "符号处理/解读：价格在EMA10之上为短期多头，之下为空头\n"
        "缺失处理：少于10个有效数据时返回NaN\n"
        "使用场景/局限：适合短线交易参考，对价格变化反应迅速"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ema(df['close'], 10)
        return _trim_result(result, count)


@FactorRegistry.register("ema_20", aliases=["EMA20", "ema20"])
class EMA20Factor(FactorBase):
    name = "ema_20"
    category = "technical"
    description = "20日指数移动平均线"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：对过去20个交易日收盘价进行指数加权移动平均\n"
        "经济含义：反映中期价格趋势，比SMA20对近期价格变化更敏感\n"
        "符号处理/解读：价格在EMA20之上为中期多头，之下为空头\n"
        "缺失处理：少于20个有效数据时返回NaN\n"
        "使用场景/局限：适合中期趋势跟踪，常用于均线系统组合"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ema(df['close'], 20)
        return _trim_result(result, count)


@FactorRegistry.register("ema_26", aliases=["EMA26", "ema26"])
class EMA26Factor(FactorBase):
    name = "ema_26"
    category = "technical"
    description = "26日指数移动平均线"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：对过去26个交易日收盘价进行指数加权移动平均\n"
        "经济含义：反映中期价格趋势，常用于MACD慢线计算\n"
        "符号处理/解读：价格在EMA26之上为中期多头，之下为空头\n"
        "缺失处理：少于26个有效数据时返回NaN\n"
        "使用场景/局限：常作为MACD的DEA慢线，与EMA12配合使用判断趋势"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = ema(df['close'], 26)
        return _trim_result(result, count)


@FactorRegistry.register("macd", aliases=["MACD"])
class MACDFactor(FactorBase):
    name = "macd"
    category = "technical"
    description = "MACD指标"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：DIF = EMA12 - EMA26；DEA = DIF的9日EMA；MACD柱 = 2 × (DIF - DEA)\n"
        "经济含义：衡量短期与长期指数移动平均线的偏离程度，反映动能变化\n"
        "符号处理/解读：DIF在DEA之上为金叉（买入信号），之下为死叉（卖出信号）；柱状线由负转正为多头动能增强\n"
        "缺失处理：初始计算期不足时返回NaN\n"
        "使用场景/局限：适合趋势行情，金叉死叉信号有效；但在震荡市中易产生频繁错误信号"
    )
    
    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.DataFrame:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：基于过去6个交易日收盘价涨跌幅度计算相对强弱值，RSI = 100 - 100/(1 + RS)\n"
        "经济含义：衡量近期价格上涨和下跌动能的相对强度\n"
        "符号处理/解读：RSI > 70为超买区（可能回调），RSI < 30为超卖区（可能反弹）；数值越高说明上涨动能越强\n"
        "缺失处理：少于6个有效数据时返回NaN\n"
        "使用场景/局限：适合识别超买超卖和背离信号；6日RSI反应灵敏但噪声较多"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = rsi(df['close'], 6)
        return _trim_result(result, count)


@FactorRegistry.register("rsi_14", aliases=["RSI14", "rsi14"])
class RSI14Factor(FactorBase):
    name = "rsi_14"
    category = "technical"
    description = "14日RSI"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：基于过去14个交易日收盘价涨跌幅度计算相对强弱值，RSI = 100 - 100/(1 + RS)\n"
        "经济含义：衡量中期价格上涨和下跌动能的相对强度\n"
        "符号处理/解读：RSI > 70为超买区（可能回调），RSI < 30为超卖区（可能反弹）；顶背离看跌，底背离看涨\n"
        "缺失处理：少于14个有效数据时返回NaN\n"
        "使用场景/局限：维尔德经典RSI，适合中期周期判断；较6日RSI更平滑稳定"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = rsi(df['close'], 14)
        return _trim_result(result, count)


@FactorRegistry.register("kdj", aliases=["KDJ"])
class KDJFactor(FactorBase):
    name = "kdj"
    category = "technical"
    description = "KDJ指标"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：基于一定周期内的最高价、最低价和收盘价计算未成熟随机值RSV，再计算K、D、J值；K=2/3×前K+1/3×RSV，D=2/3×前D+1/3×K，J=3K-2D\n"
        "经济含义：衡量收盘价在近期价格区间中的位置，反映超买超卖状态\n"
        "符号处理/解读：K>80或D>80为超买，K<20或D<20为超卖；K上穿D为金叉买入，下穿为死叉卖出；J值对价格最敏感\n"
        "缺失处理：初始计算期不足时返回NaN\n"
        "使用场景/局限：适合震荡行情中的买卖点判断；极端行情中可能出现钝化"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.DataFrame:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：中轨=20日均线，上轨=中轨+2×标准差，下轨=中轨-2×标准差\n"
        "经济含义：基于价格的标准差构造波动区间，反映价格相对于均线的离散程度\n"
        "符号处理/解读：价格触及上轨为超买，触及下轨为超卖；带宽扩大代表波动加剧，收窄代表波动减小\n"
        "缺失处理：少于20个有效数据时返回NaN\n"
        "使用场景/局限：适合识别趋势加速和反转、波动率变化；在强趋势行情中价格可能沿上/下轨运行"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.DataFrame:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：真实波幅TR = max(H-L, |H-C_pre|, |L-C_pre|)，ATR = 过去14日TR的移动平均\n"
        "经济含义：衡量市场波动幅度，不考虑方向，仅反映价格波动剧烈程度\n"
        "符号处理/解读：ATR值越大波动越剧烈，越小波动越平缓；值本身为绝对数值不直接给出买卖信号\n"
        "缺失处理：少于14个有效数据时返回NaN\n"
        "使用场景/局限：用于设定止损位、仓位管理；无方向性判断，需与其他指标配合使用"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = atr(df['high'], df['low'], df['close'], 14)
        return _trim_result(result, count)


@FactorRegistry.register("aroon_down", aliases=["AROON_DOWN", "aroon_down"])
class AroonDownFactor(FactorBase):
    name = "aroon_down"
    category = "technical"
    description = "阿隆下降指标"
    detail = (
        "数据来源：get_stock_daily，复权方式：qfq（前复权）\n"
        "构造/计算方法：计算过去25日内最低价距当前的天数，Aroon下降 = (25 - 最低价距今天数) / 25 × 100\n"
        "经济含义：衡量下跌趋势的强度，值越大说明最低价出现越近，下跌趋势越强\n"
        "符号处理/解读：Aroon下降大于70为强下跌趋势，小于30为下跌趋势弱或处于震荡；Aroon下降上穿Aroon上升为下跌信号\n"
        "缺失处理：少于25个有效数据时返回NaN\n"
        "使用场景/局限：适合判断趋势强度和趋势变化信号；单一指标需结合其他分析使用"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        window = 25
        rolling_low = df['low'].rolling(window=window)
        result = (window - rolling_low.apply(lambda x: (window - 1) - np.argmin(x), raw=True)) / window * 100
        return _trim_result(result, count)


# (已删除) _cci 函数统一使用 indicators.cci，此处定义未在 technical.py 中被调用，故移除
# def _cci(high, low, close, window):
#     tp = (high + low + close) / 3
#     tp_mean = tp.rolling(window=window).mean()
#     tp_mad = tp.rolling(window=window).apply(lambda x: np.abs(x - x.mean()).mean(), raw=True)
#     return (tp - tp_mean) / (0.015 * tp_mad.replace(0, np.nan))


# =============================================================================
# MAC5~MAC120: SMA/close 比值 (商业数据源标准，与 batch compute 一致)
# =============================================================================

@FactorRegistry.register("MAC5", aliases=["mac5"])
class MAC5Factor(FactorBase):
    name = "MAC5"
    category = "technical"
    description = "收盘价与5日SMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。"
        "构造/计算方法：计算5日简单移动平均线（SMA5），再计算SMA5与当日收盘价的比值。"
        "经济含义：衡量当前收盘价相对于5日均线位置的比例关系，反映短期成本与当前价格的偏离程度。"
        "符号处理/解读：比值大于1表示均线高于收盘价（价格在均线下方），小于1表示均线低于收盘价（价格在均线上方）。"
        "缺失处理：若前5个交易日数据不足，返回NaN。"
        "使用场景/局限：用于判断价格相对于短期均线的位置，配合其他指标使用效果更佳。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma5 = df['close'].rolling(5, min_periods=5).mean()
        result = safe_divide(ma5, df['close'])
        return _trim_result(result, count)


@FactorRegistry.register("MAC10", aliases=["mac10"])
class MAC10Factor(FactorBase):
    name = "MAC10"
    category = "technical"
    description = "收盘价与10日SMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。"
        "构造/计算方法：计算10日简单移动平均线（SMA10），再计算SMA10与当日收盘价的比值。"
        "经济含义：衡量当前收盘价相对于10日均线位置的比例关系，反映短期成本与当前价格的偏离程度。"
        "符号处理/解读：比值大于1表示均线高于收盘价（价格在均线下方），小于1表示均线低于收盘价（价格在均线上方）。"
        "缺失处理：若前10个交易日数据不足，返回NaN。"
        "使用场景/局限：用于判断价格相对于短期均线的位置，配合其他指标使用效果更佳。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma10 = df['close'].rolling(10, min_periods=10).mean()
        result = safe_divide(ma10, df['close'])
        return _trim_result(result, count)


@FactorRegistry.register("MAC20", aliases=["mac20"])
class MAC20Factor(FactorBase):
    name = "MAC20"
    category = "technical"
    description = "收盘价与20日SMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。"
        "构造/计算方法：计算20日简单移动平均线（SMA20），再计算SMA20与当日收盘价的比值。"
        "经济含义：衡量当前收盘价相对于20日均线位置的比例关系，反映中期成本与当前价格的偏离程度。"
        "符号处理/解读：比值大于1表示均线高于收盘价（价格在均线下方），小于1表示均线低于收盘价（价格在均线上方）。"
        "缺失处理：若前20个交易日数据不足，返回NaN。"
        "使用场景/局限：用于判断价格相对于中期均线的位置，配合其他指标使用效果更佳。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma20 = df['close'].rolling(20, min_periods=20).mean()
        result = safe_divide(ma20, df['close'])
        return _trim_result(result, count)


@FactorRegistry.register("MAC60", aliases=["mac60"])
class MAC60Factor(FactorBase):
    name = "MAC60"
    category = "technical"
    description = "收盘价与60日SMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。"
        "构造/计算方法：计算60日简单移动平均线（SMA60），再计算SMA60与当日收盘价的比值。"
        "经济含义：衡量当前收盘价相对于60日均线位置的比例关系，反映中期成本与当前价格的偏离程度。"
        "符号处理/解读：比值大于1表示均线高于收盘价（价格在均线下方），小于1表示均线低于收盘价（价格在均线上方）。"
        "缺失处理：若前60个交易日数据不足，返回NaN。"
        "使用场景/局限：用于判断价格相对于中期均线的位置，配合其他指标使用效果更佳。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma60 = df['close'].rolling(60, min_periods=60).mean()
        result = safe_divide(ma60, df['close'])
        return _trim_result(result, count)


@FactorRegistry.register("MAC120", aliases=["mac120"])
class MAC120Factor(FactorBase):
    name = "MAC120"
    category = "technical"
    description = "收盘价与120日SMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。"
        "构造/计算方法：计算120日简单移动平均线（SMA120），再计算SMA120与当日收盘价的比值。"
        "经济含义：衡量当前收盘价相对于120日均线位置的比例关系，反映长期成本与当前价格的偏离程度。"
        "符号处理/解读：比值大于1表示均线高于收盘价（价格在均线下方），小于1表示均线低于收盘价（价格在均线上方）。"
        "缺失处理：若前120个交易日数据不足，返回NaN。"
        "使用场景/局限：用于判断价格相对于长期均线的位置，配合其他指标使用效果更佳。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma120 = df['close'].rolling(120, min_periods=120).mean()
        result = safe_divide(ma120, df['close'])
        return _trim_result(result, count)


# (已删除) mac_10 与 ma_10 完全重复，统一使用 ma_10
# @FactorRegistry.register("mac_10", aliases=["MAC10", "mac10"])
# class MAC10Factor(FactorBase):
#     name = "mac_10"
#     category = "technical"
#     description = "10日移动平均线"
# 
#     def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
#         count = kwargs.get("count")
#         fetch_count = max(count + 50, 250) if count else 250
#         df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
#         if df.empty:
#             return pd.Series(dtype=float)
#         result = ma(df['close'], 10)
#         return _trim_result(result, count)


# (已删除) mac_20 与 ma_20 完全重复，统一使用 ma_20
# @FactorRegistry.register("mac_20", aliases=["MAC20", "mac20"])
# class MAC20Factor(FactorBase):
#     name = "mac_20"
#     category = "technical"
#     description = "20日移动平均线"
# 
#     def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
#         count = kwargs.get("count")
#         fetch_count = max(count + 50, 250) if count else 250
#         df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
#         if df.empty:
#             return pd.Series(dtype=float)
#         result = ma(df['close'], 20)
#         return _trim_result(result, count)


# (已删除) mac_60 与 ma_60 完全重复，统一使用 ma_60
# @FactorRegistry.register("mac_60", aliases=["MAC60", "mac60"])
# class MAC60Factor(FactorBase):
#     name = "mac_60"
#     category = "technical"
#     description = "60日长周期均线"
# 
#     def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
#         count = kwargs.get("count")
#         fetch_count = max(count + 50, 250) if count else 250
#         df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
#         if df.empty:
#             return pd.Series(dtype=float)
#         result = ma(df['close'], 60)
#         return _trim_result(result, count)


# (已删除) mac_120 与 ma_120 完全重复，统一使用 ma_120
# @FactorRegistry.register("mac_120", aliases=["MAC120", "mac120"])
# class MAC120Factor(FactorBase):
#     name = "mac_120"
#     category = "technical"
#     description = "120日长周期均线"
# 
#     def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
#         count = kwargs.get("count")
#         fetch_count = max(count + 50, 250) if count else 250
#         df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
#         if df.empty:
#             return pd.Series(dtype=float)
#         result = ma(df['close'], 120)
#         return _trim_result(result, count)


@FactorRegistry.register("average_share_turnover_annual", aliases=["AVERAGE_SHARE_TURNOVER_ANNUAL"])
class AverageShareTurnoverAnnualFactor(FactorBase):
    name = "average_share_turnover_annual"
    category = "technical"
    description = "年均换手率"
    detail = (
        "数据来源：日线行情数据中的换手率（turnover_rate）。"
        "构造/计算方法：对日换手率取240个交易日（约1年）的滚动均值。"
        "经济含义：反映个股在过去一年中的平均交易活跃程度，数值越高说明交投越活跃。"
        "符号处理/解读：数值越大，年换手率越高，代表股票被频繁交易。"
        "缺失处理：若数据不足240个交易日或换手率字段缺失，返回NaN。"
        "使用场景/局限：适用于衡量股票的流动性和交易活跃度，新股或停牌较长的股票数据可能不完整。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        # 需要额外获取240天数据用于warmup
        fetch_count = max(count + 240, 490) if count else 490
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    detail = (
        "数据来源：日线行情数据中的换手率（turnover_rate）。"
        "构造/计算方法：对日换手率取20个交易日（约1个月）的滚动均值。"
        "经济含义：反映个股在近一月中的平均交易活跃程度。"
        "符号处理/解读：数值越大，月换手率越高，代表近期交易越活跃。"
        "缺失处理：若数据不足20个交易日或换手率字段缺失，返回NaN。"
        "使用场景/局限：适用于短期交易活跃度分析，可用于捕捉放量/缩量信号。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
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
    description = "布林带上轨 (boll 因子的子列引用)"
    detail = (
        "数据来源：基于boll因子的计算结果。"
        "构造/计算方法：直接调用boll因子的compute方法，从中提取boll_upper列。"
        "经济含义：布林带上轨，即中轨加上两倍标准差，代表价格上方的压力位。"
        "符号处理/解读：价格触及或突破上轨视为超买信号。"
        "缺失处理：若boll因子不可用或结果为空，返回NaN。"
        "使用场景/局限：布林带因子依赖boll因子的计算结果。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        try:
            boll_factor = FactorRegistry.get("boll")
        except ValueError:
            return pd.Series(dtype=float)
        if boll_factor is None:
            return pd.Series(dtype=float)
        result_df = boll_factor.compute(symbol, end_date=end_date, **kwargs)
        if result_df.empty:
            return pd.Series(dtype=float)
        return result_df['boll_upper']


@FactorRegistry.register("boll_down", aliases=["BOLL_DOWN"])
class BollDownFactor(FactorBase):
    name = "boll_down"
    category = "technical"
    description = "布林带下轨 (boll 因子的子列引用)"
    detail = (
        "数据来源：基于boll因子的计算结果。"
        "构造/计算方法：直接调用boll因子的compute方法，从中提取boll_lower列。"
        "经济含义：布林带下轨，即中轨减去两倍标准差，代表价格下方的支撑位。"
        "符号处理/解读：价格触及或跌破下轨视为超卖信号。"
        "缺失处理：若boll因子不可用或结果为空，返回NaN。"
        "使用场景/局限：布林带因子依赖boll因子的计算结果。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        try:
            boll_factor = FactorRegistry.get("boll")
        except ValueError:
            return pd.Series(dtype=float)
        if boll_factor is None:
            return pd.Series(dtype=float)
        result_df = boll_factor.compute(symbol, end_date=end_date, **kwargs)
        if result_df.empty:
            return pd.Series(dtype=float)
        return result_df['boll_lower']


@FactorRegistry.register("atr_6", aliases=["ATR6", "atr6"])
class ATR6Factor(FactorBase):
    name = "atr_6"
    category = "technical"
    description = "6日ATR"
    detail = (
        "数据来源：日线行情数据中的最高价（high）、最低价（low）、收盘价（close）。"
        "构造/计算方法：使用ATR公式计算6日平均真实波幅。"
        "经济含义：衡量过去6个交易日的平均价格波动幅度，反映短期波动性。"
        "符号处理/解读：数值越大，代表短期价格波动越剧烈。"
        "缺失处理：若数据不足6个交易日，返回NaN。"
        "使用场景/局限：适用于衡量短期波动风险，常用于止损设置和仓位管理。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = atr(df['high'], df['low'], df['close'], 6)
        return _trim_result(result, count)


@FactorRegistry.register("boll_width", aliases=["BOLL_WIDTH"])
class BollWidthFactor(FactorBase):
    name = "boll_width"
    category = "technical"
    description = "布林带宽度"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。"
        "构造/计算方法：计算布林带上下轨之差，即 (上轨 - 下轨) / 中轨 或绝对差值，窗口20日、标准差倍数2。"
        "经济含义：反映股价波动范围的大小，宽度越大说明波动越大。"
        "符号处理/解读：数值越大，布林带越宽，价格波动区间越大。"
        "缺失处理：若数据不足20个交易日，返回NaN。"
        "使用场景/局限：适用于识别价格波动率的扩张与收缩。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = boll_width(df['close'], window=20, num_std=2.0, relative=False)
        return _trim_result(result, count)


@FactorRegistry.register("vol_ratio", aliases=["VOL_RATIO"])
class VolRatioFactor(FactorBase):
    name = "vol_ratio"
    category = "technical"
    description = "成交量比率"
    detail = (
        "数据来源：日线行情数据中的成交量（volume）。"
        "构造/计算方法：计算当日成交量与5日成交量均值的比值。"
        "经济含义：衡量当前成交量相对于近期平均成交量的变化程度，反映量能变化。"
        "符号处理/解读：比值大于1表示放量，小于1表示缩量。"
        "缺失处理：若数据不足5个交易日，返回NaN。"
        "使用场景/局限：适用于捕捉放量突破或缩量调整信号。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        window = 5
        vol_ma = df['volume'].rolling(window=window).mean()
        result = safe_divide(df['volume'], vol_ma)
        return _trim_result(result, count)


@FactorRegistry.register("vwap", aliases=["VWAP"])
class VWAPFactor(FactorBase):
    name = "vwap"
    category = "technical"
    description = "成交量加权平均价"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）和成交量（volume）。"
        "构造/计算方法：计算20日成交金额之和除以20日成交量之和，即量加权平均价。"
        "经济含义：反映过去20日的平均成交价格水平，以成交量为权重。"
        "符号处理/解读：当前价格高于VWAP表示多头占优，低于VWAP表示空头占优。"
        "缺失处理：若数据不足20个交易日，返回NaN。"
        "使用场景/局限：适用于判断中期价格趋势方向和大资金成本中枢。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        window = 20
        cv = df['close'] * df['volume']
        vol_sum = df['volume'].rolling(window=window).sum()
        result = safe_divide(cv.rolling(window=window).sum(), vol_sum)
        return _trim_result(result, count)


@FactorRegistry.register("amount_ratio", aliases=["AMOUNT_RATIO"])
class AmountRatioFactor(FactorBase):
    name = "amount_ratio"
    category = "technical"
    description = "成交额比率"
    detail = (
        "数据来源：日线行情数据中的成交额（amount），若缺失则使用成交量（volume）。"
        "构造/计算方法：计算当日成交额（或成交量）与5日成交额均值的比值。"
        "经济含义：衡量当前资金成交额相对于近期平均水平的变化，反映资金活跃度的变化。"
        "符号处理/解读：比值大于1表示成交额放大，小于1表示成交额萎缩。"
        "缺失处理：若数据不足5个交易日或成交额与成交量均缺失，返回NaN。"
        "使用场景/局限：适用于判断资金进出力度，成交额缺失时自动降级为成交量。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        if "amount" not in df.columns:
            logger.warning("amount_ratio: 'amount' column missing, fallback to volume. symbol=%s", symbol)
            if "volume" not in df.columns:
                return pd.Series(dtype=float)
            vol_ma = df['volume'].rolling(window=5).mean()
            result = safe_divide(df['volume'], vol_ma)
        else:
            amount_ma = df['amount'].rolling(window=5).mean()
            result = safe_divide(df['amount'], amount_ma)
        return _trim_result(result, count)


# =============================================================================
# ROC变动速率（统一使用 indicators.roc）
# =============================================================================

@FactorRegistry.register("roc_6", aliases=["ROC6"])
class ROC6Factor(FactorBase):
    name = "roc_6"
    category = "technical"
    description = "6日变动速率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。"
        "构造/计算方法：计算 (当前收盘价 / 6日前收盘价 - 1) * 100，即6日变动速率。"
        "经济含义：衡量6个交易日以来的价格变化百分比，反映价格变动的速度和幅度。"
        "符号处理/解读：正值表示上涨，负值表示下跌；绝对值越大变动越剧烈。"
        "缺失处理：若数据不足7个交易日，返回NaN。"
        "使用场景/局限：适用于短期趋势强度判断，对极端值敏感。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df['close'], 6)
        return _trim_result(result, count)


@FactorRegistry.register("roc_10", aliases=["ROC_10"])
class ROC10Factor(FactorBase):
    name = "roc_10"
    category = "technical"
    description = "10日变动速率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。"
        "构造/计算方法：计算 (当前收盘价 / 10日前收盘价 - 1) * 100，即10日变动速率。"
        "经济含义：衡量10个交易日以来的价格变化百分比，反映价格变动的速度和幅度。"
        "符号处理/解读：正值表示上涨，负值表示下跌；绝对值越大变动越剧烈。"
        "缺失处理：若数据不足11个交易日，返回NaN。"
        "使用场景/局限：适用于短期趋势强度判断，对极端值敏感。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df['close'], 10)
        return _trim_result(result, count)


@FactorRegistry.register("roc_12", aliases=["ROC12"])
class ROC12Factor(FactorBase):
    name = "roc_12"
    category = "technical"
    description = "12日变动速率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。"
        "构造/计算方法：计算 (当前收盘价 / 12日前收盘价 - 1) * 100，即12日变动速率。"
        "经济含义：衡量12个交易日以来的价格变化百分比，反映价格变动的速度和幅度。"
        "符号处理/解读：正值表示上涨，负值表示下跌；绝对值越大变动越剧烈。"
        "缺失处理：若数据不足13个交易日，返回NaN。"
        "使用场景/局限：适用于短期趋势强度判断，对极端值敏感。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df['close'], 12)
        return _trim_result(result, count)


@FactorRegistry.register("roc_20", aliases=["ROC20"])
class ROC20Factor(FactorBase):
    name = "roc_20"
    category = "technical"
    description = "20日变动速率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。"
        "构造/计算方法：计算 (当前收盘价 / 20日前收盘价 - 1) * 100，即20日变动速率。"
        "经济含义：衡量20个交易日以来的价格变化百分比，反映价格变动的速度和幅度。"
        "符号处理/解读：正值表示上涨，负值表示下跌；绝对值越大变动越剧烈。"
        "缺失处理：若数据不足21个交易日，返回NaN。"
        "使用场景/局限：适用于中期趋势强度判断，对极端值敏感。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df['close'], 20)
        return _trim_result(result, count)


@FactorRegistry.register("roc_60", aliases=["ROC60"])
class ROC60Factor(FactorBase):
    name = "roc_60"
    category = "technical"
    description = "60日变动速率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。"
        "构造/计算方法：计算 (当前收盘价 / 60日前收盘价 - 1) * 100，即60日变动速率。"
        "经济含义：衡量60个交易日以来的价格变化百分比，反映价格变动的速度和幅度。"
        "符号处理/解读：正值表示上涨，负值表示下跌；绝对值越大变动越剧烈。"
        "缺失处理：若数据不足61个交易日，返回NaN。"
        "使用场景/局限：适用于中长期趋势强度判断，对极端值敏感。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df['close'], 60)
        return _trim_result(result, count)


@FactorRegistry.register("roc_120", aliases=["ROC120"])
class ROC120Factor(FactorBase):
    name = "roc_120"
    category = "technical"
    description = "120日变动速率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。"
        "构造/计算方法：计算 (当前收盘价 / 120日前收盘价 - 1) * 100，即120日变动速率。"
        "经济含义：衡量120个交易日以来的价格变化百分比，反映价格变动的速度和幅度。"
        "符号处理/解读：正值表示上涨，负值表示下跌；绝对值越大变动越剧烈。"
        "缺失处理：若数据不足121个交易日，返回NaN。"
        "使用场景/局限：适用于长期趋势强度判断，对极端值敏感。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = roc(df['close'], 120)
        return _trim_result(result, count)


# =============================================================================
# BIAS乖离率
# =============================================================================

@FactorRegistry.register("bias_5", aliases=["BIAS5"])
class BIAS5Factor(FactorBase):
    name = "bias_5"
    category = "technical"
    description = "5日乖离率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。"
        "构造/计算方法：计算 (收盘价 - 5日均线) / 5日均线 * 100。"
        "经济含义：衡量收盘价与5日均线之间的偏离程度，反映短期超买或超卖状态。"
        "符号处理/解读：正值表示价格在均线上方，负值表示在均线下方；绝对值越大偏离越严重。"
        "缺失处理：若数据不足5个交易日，返回NaN。"
        "使用场景/局限：适用于判断短期超买超卖，极端值预示可能回调或反弹。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma_val = ma(df['close'], 5)
        result = safe_divide(df['close'] - ma_val, ma_val) * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_10", aliases=["BIAS10"])
class BIAS10Factor(FactorBase):
    name = "bias_10"
    category = "technical"
    description = "10日乖离率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。"
        "构造/计算方法：计算 (收盘价 - 10日均线) / 10日均线 * 100。"
        "经济含义：衡量收盘价与10日均线之间的偏离程度，反映短期超买或超卖状态。"
        "符号处理/解读：正值表示价格在均线上方，负值表示在均线下方；绝对值越大偏离越严重。"
        "缺失处理：若数据不足10个交易日，返回NaN。"
        "使用场景/局限：适用于判断短期超买超卖，极端值预示可能回调或反弹。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma_val = ma(df['close'], 10)
        result = safe_divide(df['close'] - ma_val, ma_val) * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_20", aliases=["BIAS20"])
class BIAS20Factor(FactorBase):
    name = "bias_20"
    category = "technical"
    description = "20日乖离率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。"
        "构造/计算方法：计算 (收盘价 - 20日均线) / 20日均线 * 100。"
        "经济含义：衡量收盘价与20日均线之间的偏离程度，反映中期超买或超卖状态。"
        "符号处理/解读：正值表示价格在均线上方，负值表示在均线下方；绝对值越大偏离越严重。"
        "缺失处理：若数据不足20个交易日，返回NaN。"
        "使用场景/局限：适用于判断中期超买超卖，极端值预示可能回调或反弹。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma_val = ma(df['close'], 20)
        result = safe_divide(df['close'] - ma_val, ma_val) * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_60", aliases=["BIAS60"])
class BIAS60Factor(FactorBase):
    name = "bias_60"
    category = "technical"
    description = "60日乖离率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。"
        "构造/计算方法：计算 (收盘价 - 60日均线) / 60日均线 * 100。"
        "经济含义：衡量收盘价与60日均线之间的偏离程度，反映中期超买或超卖状态。"
        "符号处理/解读：正值表示价格在均线上方，负值表示在均线下方；绝对值越大偏离越严重。"
        "缺失处理：若数据不足60个交易日，返回NaN。"
        "使用场景/局限：适用于判断中期超买超卖，极端值预示可能回调或反弹。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma_val = ma(df['close'], 60)
        result = safe_divide(df['close'] - ma_val, ma_val) * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_6", aliases=["BIAS6"])
class BIAS6Factor(FactorBase):
    name = "bias_6"
    category = "technical"
    description = "6日乖离率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。"
        "构造/计算方法：计算 (收盘价 - 6日均线) / 6日均线 * 100。"
        "经济含义：衡量收盘价与6日均线之间的偏离程度，反映短期超买或超卖状态。"
        "符号处理/解读：正值表示价格在均线上方，负值表示在均线下方；绝对值越大偏离越严重。"
        "缺失处理：若数据不足6个交易日，返回NaN。"
        "使用场景/局限：适用于判断短期超买超卖，极端值预示可能回调或反弹。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma_val = ma(df['close'], 6)
        result = safe_divide(df['close'] - ma_val, ma_val) * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_12", aliases=["BIAS12"])
class BIAS12Factor(FactorBase):
    name = "bias_12"
    category = "technical"
    description = "12日乖离率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。"
        "构造/计算方法：计算 (收盘价 - 12日均线) / 12日均线 * 100。"
        "经济含义：衡量收盘价与12日均线之间的偏离程度，反映短期超买或超卖状态。"
        "符号处理/解读：正值表示价格在均线上方，负值表示在均线下方；绝对值越大偏离越严重。"
        "缺失处理：若数据不足12个交易日，返回NaN。"
        "使用场景/局限：适用于判断短期超买超卖，极端值预示可能回调或反弹。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma_val = ma(df['close'], 12)
        result = safe_divide(df['close'] - ma_val, ma_val) * 100
        return _trim_result(result, count)


@FactorRegistry.register("bias_24", aliases=["BIAS24"])
class BIAS24Factor(FactorBase):
    name = "bias_24"
    category = "technical"
    description = "24日乖离率"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。"
        "构造/计算方法：计算 (收盘价 - 24日均线) / 24日均线 * 100。"
        "经济含义：衡量收盘价与24日均线之间的偏离程度，反映中期超买或超卖状态。"
        "符号处理/解读：正值表示价格在均线上方，负值表示在均线下方；绝对值越大偏离越严重。"
        "缺失处理：若数据不足24个交易日，返回NaN。"
        "使用场景/局限：适用于判断中期超买超卖，极端值预示可能回调或反弹。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ma_val = ma(df['close'], 24)
        result = safe_divide(df['close'] - ma_val, ma_val) * 100
        return _trim_result(result, count)


# =============================================================================
# Momentum动量
# =============================================================================

@FactorRegistry.register("momentum_10", aliases=["MOMENTUM10"])
class Momentum10Factor(FactorBase):
    name = "momentum_10"
    category = "technical"
    description = "10日动量"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。"
        "构造/计算方法：计算当日收盘价与10交易日前收盘价的差值。"
        "经济含义：衡量过去10个交易日的绝对价格变化，反映短期动量。"
        "符号处理/解读：正值表示上涨趋势，负值表示下跌趋势。"
        "缺失处理：若数据不足11个交易日，返回NaN。"
        "使用场景/局限：适用于趋势跟踪策略，短期动量可能频繁反转。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        result = momentum(df['close'], 10)
        return _trim_result(result, count)


# =============================================================================
# EMAC 均线比值因子
# =============================================================================

@FactorRegistry.register("emac_5", aliases=["EMAC5"])
class EMAC5Factor(FactorBase):
    name = "emac_5"
    category = "technical"
    description = "收盘价与5日EMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。"
        "构造/计算方法：计算5日指数移动平均线（EMA5），再计算EMA5与当日收盘价的比值。"
        "经济含义：衡量当前收盘价相对于5日指数均线位置的比例关系，EMA赋予近期价格更大权重。"
        "符号处理/解读：比值大于1表示均线高于收盘价，小于1表示均线低于收盘价。"
        "缺失处理：若前5个交易日数据不足，返回NaN。"
        "使用场景/局限：相比于SMA，EMA对价格变化反应更灵敏，适用于趋势跟踪。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ema5 = df['close'].ewm(span=5, adjust=False).mean()
        result = safe_divide(ema5, df['close'])
        return _trim_result(result, count)


@FactorRegistry.register("emac_10", aliases=["EMAC10"])
class EMAC10Factor(FactorBase):
    name = "emac_10"
    category = "technical"
    description = "收盘价与10日EMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。"
        "构造/计算方法：计算10日指数移动平均线（EMA10），再计算EMA10与当日收盘价的比值。"
        "经济含义：衡量当前收盘价相对于10日指数均线位置的比例关系，EMA赋予近期价格更大权重。"
        "符号处理/解读：比值大于1表示均线高于收盘价，小于1表示均线低于收盘价。"
        "缺失处理：若前10个交易日数据不足，返回NaN。"
        "使用场景/局限：相比于SMA，EMA对价格变化反应更灵敏，适用于趋势跟踪。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ema10 = df['close'].ewm(span=10, adjust=False).mean()
        result = safe_divide(ema10, df['close'])
        return _trim_result(result, count)


@FactorRegistry.register("emac_12", aliases=["EMAC12"])
class EMAC12Factor(FactorBase):
    name = "emac_12"
    category = "technical"
    description = "收盘价与12日EMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。"
        "构造/计算方法：计算12日指数移动平均线（EMA12），再计算EMA12与当日收盘价的比值。"
        "经济含义：衡量当前收盘价相对于12日指数均线位置的比例关系，EMA赋予近期价格更大权重。"
        "符号处理/解读：比值大于1表示均线高于收盘价，小于1表示均线低于收盘价。"
        "缺失处理：若前12个交易日数据不足，返回NaN。"
        "使用场景/局限：相比于SMA，EMA对价格变化反应更灵敏，适用于趋势跟踪。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ema12 = df['close'].ewm(span=12, adjust=False).mean()
        result = safe_divide(ema12, df['close'])
        return _trim_result(result, count)


@FactorRegistry.register("emac_20", aliases=["EMAC20"])
class EMAC20Factor(FactorBase):
    name = "emac_20"
    category = "technical"
    description = "收盘价与20日EMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。"
        "构造/计算方法：计算20日指数移动平均线（EMA20），再计算EMA20与当日收盘价的比值。"
        "经济含义：衡量当前收盘价相对于20日指数均线位置的比例关系，EMA赋予近期价格更大权重。"
        "符号处理/解读：比值大于1表示均线高于收盘价，小于1表示均线低于收盘价。"
        "缺失处理：若前20个交易日数据不足，返回NaN。"
        "使用场景/局限：相比于SMA，EMA对价格变化反应更灵敏，适用于趋势跟踪。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ema20 = df['close'].ewm(span=20, adjust=False).mean()
        result = safe_divide(ema20, df['close'])
        return _trim_result(result, count)


@FactorRegistry.register("emac_26", aliases=["EMAC26"])
class EMAC26Factor(FactorBase):
    name = "emac_26"
    category = "technical"
    description = "收盘价与26日EMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。"
        "构造/计算方法：计算26日指数移动平均线（EMA26），再计算EMA26与当日收盘价的比值。"
        "经济含义：衡量当前收盘价相对于26日指数均线位置的比例关系，EMA赋予近期价格更大权重。"
        "符号处理/解读：比值大于1表示均线高于收盘价，小于1表示均线低于收盘价。"
        "缺失处理：若前26个交易日数据不足，返回NaN。"
        "使用场景/局限：相比于SMA，EMA对价格变化反应更灵敏，适用于趋势跟踪。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ema26 = df['close'].ewm(span=26, adjust=False).mean()
        result = safe_divide(ema26, df['close'])
        return _trim_result(result, count)


@FactorRegistry.register("emac_120", aliases=["EMAC120"])
class EMAC120Factor(FactorBase):
    name = "emac_120"
    category = "technical"
    description = "收盘价与120日EMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。"
        "构造/计算方法：计算120日指数移动平均线（EMA120），再计算EMA120与当日收盘价的比值。"
        "经济含义：衡量当前收盘价相对于120日指数均线位置的比例关系，EMA赋予近期价格更大权重。"
        "符号处理/解读：比值大于1表示均线高于收盘价，小于1表示均线低于收盘价。"
        "缺失处理：若前120个交易日数据不足，返回NaN。"
        "使用场景/局限：相比于SMA，EMA对价格变化反应更灵敏，适用于趋势跟踪。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ema120 = df['close'].ewm(span=120, adjust=False).mean()
        result = safe_divide(ema120, df['close'])
        return _trim_result(result, count)


@FactorRegistry.register("emac_60", aliases=["EMAC60"])
class EMAC60Factor(FactorBase):
    name = "emac_60"
    category = "technical"
    description = "收盘价与60日EMA的比值"
    detail = (
        "数据来源：日线行情数据中的收盘价（close），复权方式为前复权（qfq）。"
        "构造/计算方法：计算60日指数移动平均线（EMA60），再计算EMA60与当日收盘价的比值。"
        "经济含义：衡量当前收盘价相对于60日指数均线位置的比例关系，EMA赋予近期价格更大权重。"
        "符号处理/解读：比值大于1表示均线高于收盘价，小于1表示均线低于收盘价。"
        "缺失处理：若前60个交易日数据不足，返回NaN。"
        "使用场景/局限：相比于SMA，EMA对价格变化反应更灵敏，适用于趋势跟踪。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        ema60 = df['close'].ewm(span=60, adjust=False).mean()
        result = safe_divide(ema60, df['close'])
        return _trim_result(result, count)


# =============================================================================
# MACDC MACD柱状图变化
# =============================================================================

@FactorRegistry.register("macdc", aliases=["MACDC"])
class MACDCFactor(FactorBase):
    name = "macdc"
    category = "technical"
    description = "MACD柱状图 / 收盘价 (商业平台标准)"
    detail = (
        "数据来源：日线行情数据中的收盘价（close）。"
        "构造/计算方法：计算MACD柱状线（DIF-DEA），再除以当日收盘价进行标准化。"
        "经济含义：标准化后的MACD柱状图，衡量短期与长期指数均线差值的相对大小。"
        "符号处理/解读：正值表示DIF在DEA上方（多头），负值表示DIF在DEA下方（空头）。"
        "缺失处理：若数据不足26个交易日（EMA计算所需），返回NaN。"
        "使用场景/局限：商业平台标准因子，适用于判断多空力量对比和背离信号。"
    )

    def compute(self, symbol: str, end_date: Optional[str] = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + 50, 250) if count else 250
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=fetch_count, adjust="qfq")
        if df.empty:
            return pd.Series(dtype=float)
        dif, dea, hist = macd(df['close'])
        result = safe_divide(hist, df['close'])
        return _trim_result(result, count)
