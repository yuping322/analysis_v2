"""
趋势效率因子

效率比率、KAMA偏离、均线排列等
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

try:
    from numba import njit

    _NUMBA_AVAILABLE = True
except ImportError:

    def njit(func=None, **_kwargs):
        """Identity decorator when numba unavailable."""
        if func is None:
            def decorator(f):
                return f

            return decorator
        return func

    _NUMBA_AVAILABLE = False

from ..core.config import WARMUP_MARGIN
from ..core.utils import trim_result as _trim_result
from .base import Factor, FactorRegistry
from .compute_fallback_factor import PHASE1_ANCHOR_CLOSE, ComputeFallbackFactor
from analysis_v2.factor_batch._group_rolling import rolling_mean, rolling_sum, shift
from analysis_v2.data._error import API_EXCEPTIONS, _MUST_RERAISE  # noqa: F401

logger = logging.getLogger(__name__)


@FactorRegistry.register("efficiency_ratio_20", aliases=["ER_20"])
class EfficiencyRatio20Factor(Factor):
    inputs = PHASE1_ANCHOR_CLOSE
    name = "efficiency_ratio_20"
    category = "technical"
    description = "20日趋势效率（1=完美单边趋势，0=纯震荡）"
    detail = (
        "数据来源：get_stock_daily（个股日线close，前复权）\n"
        "构造/计算方法：\n"
        "公式：Efficiency Ratio = |Close_t - Close_{t-n}| / Σ|C_j - C_{j-1}|，j从t-n+1到t\n"
        "其中 n=20，分子是n日内净变化，分母是n日内总波动（各日绝对收益之和）\n"
        "等价计算：ER = |price_change| / (sum of |daily_returns|)\n"
        "KAMA Ratio: KAMA = EMA(price, n, k)，其中 k = 2/(2+10)\n"
        '注：衡量价格变动的"效率"，比率越高说明趋势越明显\n'
        "经济含义：Kaufman效率比率，度量趋势的确定性；1=纯趋势，0=纯噪音\n"
        "符号处理/解读：取值[0,1]，>0.6通常认为趋势较强，<0.3为震荡\n"
        "缺失处理：数据不足20日时返回空Series\n"
        "使用场景/局限：用于过滤震荡市场、识别趋势行情；是KAMA自适应均线的核心输入"
    )

    def evaluate(self, ctx):
        close = ctx.close
        grp = ctx.group_labels
        price_change = np.abs(close - shift(close, grp, 20))
        daily_diff = np.abs(close - shift(close, grp, 1))
        total_movement = rolling_sum(daily_diff, grp, 20)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = price_change / (total_movement + 1e-12)
        return np.clip(out, 0, 1).astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        price_change = (df["close"] - df["close"].shift(20)).abs()
        total_movement = df["close"].diff().abs().rolling(window=20).sum()
        result = price_change / (total_movement + 1e-12)
        return _trim_result(result, count)


@FactorRegistry.register("kama_ratio_20", aliases=["KAMA_RATIO_20"])
class KAMARatio20Factor(ComputeFallbackFactor):
    inputs = PHASE1_ANCHOR_CLOSE
    name = "kama_ratio_20"
    category = "technical"
    description = "价格相对KAMA的偏离度"
    detail = (
        "数据来源：get_stock_daily（个股日线close，前复权）\n"
        "构造/计算方法：\n"
        "公式：KAMARatio = Close / KAMA(20) - 1\n"
        "KAMA计算步骤：\n"
        "1. Efficiency Ratio (ER) = |Close_t - Close_{t-n}| / Σ|C_j - C_{j-1}|\n"
        "2. Smooth Constant (SC) = ER × (2/(2+10) - 2/(2+30)) + 2/(2+30)\n"
        "   其中 fast=2/(2+2)=0.6667, slow=2/(2+30)=0.0645\n"
        "3. KAMA_t = KAMA_{t-1} + SC² × (Close_t - KAMA_{t-1})\n"
        "注：KAMA比普通MA更平滑、滞后更小，能自适应市场状态\n"
        "经济含义：价格相对于自适应趋势线的偏离百分比，衡量超买超卖状态\n"
        "符号处理/解读：正值表示价格在KAMA上方（趋势向上偏离），负值表示在下方\n"
        "缺失处理：数据不足20日时返回空Series\n"
        "使用场景/局限：用于趋势跟踪中的回调买入和偏离回归交易；KAMA比普通MA更平滑、滞后更小"
    )

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        kama = _kama(df["close"], 20)
        result = df["close"] / kama - 1
        return _trim_result(result, count)


@FactorRegistry.register("ma_multi_align", aliases=["MA_MULTI_ALIGN"])
class MAMultiAlignFactor(Factor):
    inputs = PHASE1_ANCHOR_CLOSE
    name = "ma_multi_align"
    category = "technical"
    description = "均线多头排列强度（5>10>20>60）"
    detail = (
        "数据来源：get_stock_daily（个股日线close，前复权）\n"
        "构造/计算方法：\n"
        "公式：Score = (I(MA5>MA10) + I(MA10>MA20) + I(MA20>MA60)) / 3\n"
        "均线计算：MA_n = (Close_t + Close_{t-1} + ... + Close_{t-n+1}) / n\n"
        "检查条件：MA5 > MA10 > MA20 > MA60（完美多头排列得1分）\n"
        "每个条件满足得1分，总分除以3归一化到[0,1]\n"
        "注：0表示完全空头排列(MA5<MA10<MA20<MA60)，1表示完美多头排列\n"
        "经济含义：短期均线在长期均线上方且依次排列的强度，代表多头排列程度\n"
        "符号处理/解读：1.0完美多头排列，0.0完全空头排列（MA5<MA10<MA20<MA60时得0分）\n"
        "缺失处理：均线计算需要足够数据，不足60日部分返回NaN\n"
        "使用场景/局限：用于判断中长期趋势的多空方向和强度，是趋势跟随策略的基础信号"
    )

    def evaluate(self, ctx):
        close = ctx.close
        grp = ctx.group_labels
        ma5 = rolling_mean(close, grp, 5)
        ma10 = rolling_mean(close, grp, 10)
        ma20 = rolling_mean(close, grp, 20)
        ma60 = rolling_mean(close, grp, 60)
        score = (
            (ma5 > ma10).astype(np.float64)
            + (ma10 > ma20).astype(np.float64)
            + (ma20 > ma60).astype(np.float64)
        ) / 3.0
        return score.astype(np.float32)

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        count = kwargs.get("count")
        fetch_count = max(count + WARMUP_MARGIN, 250) if count else 250
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        from ..indicators import ma

        ma5 = ma(df["close"], 5)
        ma10 = ma(df["close"], 10)
        ma20 = ma(df["close"], 20)
        ma60 = ma(df["close"], 60)

        score = pd.Series(0, index=df.index, dtype=float)
        score += (ma5 > ma10).astype(float)
        score += (ma10 > ma20).astype(float)
        score += (ma20 > ma60).astype(float)
        result = score / 3.0
        return _trim_result(result, count)


@njit
def _kama_numba(close_arr: np.ndarray, period: int) -> np.ndarray:
    n = len(close_arr)
    kama = np.full(n, np.nan)

    change = np.abs(close_arr[period:] - close_arr[: n - period])

    volatility = np.zeros(n)
    for i in range(1, n):
        volatility[i] = volatility[i - 1] + np.abs(close_arr[i] - close_arr[i - 1])
    vol_diff = volatility[period:] - volatility[: n - period]

    er = change / (vol_diff + 1e-12)
    fast_sc = 2.0 / 3.0
    slow_sc = 2.0 / 31.0
    smoothing = er * (fast_sc - slow_sc) + slow_sc
    smoothing_sq = smoothing * smoothing

    kama[period - 1] = close_arr[period - 1]
    for i in range(period, n):
        kama[i] = kama[i - 1] + smoothing_sq[i - period] * (close_arr[i] - kama[i - 1])

    return kama


def _kama(close: pd.Series, period: int = 20) -> pd.Series:
    """
    Kaufman Adaptive Moving Average (numba accelerated)
    """
    import logging

    logger = logging.getLogger(__name__)

    try:
        result = _kama_numba(close.values.astype(float), period)
        if not isinstance(result, np.ndarray) or result.size == 0:
            logger.debug(
                "KAMA: numba returned invalid result, using pure Python fallback"
            )
            result = _kama_python(close.values, period)
    except API_EXCEPTIONS as e:
        logger.debug("KAMA: numba unavailable: %s, using pure Python fallback", e)
        result = _kama_python(close.values, period)

    return pd.Series(result, index=close.index)


def _kama_python(close: np.ndarray, period: int) -> np.ndarray:
    """
    Pure Python fallback for KAMA when numba is unavailable.
    """
    n = len(close)
    kama = np.full(n, np.nan)

    change = np.abs(close[period:] - close[: n - period])

    volatility = np.zeros(n)
    for i in range(1, n):
        volatility[i] = volatility[i - 1] + np.abs(close[i] - close[i - 1])
    vol_diff = volatility[period:] - volatility[: n - period]

    er = change / (vol_diff + 1e-12)
    fast_sc = 2.0 / 3.0
    slow_sc = 2.0 / 31.0
    smoothing = er * (fast_sc - slow_sc) + slow_sc
    smoothing_sq = smoothing * smoothing

    kama[period - 1] = close[period - 1]
    for i in range(period, n):
        kama[i] = kama[i - 1] + smoothing_sq[i - period] * (close[i] - kama[i - 1])

    return kama
