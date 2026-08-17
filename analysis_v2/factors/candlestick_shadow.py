"""上下影线因子 (Candlestick Shadow Factor)。

参考: QuantsPlaybook/上下影线因子

通过 K 线的实体 (body) 与上下影线 (shadow) 几何关系度量买卖力量的相对强弱:
    - upper_shadow_ratio: 上影线长度 / 总长度 (K线料位)
    - lower_shadow_ratio: 下影线长度 / 总长度
    - shadow_imbalance: (下影 - 上影) / 总长度 — 正值表示买方占优

K线长度用总长 (high - low) 计; 实体 = |close - open|;
上影 = high - max(open, close); 下影 = min(open, close) - low。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import FactorBase, FactorRegistry

logger = __import__("logging").getLogger(__name__)


def _shadow_components(
    open_: pd.Series, high: pd.Series, low: pd.Series, close: pd.Series
) -> pd.DataFrame:
    """计算 K 线的上下影线、总长、实体长度。

    返回含 upper_shadow / lower_shadow / total_range / body 的 DataFrame。
    """
    o = open_.astype(float)
    h = high.astype(float)
    low_arr = low.astype(float)
    c = close.astype(float)

    total_range = (h - low_arr).replace(0, np.nan)
    body = (c - o).abs()
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - low_arr

    return pd.DataFrame(
        {
            "upper_shadow": upper,
            "lower_shadow": lower,
            "total_range": total_range,
            "body": body,
        }
    )


def _rolling_mean_ratio(
    numerator: pd.Series, total: pd.Series, window: int
) -> pd.Series:
    """滚动窗口内的 (sum(num) / sum(total)) 比例。

    要求窗口内 total 之和 > 0, 否则置 NaN。窗口含 NaN 的位置返回 NaN。
    """
    n = len(numerator)
    if n < window:
        return pd.Series(np.full(n, np.nan), index=numerator.index)
    num = numerator.where(total.notna(), 0.0)
    tot = total.where(total.notna(), 0.0)
    valid = total.notna().astype(float)

    num_sum = num.rolling(window=window, min_periods=window).sum()
    tot_sum = tot.rolling(window=window, min_periods=window).sum()
    valid_sum = valid.rolling(window=window, min_periods=window).sum()

    with np.errstate(divide="ignore", invalid="ignore"):
        out = num_sum / tot_sum
    return out.where(valid_sum >= window, np.nan)


def _shadow_imbalance(
    upper: pd.Series, lower: pd.Series, total: pd.Series, window: int
) -> pd.Series:
    """滚动窗口内 (sum(lower) - sum(upper)) / sum(total)。"""
    diff = lower - upper
    num = diff.where(total.notna(), 0.0)
    tot = total.where(total.notna(), 0.0)
    valid = total.notna().astype(float)

    num_sum = num.rolling(window=window, min_periods=window).sum()
    tot_sum = tot.rolling(window=window, min_periods=window).sum()
    valid_sum = valid.rolling(window=window, min_periods=window).sum()

    with np.errstate(divide="ignore", invalid="ignore"):
        imb = num_sum / tot_sum
    return imb.where(valid_sum >= window, np.nan)


# ══════════════════════════════════════════════════════════════════════════════
# upper_shadow_ratio — 上影线占比
# ══════════════════════════════════════════════════════════════════════════════


@FactorRegistry.register(
    "upper_shadow_ratio",
    aliases=["UPPER_SHADOW_RATIO", "upper_shadow", "上影线占比"],
)
class UpperShadowRatioFactor(FactorBase):
    """上影线占比因子 (10日窗口平均)。

    upper_shadow_ratio = (high - max(open, close)) / (high - low)
    factor = rolling_mean(upper_shadow_ratio, 10)

    经济含义：上影线越长, 越多空方在高位抛压, 比例越高越偏空。
    """

    name = "upper_shadow_ratio"
    category = "candlestick"
    description = "上影线占比 (10日滚动平均值)"
    detail = (
        "数据来源：OHLCV 日K线 (前复权)\n"
        "构造/计算方法：\n"
        "1. upper_shadow_t = high - max(open, close)\n"
        "2. ratio_t = upper_shadow_t / (high - low)\n"
        "3. factor = rolling_mean(ratio, 10)\n"
        "经济含义：上影线长表示日内多头冲击高位被空头打回, "
        "占比越高表示卖压越强, 偏空头信号\n"
        "缺失处理：数据不足 10 日返回空 Series; 总长为 0 的行情置 NaN\n"
        "使用场景：与成交量/动量因子低相关, 适合作为反转信号"
    )
    min_history = 12
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        """计算上影线占比因子序列。"""
        count = kwargs.get("count")
        fetch_count = max(count or 60, 60)

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        required = {"open", "high", "low", "close"}
        if not required.issubset(df.columns):
            return pd.Series(dtype=float)

        parts = _shadow_components(df["open"], df["high"], df["low"], df["close"])
        with np.errstate(divide="ignore", invalid="ignore"):
            daily_ratio = parts["upper_shadow"] / parts["total_range"]

        s = daily_ratio.rolling(window=10, min_periods=10).mean()
        s = s.rename("upper_shadow_ratio")
        if count is not None and len(s) > count:
            s = s.iloc[-count:]
        return s


# ══════════════════════════════════════════════════════════════════════════════
# lower_shadow_ratio — 下影线占比
# ══════════════════════════════════════════════════════════════════════════════


@FactorRegistry.register(
    "lower_shadow_ratio",
    aliases=["LOWER_SHADOW_RATIO", "lower_shadow", "下影线占比"],
)
class LowerShadowRatioFactor(FactorBase):
    """下影线占比因子 (10日窗口平均)。

    lower_shadow_ratio = (min(open, close) - low) / (high - low)
    factor = rolling_mean(lower_shadow_ratio, 10)

    经济含义：下影线越长, 越多空方在低位回补, 比例越高越偏多。
    """

    name = "lower_shadow_ratio"
    category = "candlestick"
    description = "下影线占比 (10日滚动平均值)"
    detail = (
        "数据来源：OHLCV 日K线 (前复权)\n"
        "构造/计算方法：\n"
        "1. lower_shadow_t = min(open, close) - low\n"
        "2. ratio_t = lower_shadow_t / (high - low)\n"
        "3. factor = rolling_mean(ratio, 10)\n"
        "经济含义：下影线长表示日内空头冲击低位被多头打回, "
        "占比越高表示买盘支撑越强, 偏多头信号\n"
        "缺失处理：数据不足 10 日返回空 Series; 总长为 0 的行情置 NaN\n"
        "使用场景：与上影线占比互为反向指标, 共同构造 shadow_imbalance"
    )
    min_history = 12
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        """计算下影线占比因子序列。"""
        count = kwargs.get("count")
        fetch_count = max(count or 60, 60)

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        required = {"open", "high", "low", "close"}
        if not required.issubset(df.columns):
            return pd.Series(dtype=float)

        parts = _shadow_components(df["open"], df["high"], df["low"], df["close"])
        with np.errstate(divide="ignore", invalid="ignore"):
            daily_ratio = parts["lower_shadow"] / parts["total_range"]

        s = daily_ratio.rolling(window=10, min_periods=10).mean()
        s = s.rename("lower_shadow_ratio")
        if count is not None and len(s) > count:
            s = s.iloc[-count:]
        return s


# ══════════════════════════════════════════════════════════════════════════════
# shadow_imbalance — 上下影线不平衡度
# ══════════════════════════════════════════════════════════════════════════════


@FactorRegistry.register(
    "shadow_imbalance",
    aliases=["SHADOW_IMBALANCE", "上下影线不平衡度"],
)
class ShadowImbalanceFactor(FactorBase):
    """上下影线不平衡度 (10日窗口累积比)。

    shadow_imbalance = (sum(lower) - sum(upper)) / sum(total_range)
    在10日内下影线总和减上影线总和, 再除以总长度。

    经济含义：正值 → 买盘在底部支撑 > 卖盘在顶部压制 → 偏多信号。
    """

    name = "shadow_imbalance"
    category = "candlestick"
    description = "上下影线不平衡度 (lower - upper) / range, 10d"
    detail = (
        "数据来源：OHLCV 日K线 (前复权)\n"
        "构造/计算方法：\n"
        "1. upper_t = high - max(open, close), lower_t = min(open, close) - low\n"
        "2. range_t = high - low\n"
        "3. shadow_imbalance = (Σlower - Σupper) / Σrange, 滚动 10 日\n"
        "经济含义：正值 (下影 > 上影) 表示多头低位支撑强于空头高位压制, "
        "买方占优; 负值表示卖方占优\n"
        "缺失处理：窗口内任何一根 K 线缺失则全窗口置 NaN; 数据不足 10 日返回空 Series\n"
        "使用场景：作为反转/动量方向判定辅助信号, 与 body_ratio 互补"
    )
    min_history = 12
    error_policy = "tolerant"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        """计算上下影线不平衡度因子序列。"""
        count = kwargs.get("count")
        fetch_count = max(count or 60, 60)

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=fetch_count, adjust="qfq"
        )
        if df.empty:
            return pd.Series(dtype=float)

        required = {"open", "high", "low", "close"}
        if not required.issubset(df.columns):
            return pd.Series(dtype=float)

        parts = _shadow_components(df["open"], df["high"], df["low"], df["close"])
        s = _shadow_imbalance(
            parts["upper_shadow"],
            parts["lower_shadow"],
            parts["total_range"],
            window=10,
        )
        s = s.rename("shadow_imbalance")
        if count is not None and len(s) > count:
            s = s.iloc[-count:]
        return s


__all__ = [
    "LowerShadowRatioFactor",
    "ShadowImbalanceFactor",
    "UpperShadowRatioFactor",
]
