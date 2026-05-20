"""
动量因子模块

本文件汇总了与价格动量和趋势相关的因子，category="momentum"。

包含的子类别：
- Aroon 指标：识别趋势变化和强度
- 梅斯线（MASS）：衡量趋势反转的可能性
- 截面排名：相对强弱比较
- CCI 顺势指标：识别超买超卖
- CR 指标：中间意愿指标
- BBI 多空指标：判断多空力量
- 力道指标：衡量买卖力量
- 价格位置：当前价格在历史区间的位置
- 线性回归斜率：识别趋势方向
- 价量趋势：结合价格和成交量的动量
- 量价因子：成交量驱动的动量
- TRIX：三重指数平滑移动平均

共性数据与使用注意：
- 所有因子均基于前复权的日K线OHLCV数据
- 动量类因子通常具有趋势跟踪特性，适合与均值回归因子组合使用
- 参数敏感性较高，需要针对不同市场环境进行调整
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..core.utils import safe_divide
from ..factor_batch._group_rolling import (
    pct_change,
    rolling_argmax,
    rolling_argmin,
    rolling_ewm,
    rolling_mean,
    rolling_rank,
    rolling_slope,
    rolling_sum,
    shift,
)
from .base import Factor, FactorRegistry
from .compute_fallback_factor import (
    PHASE1_CLOSE_VOL,
    PHASE1_OHLC,
    PHASE1_OHLC_VOL,
)


def _group_rolling_mad(
    values: np.ndarray, group_labels: np.ndarray, window: int
) -> np.ndarray:
    """Group-aware rolling mean absolute deviation."""
    result = np.full(len(values), np.nan)
    unique_groups = np.unique(group_labels)
    for grp in unique_groups:
        mask = group_labels == grp
        v = values[mask]
        n = len(v)
        if n < window:
            continue
        mask_positions = np.where(mask)[0]
        for j in range(window - 1, n):
            w = v[j - window + 1 : j + 1]
            if np.any(np.isnan(w)):
                continue
            mean_w = np.mean(w)
            result[mask_positions[j]] = np.mean(np.abs(w - mean_w))
    return result


# =============================================================================
# Aroon指标
# =============================================================================


@FactorRegistry.register("aroon_up_25", aliases=["AROON_UP_25", "aroon_up_25"])
class AroonUp25Factor(Factor):
    name = "aroon_up_25"
    category = "momentum"
    description = "Aroon指标上轨，N=25"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（high）\n"
        "构造/计算方法：\n"
        "1. AroonUp(N=25): = ((N - 距上次最高价天数) / N) × 100\n"
        "2. 遍历窗口内数据，找到最高价对应的索引位置\n"
        "3. DaysSinceHigh = 窗口长度 - 最高价索引\n"
        "4. AroonUp = (N - DaysSinceHigh) / N × 100\n"
        "注：本实现使用 df['high'].rolling().apply(lambda x: (N-1)-np.argmax(x))\n"
        "经济含义：衡量价格创25日新高的速度，数值越高上升趋势越强\n"
        "符号处理/解读：数值越大表示趋势越强，通常大于70视为趋势确认\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：趋势跟踪指标，震荡市中易产生虚假信号\n"
    )
    inputs = {"high": ("ohlcv", "high", "qfq")}
    params = {"window": 25}

    def evaluate(self, ctx):
        return (
            rolling_argmax(ctx["high"], ctx.group_labels, self.params["window"]).values
            / self.params["window"]
            * 100
        )


@FactorRegistry.register("aroon_down_25", aliases=["AROON_DOWN_25", "aroon_down_25"])
class AroonDown25Factor(Factor):
    name = "aroon_down_25"
    category = "momentum"
    description = "Aroon指标下轨，N=25"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（low）\n"
        "构造/计算方法：\n"
        "1. AroonDown(N=25): = ((N - 距上次最低价天数) / N) × 100\n"
        "2. 遍历窗口内数据，找到最低价对应的索引位置\n"
        "3. DaysSinceLow = 窗口长度 - 最低价索引\n"
        "4. AroonDown = (N - DaysSinceLow) / N × 100\n"
        "注：本实现使用 df['low'].rolling().apply(lambda x: (N-1)-np.argmin(x))\n"
        "经济含义：衡量价格创25日新低的速度，数值越高下降趋势越强\n"
        "符号处理/解读：数值越大表示下跌趋势越明确，需结合上轨综合判断\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：趋势跟踪指标，震荡市中易产生虚假信号\n"
    )
    inputs = {"low": ("ohlcv", "low", "qfq")}
    params = {"window": 25}

    def evaluate(self, ctx):
        return (
            rolling_argmin(ctx["low"], ctx.group_labels, self.params["window"]).values
            / self.params["window"]
            * 100
        )


# =============================================================================
# 梅斯线
# =============================================================================


@FactorRegistry.register("mass", aliases=["MASS"])
class MASSFactor(Factor):
    name = "mass"
    category = "momentum"
    description = "梅斯线 = MASS(N1=9, N2=9, M=25)"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（high、low）\n"
        "构造/计算方法：\n"
        "1. 波幅 = High - Low\n"
        "2. EMA1 = EMA(波幅, span=9)\n"
        "3. EMA2 = EMA(波幅, span=9)  — EMA(EMA(波幅,9),9)\n"
        "4. 比值 = EMA1 / EMA2\n"
        "5. MASS = Σ比值 (25日滚动求和)\n"
        "公式：MASS = Σ(EMA(High-Low, 9) / EMA(EMA(High-Low, 9), 9), 25)\n"
        "经济含义：衡量价格波动区间是否急剧放大，用于识别潜在的趋势反转\n"
        "符号处理/解读：MASS值急剧升高（突破27）预示反转可能，高位回落为确认信号\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：反转预警指标，误报率较高，需结合其他指标确认\n"
    )
    inputs = {"high": ("ohlcv", "high", "qfq"), "low": ("ohlcv", "low", "qfq")}
    params = {"n1": 9, "n2": 9, "m": 25}

    def evaluate(self, ctx):
        gl = ctx.group_labels
        hl_diff = ctx["high"] - ctx["low"]
        ema1 = rolling_ewm(hl_diff, gl, self.params["n1"]).values
        ema2 = rolling_ewm(ema1, gl, self.params["n2"]).values
        ratio = safe_divide(ema1, ema2, fill_value=0)
        return rolling_sum(ratio, gl, self.params["m"]).values


# =============================================================================
# 排名
# =============================================================================


@FactorRegistry.register("rank_1m", aliases=["RANK_1M", "Rank1M"])
class Rank1mFactor(Factor):
    name = "rank_1m"
    category = "momentum"
    description = "截面排名：过去20日收益率在所有股票中的百分位"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取多只股票前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. 计算日收益率：Return_t = Close_t / Close_{t-1} - 1\n"
        "2. 滚动窗口N=20，计算窗口内每一日的收益率\n"
        "3. 对每个位置计算百分位排名：Rank = (x ≤ current) / len(x)\n"
        "4. 返回百分位排名（0~1之间）\n"
        "注：本实现使用 rolling().apply(_rank_percentile, raw=True)\n"
        "经济含义：衡量当前收益率在自身历史分布中的相对位置，反映动量强度\n"
        "符号处理/解读：百分位值越高表示当前动量处于历史偏强位置，越高越偏好\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：时序排名因子，适合多因子模型中作为动量子信号\n"
    )
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"window": 20}

    def evaluate(self, ctx):
        window = self.params["window"]
        close = ctx["close"]
        gl = ctx.group_labels
        shifted = shift(close, gl, window).values
        ret_20d = close / shifted - 1
        dates = ctx.get_field("__date__")
        if dates is not None:
            result = np.full(len(ret_20d), np.nan)
            unique_dates = np.unique(dates)
            for d in unique_dates:
                mask = dates == d
                r = ret_20d[mask]
                valid = ~np.isnan(r)
                if valid.sum() < 2:
                    continue
                temp = r[valid].argsort()
                ranks = np.empty_like(temp, dtype=float)
                ranks[temp] = np.arange(1, len(temp) + 1)
                pct = ranks / len(temp)
                result[mask][valid] = 1.0 - pct
            return result
        return ret_20d

    def compute_batch(
        self, symbols: list[str], end_date: str | None = None, **kwargs
    ) -> pd.DataFrame:
        """批量计算横截面排名（保持原有 API）。"""
        count = kwargs.get("count", 250)
        fetch_count = max(count + 50, 300)
        df = self.data_source.get_stock_daily(
            symbols, start_date=None, end_date=end_date, count=fetch_count
        )
        if isinstance(df, dict):
            dfs = [
                v for v in df.values() if isinstance(v, pd.DataFrame) and not v.empty
            ]
            daily = pd.concat(dfs) if dfs else pd.DataFrame()
        else:
            daily = df if isinstance(df, pd.DataFrame) else pd.DataFrame()
        if daily.empty:
            return pd.DataFrame()
        daily = daily.sort_values(["symbol", "date"]).reset_index(drop=True)
        daily["_ret_20d"] = daily.groupby("symbol")["close"].transform(
            lambda x: x.pct_change(20)
        )
        max_date = daily["date"].max()
        target = daily[daily["date"] == max_date].copy()
        if target.empty:
            return pd.DataFrame()
        target["_rank"] = target["_ret_20d"].rank(pct=True, ascending=True)
        target["_rank"] = 1 - target["_rank"]
        rank_dict = dict(zip(target["symbol"], target["_rank"]))
        result = pd.DataFrame(
            [rank_dict], index=[pd.Timestamp(end_date)] if end_date else [max_date]
        )
        return result

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        raise NotImplementedError(
            "Rank1M 需要横截面排名，单只股票无法计算。"
            " 请使用 compute_batch(symbols=[...]) 获取全市场横截面排名。"
            " 公式: 1 − cross_sectional_percentile_rank(close/close.shift(20) − 1)"
        )


# =============================================================================
# CCI 顺势指标
# =============================================================================


@FactorRegistry.register("cci_10", aliases=["CCI10"])
class CCI10Factor(Factor):
    name = "cci_10"
    category = "momentum"
    description = "10日顺势指标"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（high、low、close）\n"
        "构造/计算方法：\n"
        "1. 典型价 TP = (High + Low + Close) / 3\n"
        "2. 移动平均 SMA(TP, N)，N=10\n"
        "3. 平均绝对偏差 MAD = Σ|TPᵢ - SMA| / N\n"
        "4. CCI = (TP - SMA) / (0.015 × MAD)\n"
        "注：本实现调用 indicators.cci(df['high'], df['low'], df['close'], 10)\n"
        "经济含义：衡量股价相对其统计常态范围的偏离程度，识别超买超卖\n"
        "符号处理/解读：+100以上为超买区，-100以下为超卖区；值越高动量越强\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：震荡行情中反转信号有效，趋势行情中易钝化\n"
    )
    inputs = PHASE1_OHLC
    params = {"window": 10}

    def evaluate(self, ctx):
        w = self.params["window"]
        gl = ctx.group_labels
        tp = (ctx["high"] + ctx["low"] + ctx["close"]) / 3.0
        sma = rolling_mean(tp, gl, w).values
        mad = _group_rolling_mad(tp, gl, w)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = (tp - sma) / (0.015 * mad)
        result[~np.isfinite(result)] = np.nan
        return result


@FactorRegistry.register("cci_15", aliases=["CCI15"])
class CCI15Factor(Factor):
    name = "cci_15"
    category = "momentum"
    description = "15日顺势指标"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（high、low、close）\n"
        "构造/计算方法：\n"
        "1. 典型价 TP = (High + Low + Close) / 3\n"
        "2. 移动平均 SMA(TP, N)，N=15\n"
        "3. 平均绝对偏差 MAD = Σ|TPᵢ - SMA| / N\n"
        "4. CCI = (TP - SMA) / (0.015 × MAD)\n"
        "注：本实现调用 indicators.cci(df['high'], df['low'], df['close'], 15)\n"
        "经济含义：衡量股价相对其统计常态范围的偏离程度，识别超买超卖\n"
        "符号处理/解读：+100以上为超买区，-100以下为超卖区；值越高动量越强\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：震荡行情中反转信号有效，趋势行情中易钝化\n"
    )
    inputs = PHASE1_OHLC
    params = {"window": 15}

    def evaluate(self, ctx):
        w = self.params["window"]
        gl = ctx.group_labels
        tp = (ctx["high"] + ctx["low"] + ctx["close"]) / 3.0
        sma = rolling_mean(tp, gl, w).values
        mad = _group_rolling_mad(tp, gl, w)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = (tp - sma) / (0.015 * mad)
        result[~np.isfinite(result)] = np.nan
        return result


@FactorRegistry.register("cci_20", aliases=["CCI20"])
class CCI20Factor(Factor):
    name = "cci_20"
    category = "momentum"
    description = "20日顺势指标"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（high、low、close）\n"
        "构造/计算方法：\n"
        "1. 典型价 TP = (High + Low + Close) / 3\n"
        "2. 移动平均 SMA(TP, N)，N=20\n"
        "3. 平均绝对偏差 MAD = Σ|TPᵢ - SMA| / N\n"
        "4. CCI = (TP - SMA) / (0.015 × MAD)\n"
        "注：本实现调用 indicators.cci(df['high'], df['low'], df['close'], 20)\n"
        "经济含义：衡量股价相对其统计常态范围的偏离程度，识别超买超卖\n"
        "符号处理/解读：+100以上为超买区，-100以下为超卖区；值越高动量越强\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：震荡行情中反转信号有效，趋势行情中易钝化\n"
    )
    inputs = PHASE1_OHLC
    params = {"window": 20}

    def evaluate(self, ctx):
        w = self.params["window"]
        gl = ctx.group_labels
        tp = (ctx["high"] + ctx["low"] + ctx["close"]) / 3.0
        sma = rolling_mean(tp, gl, w).values
        mad = _group_rolling_mad(tp, gl, w)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = (tp - sma) / (0.015 * mad)
        result[~np.isfinite(result)] = np.nan
        return result


@FactorRegistry.register("cci_88", aliases=["CCI88"])
class CCI88Factor(Factor):
    name = "cci_88"
    category = "momentum"
    description = "88日顺势指标"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（high、low、close）\n"
        "构造/计算方法：\n"
        "1. 典型价 TP = (High + Low + Close) / 3\n"
        "2. 移动平均 SMA(TP, N)，N=88\n"
        "3. 平均绝对偏差 MAD = Σ|TPᵢ - SMA| / N\n"
        "4. CCI = (TP - SMA) / (0.015 × MAD)\n"
        "注：本实现调用 indicators.cci(df['high'], df['low'], df['close'], 88)\n"
        "经济含义：衡量股价相对其统计常态范围的偏离程度，识别超买超卖\n"
        "符号处理/解读：+100以上为超买区，-100以下为超卖区；值越高动量越强\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：长周期CCI，适合判断大级别超买超卖，信号较少但可靠性高\n"
    )
    inputs = PHASE1_OHLC
    params = {"window": 88}

    def evaluate(self, ctx):
        w = self.params["window"]
        gl = ctx.group_labels
        tp = (ctx["high"] + ctx["low"] + ctx["close"]) / 3.0
        sma = rolling_mean(tp, gl, w).values
        mad = _group_rolling_mad(tp, gl, w)
        with np.errstate(divide="ignore", invalid="ignore"):
            result = (tp - sma) / (0.015 * mad)
        result[~np.isfinite(result)] = np.nan
        return result


# =============================================================================
# CR20 指标
# =============================================================================


@FactorRegistry.register("cr_20", aliases=["CR20"])
class CR20Factor(Factor):
    name = "cr_20"
    category = "momentum"
    description = "CR指标，N=20"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（high、low）\n"
        "构造/计算方法：\n"
        "1. 中间价 MID = (High + Close_{t-1}) / 2（shift(1)获取昨日收盘）\n"
        "2. 上涨值 = max(High - MID, 0)\n"
        "3. 下跌值 = max(MID - Low, 0)\n"
        "4. CR(N=20) = Σ(上涨值) / Σ(下跌值) × 100\n"
        "注：本实现使用 (high + low).shift(1) / 2 计算中间价\n"
        "经济含义：中间意愿指标，反映多空双方主动性能量对比\n"
        "符号处理/解读：CR>100表示多头能量占优，CR<100表示空头能量占优\n"
        "缺失处理：下跌和为0时返回100，数据不足时返回空 float Series\n"
        "使用场景/局限：常与AR、BR指标配合使用，单一使用时可靠性较低\n"
    )
    inputs = {"high": ("ohlcv", "high", "qfq"), "low": ("ohlcv", "low", "qfq")}
    params = {"window": 20}

    def evaluate(self, ctx):
        n = self.params["window"]
        gl = ctx.group_labels
        prev_mid = shift(ctx["high"] + ctx["low"], gl, 1).values / 2.0
        rise = np.clip(ctx["high"] - prev_mid, 0.0, None)
        fall = np.clip(prev_mid - ctx["low"], 0.0, None)
        rise_sum = rolling_sum(rise, gl, n).values
        fall_sum = rolling_sum(fall, gl, n).values
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(fall_sum == 0.0, 100.0, rise_sum / fall_sum * 100.0)
        return result


# =============================================================================
# BBI动量
# =============================================================================


@FactorRegistry.register("bbic", aliases=["BBIC"])
class BBICFactor(Factor):
    name = "bbic"
    category = "momentum"
    description = "BBI动量"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. MA3 = SMA(Close, 3)\n"
        "2. MA6 = SMA(Close, 6)\n"
        "3. MA12 = SMA(Close, 12)\n"
        "4. MA24 = SMA(Close, 24)\n"
        "5. BBI = (MA3 + MA6 + MA12 + MA24) / 4\n"
        "6. BBIC = BBI / Close\n"
        "7. 截断至 [-20, 20]\n"
        "经济含义：多空指标，衡量价格相对于多周期均线综合水平的位置\n"
        "符号处理/解读：正值表示价格在BBI之上偏多，负值表示偏空；绝对值越大偏离越远\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：综合多周期均线信息，趋势行情中效果较好，震荡中信号频繁\n"
    )
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"windows": (3, 6, 12, 24)}

    def evaluate(self, ctx):
        gl = ctx.group_labels
        w3, w6, w12, w24 = self.params["windows"]
        ma3 = rolling_mean(ctx["close"], gl, w3).values
        ma6 = rolling_mean(ctx["close"], gl, w6).values
        ma12 = rolling_mean(ctx["close"], gl, w12).values
        ma24 = rolling_mean(ctx["close"], gl, w24).values
        bbi = (ma3 + ma6 + ma12 + ma24) / 4.0
        result = safe_divide(bbi, ctx["close"])
        return np.clip(result, -20.0, 20.0)


# =============================================================================
# 力道指标
# =============================================================================


@FactorRegistry.register("bear_power", aliases=["BEAR_POWER"])
class BearPowerFactor(Factor):
    name = "bear_power"
    category = "momentum"
    description = "空头力道"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（low、close）\n"
        "构造/计算方法：\n"
        "1. EMA13 = EMA(Close, span=13)\n"
        "2. BearPower = (Low - EMA13) / Close × 100\n"
        "注：本实现使用 (df['low'] - ema13) / df['close']\n"
        "经济含义：衡量空头打压力量，最低价显著低于EMA13表示空头占优\n"
        "符号处理/解读：负值且绝对值越大表示空头力量越强\n"
        "缺失处理：数据不足或分母为零时返回空 float Series\n"
        "使用场景/局限：作为多空力量对比的子信号，需与多头力道配合使用\n"
    )
    inputs = {"low": ("ohlcv", "low", "qfq"), "close": ("ohlcv", "close", "qfq")}
    params = {"span": 13}

    def evaluate(self, ctx):
        gl = ctx.group_labels
        ema13 = rolling_ewm(ctx["close"], gl, self.params["span"]).values
        with np.errstate(divide="ignore", invalid="ignore"):
            result = (ctx["low"] - ema13) / np.where(
                ctx["close"] == 0.0, np.nan, ctx["close"]
            )
        result[~np.isfinite(result)] = np.nan
        return result


@FactorRegistry.register("bull_power", aliases=["BULL_POWER"])
class BullPowerFactor(Factor):
    name = "bull_power"
    category = "momentum"
    description = "多头力道"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（high、close）\n"
        "构造/计算方法：\n"
        "1. EMA13 = EMA(Close, span=13)\n"
        "2. BullPower = (High - EMA13) / Close × 100\n"
        "注：本实现使用 (df['high'] - ema13) / df['close']\n"
        "经济含义：衡量多头拉升力量，最高价显著高于EMA13表示多头占优\n"
        "符号处理/解读：正值越大表示多头力量越强\n"
        "缺失处理：数据不足或分母为零时返回空 float Series\n"
        "使用场景/局限：作为多空力量对比的子信号，需与空头力道配合使用\n"
    )
    inputs = {"high": ("ohlcv", "high", "qfq"), "close": ("ohlcv", "close", "qfq")}
    params = {"span": 13}

    def evaluate(self, ctx):
        gl = ctx.group_labels
        ema13 = rolling_ewm(ctx["close"], gl, self.params["span"]).values
        with np.errstate(divide="ignore", invalid="ignore"):
            result = (ctx["high"] - ema13) / np.where(
                ctx["close"] == 0.0, np.nan, ctx["close"]
            )
        result[~np.isfinite(result)] = np.nan
        return result


# =============================================================================
# 价格位置因子
# =============================================================================


@FactorRegistry.register(
    "fifty_two_week_close_rank", aliases=["FIFTY_TWO_WEEK_CLOSE_RANK"]
)
class FiftyTwoWeekCloseRankFactor(Factor):
    name = "fifty_two_week_close_rank"
    category = "momentum"
    description = "当前价格在过去1年中的位置（百分位排名）"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. 滚动窗口 N = 250 日\n"
        "2. 对每个位置 current，计算窗口内历史价格 ≥ current 的比例\n"
        "3. PercentileRank = Σ(past ≥ current) / (N-1) × 100\n"
        "注：本实现使用 rolling(250).apply(_percentile_rank)，其中 past = x[:-1]\n"
        "经济含义：当前价格在过去52周历史区间中的百分位排名\n"
        "符号处理/解读：值越高表示价格处于历史相对高位，动量偏强\n"
        "缺失处理：窗口内数据不足时返回NaN，整体缺失返回空 float Series\n"
        "使用场景/局限：经典动量因子，趋势延续行情中效果突出\n"
    )
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"window": 250}

    def evaluate(self, ctx):
        w = self.params["window"]
        rank = rolling_rank(ctx["close"], ctx.group_labels, w).values
        return (rank - 1.0) / (w - 1.0) * 100.0


@FactorRegistry.register("price_1m", aliases=["PRICE_1M"])
class Price1mFactor(Factor):
    name = "price_1m"
    category = "momentum"
    description = "收盘价相对于过去1个月均值的偏离程度"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. MA21 = SMA(Close, 21)\n"
        "2. Price1m = Close / MA21 - 1\n"
        "注：21日约等于1个月交易日\n"
        "经济含义：衡量价格相对近1月均线的偏离比例，反映短期超买超卖\n"
        "符号处理/解读：正值表示价格在均线上方偏强，负值表示偏弱\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：短期动量因子，适合捕捉趋势加速和均值回归机会\n"
    )
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"window": 21}

    def evaluate(self, ctx):
        ma_21 = rolling_mean(ctx["close"], ctx.group_labels, self.params["window"]).values
        return safe_divide(ctx["close"], ma_21) - 1.0


@FactorRegistry.register("price_3m", aliases=["PRICE_3M"])
class Price3mFactor(Factor):
    name = "price_3m"
    category = "momentum"
    description = "收盘价相对于过去3个月均值的偏离程度"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. MA61 = SMA(Close, 61)\n"
        "2. Price3m = Close / MA61 - 1\n"
        "注：61日约等于3个月交易日\n"
        "经济含义：衡量价格相对近3月均线的偏离比例，反映中期超买超卖\n"
        "符号处理/解读：正值表示价格在均线上方偏强，负值表示偏弱\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：中期动量因子，适合跟踪中期趋势走势\n"
    )
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"window": 61}

    def evaluate(self, ctx):
        ma_61 = rolling_mean(ctx["close"], ctx.group_labels, self.params["window"]).values
        return safe_divide(ctx["close"], ma_61) - 1.0


@FactorRegistry.register("price_1y", aliases=["PRICE_1Y"])
class Price1yFactor(Factor):
    name = "price_1y"
    category = "momentum"
    description = "收盘价相对于过去1年均值的偏离程度"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. MA250 = SMA(Close, 250)\n"
        "2. Price1y = Close / MA250 - 1\n"
        "注：250日约等于1年交易日\n"
        "经济含义：衡量价格相对近1年均线的偏离比例，反映长期超买超卖\n"
        "符号处理/解读：正值表示价格在年线上方偏强，负值表示偏弱\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：长期动量因子，适合判断大级别趋势方向\n"
    )
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"window": 250}

    def evaluate(self, ctx):
        ma_250 = rolling_mean(ctx["close"], ctx.group_labels, self.params["window"]).values
        return safe_divide(ctx["close"], ma_250) - 1.0


# =============================================================================
# 线性回归斜率 (PLRC)
# =============================================================================


@FactorRegistry.register("plrc_6", aliases=["PLRC6"])
class Plrc6Factor(Factor):
    name = "plrc_6"
    category = "momentum"
    description = "6日收盘价格与日期线性回归系数"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. 对窗口内收盘价归一化：y = Close / mean(Close)\n"
        "2. 时间序列：t = [0, 1, 2, ..., n-1]，n=6\n"
        "3. 线性回归：y = α + β × t\n"
        "4. 返回斜率系数 β = Σ((tᵢ - mean(t))(yᵢ - mean(y))) / Σ((tᵢ - mean(t))²)\n"
        "注：本实现使用 np.polyfit(t, y, 1) 返回 [β, α]，取 coeffs[0]\n"
        "经济含义：衡量短期价格趋势的方向和斜率强度\n"
        "符号处理/解读：正值为上升趋势，负值为下降趋势；绝对值越大趋势越陡\n"
        "缺失处理：数据不足或均值接近零时返回NaN，整体缺失返回空 float Series\n"
        "使用场景/局限：对价格波动敏感，适合短线趋势判断\n"
    )
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"window": 6}

    def evaluate(self, ctx):
        w = self.params["window"]
        gl = ctx.group_labels
        raw_slope = rolling_slope(ctx["close"], gl, w).values
        wmean = rolling_mean(ctx["close"], gl, w).values
        with np.errstate(divide="ignore", invalid="ignore"):
            result = raw_slope / wmean
        result[np.abs(wmean) < 1e-10] = np.nan
        return result


@FactorRegistry.register("plrc_12", aliases=["PLRC12"])
class Plrc12Factor(Factor):
    name = "plrc_12"
    category = "momentum"
    description = "12日收盘价格与日期线性回归系数"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. 对窗口内收盘价归一化：y = Close / mean(Close)\n"
        "2. 时间序列：t = [0, 1, 2, ..., n-1]，n=12\n"
        "3. 线性回归：y = α + β × t\n"
        "4. 返回斜率系数 β = Σ((tᵢ - mean(t))(yᵢ - mean(y))) / Σ((tᵢ - mean(t))²)\n"
        "经济含义：衡量中期价格趋势的方向和斜率强度\n"
        "符号处理/解读：正值为上升趋势，负值为下降趋势；绝对值越大趋势越陡\n"
        "缺失处理：数据不足或均值接近零时返回NaN，整体缺失返回空 float Series\n"
        "使用场景/局限：比短期斜率更平滑，适合中期趋势跟踪\n"
    )
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"window": 12}

    def evaluate(self, ctx):
        w = self.params["window"]
        gl = ctx.group_labels
        raw_slope = rolling_slope(ctx["close"], gl, w).values
        wmean = rolling_mean(ctx["close"], gl, w).values
        with np.errstate(divide="ignore", invalid="ignore"):
            result = raw_slope / wmean
        result[np.abs(wmean) < 1e-10] = np.nan
        return result


@FactorRegistry.register("plrc_24", aliases=["PLRC24"])
class Plrc24Factor(Factor):
    name = "plrc_24"
    category = "momentum"
    description = "24日收盘价格与日期线性回归系数"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. 对窗口内收盘价归一化：y = Close / mean(Close)\n"
        "2. 时间序列：t = [0, 1, 2, ..., n-1]，n=24\n"
        "3. 线性回归：y = α + β × t\n"
        "4. 返回斜率系数 β = Σ((tᵢ - mean(t))(yᵢ - mean(y))) / Σ((tᵢ - mean(t))²)\n"
        "经济含义：衡量中长期价格趋势的方向和斜率强度\n"
        "符号处理/解读：正值为上升趋势，负值为下降趋势；绝对值越大趋势越陡\n"
        "缺失处理：数据不足或均值接近零时返回NaN，整体缺失返回空 float Series\n"
        "使用场景/局限：趋势稳定性高但滞后性大，适合中长期持有决策\n"
    )
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"window": 24}

    def evaluate(self, ctx):
        w = self.params["window"]
        gl = ctx.group_labels
        raw_slope = rolling_slope(ctx["close"], gl, w).values
        wmean = rolling_mean(ctx["close"], gl, w).values
        with np.errstate(divide="ignore", invalid="ignore"):
            result = raw_slope / wmean
        result[np.abs(wmean) < 1e-10] = np.nan
        return result


# =============================================================================
# 价量趋势 VPT
# =============================================================================


@FactorRegistry.register("single_day_vpt", aliases=["VPT"])
class SingleDayVPTFactor(Factor):
    name = "single_day_vpt"
    category = "momentum"
    description = "单日价量趋势"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close、volume）\n"
        "构造/计算方法：\n"
        "1. 日收益率 Return_t = Close_t / Close_{t-1} - 1\n"
        "2. VPT = Return_t × Volume_t\n"
        "注：本实现使用 df['close'].pct_change() * df['volume']\n"
        "经济含义：价量趋势指标，价格上涨伴随放量则正值较大，反映动量强度\n"
        "符号处理/解读：正值表示上涨有量能支撑，负值表示下跌有量能确认\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：单日波动大，通常需平滑处理后再做判断\n"
    )
    inputs = PHASE1_CLOSE_VOL
    params = {"period": 1}

    def evaluate(self, ctx):
        ret = pct_change(ctx["close"], ctx.group_labels, self.params["period"]).values
        return ret * ctx["volume"]


@FactorRegistry.register("single_day_vpt_6", aliases=["VPT6"])
class SingleDayVPT6Factor(Factor):
    name = "single_day_vpt_6"
    category = "momentum"
    description = "单日价量趋势6日均值"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close、volume）\n"
        "构造/计算方法：\n"
        "1. 日收益率 Return_t = Close_t / Close_{t-1} - 1\n"
        "2. 单日VPT = Return_t × Volume_t\n"
        "3. VPT_6 = SMA(VPT, 6)\n"
        "注：本实现使用 pct_change() * volume 后 rolling(6).mean()\n"
        "经济含义：平滑后的价量趋势，反映短期量价动量方向\n"
        "符号处理/解读：正值表示近期量价配合上涨，负值表示配合下跌\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：较单日VPT信号更稳定，适合短线动量跟踪\n"
    )
    inputs = PHASE1_CLOSE_VOL
    params = {"period": 1, "window": 6}

    def evaluate(self, ctx):
        gl = ctx.group_labels
        ret = pct_change(ctx["close"], gl, self.params["period"]).values
        vpt = ret * ctx["volume"]
        return rolling_mean(vpt, gl, self.params["window"]).values


@FactorRegistry.register("single_day_vpt_12", aliases=["VPT12"])
class SingleDayVPT12Factor(Factor):
    name = "single_day_vpt_12"
    category = "momentum"
    description = "单日价量趋势12均值"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close、volume）\n"
        "构造/计算方法：\n"
        "1. 日收益率 Return_t = Close_t / Close_{t-1} - 1\n"
        "2. 单日VPT = Return_t × Volume_t\n"
        "3. VPT_12 = SMA(VPT, 12)\n"
        "注：本实现使用 pct_change() * volume 后 rolling(12).mean()\n"
        "经济含义：平滑后的价量趋势，反映中期量价动量方向\n"
        "符号处理/解读：正值表示近期量价配合上涨，负值表示配合下跌\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：较6日VPT更平滑，适合中期趋势确认\n"
    )
    inputs = PHASE1_CLOSE_VOL
    params = {"period": 1, "window": 12}

    def evaluate(self, ctx):
        gl = ctx.group_labels
        ret = pct_change(ctx["close"], gl, self.params["period"]).values
        vpt = ret * ctx["volume"]
        return rolling_mean(vpt, gl, self.params["window"]).values


# =============================================================================
# 量价因子 Volume1M
# =============================================================================


@FactorRegistry.register("volume_1m", aliases=["VOLUME_1M"])
class Volume1MFactor(Factor):
    name = "volume_1m"
    category = "momentum"
    description = "当前交易量相比过去1个月日均交易量与过去20日日均收益率乘积"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close、volume）\n"
        "构造/计算方法：\n"
        "1. 日收益率 Return_t = Close_t / Close_{t-1} - 1\n"
        "2. 均量 Vol_MA = SMA(Volume, 20)\n"
        "3. 均收益 Ret_MA = SMA(Return, 20)\n"
        "4. Volume1M = (Volume / Vol_MA) × Ret_MA\n"
        "注：本实现使用 volume.rolling(20).mean() 和 pct_change().rolling(20).mean()\n"
        "经济含义：结合相对成交量与平均收益的乘积，衡量量价驱动的动量\n"
        "符号处理/解读：正值表示放量上涨动量强，负值表示放量下跌动量弱\n"
        "缺失处理：数据不足或缺失时返回空 float Series\n"
        "使用场景/局限：同时捕捉成交量和价格信息，适合识别趋势启动信号\n"
    )
    inputs = PHASE1_CLOSE_VOL
    params = {"window": 20}

    def evaluate(self, ctx):
        w = self.params["window"]
        gl = ctx.group_labels
        vol_ma = rolling_mean(ctx["volume"], gl, w).values
        ret = pct_change(ctx["close"], gl, 1).values
        ret_ma = rolling_mean(ret, gl, w).values
        return safe_divide(ctx["volume"], vol_ma) * ret_ma


# =============================================================================
# TRIX 终极指标
# =============================================================================


@FactorRegistry.register("trix_5", aliases=["TRIX5"])
class TRIX5Factor(Factor):
    name = "trix_5"
    category = "momentum"
    description = "5日终极指标TRIX"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. TR1 = EMA(Close, span=5)\n"
        "2. TR2 = EMA(TR1, span=5)\n"
        "3. TR3 = EMA(TR2, span=5)\n"
        "4. TRIX(5) = (TR3_t - TR3_{t-1}) / TR3_{t-1} × 100\n"
        "注：本实现使用 ewm(span=5) 三次平滑，分子为 tr3 - tr3.shift(1)\n"
        "经济含义：三重指数平滑消除短期噪声，衡量趋势加速度\n"
        "符号处理/解读：正值表示趋势加速向上，负值表示趋势加速向下\n"
        "缺失处理：分母接近零时返回NaN，数据不足返回空 float Series\n"
        "使用场景/局限：信号滞后但方向判断准确，适合趋势跟踪策略\n"
    )
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"span": 5}

    def evaluate(self, ctx):
        span = self.params["span"]
        gl = ctx.group_labels
        tr1 = rolling_ewm(ctx["close"], gl, span).values
        tr2 = rolling_ewm(tr1, gl, span).values
        tr3 = rolling_ewm(tr2, gl, span).values
        tr3_shift = shift(tr3, gl, 1).values
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(tr3_shift) < 1e-10,
                np.nan,
                (tr3 - tr3_shift) / tr3_shift * 100.0,
            )
        return result


@FactorRegistry.register("trix_10", aliases=["TRIX10"])
class TRIX10Factor(Factor):
    name = "trix_10"
    category = "momentum"
    description = "10日终极指标TRIX"
    detail = (
        "数据来源：从 self.data_source.get_stock_daily 获取前复权日K线（close）\n"
        "构造/计算方法：\n"
        "1. TR1 = EMA(Close, span=10)\n"
        "2. TR2 = EMA(TR1, span=10)\n"
        "3. TR3 = EMA(TR2, span=10)\n"
        "4. TRIX(10) = (TR3_t - TR3_{t-1}) / TR3_{t-1} × 100\n"
        "注：本实现使用 ewm(span=10) 三次平滑，分子为 tr3 - tr3.shift(1)\n"
        "经济含义：三重指数平滑消除短期噪声，衡量趋势加速度\n"
        "符号处理/解读：正值表示趋势加速向上，负值表示趋势加速向下\n"
        "缺失处理：分母接近零时返回NaN，数据不足返回空 float Series\n"
        "使用场景/局限：信号滞后但方向判断准确，适合趋势跟踪策略\n"
    )
    inputs = {"close": ("ohlcv", "close", "qfq")}
    params = {"span": 10}

    def evaluate(self, ctx):
        span = self.params["span"]
        gl = ctx.group_labels
        tr1 = rolling_ewm(ctx["close"], gl, span).values
        tr2 = rolling_ewm(tr1, gl, span).values
        tr3 = rolling_ewm(tr2, gl, span).values
        tr3_shift = shift(tr3, gl, 1).values
        with np.errstate(divide="ignore", invalid="ignore"):
            result = np.where(
                np.abs(tr3_shift) < 1e-10,
                np.nan,
                (tr3 - tr3_shift) / tr3_shift * 100.0,
            )
        return result


__all__ = [
    "AroonDown25Factor",
    "AroonUp25Factor",
    "BBICFactor",
    "BearPowerFactor",
    "BullPowerFactor",
    "CCI10Factor",
    "CCI15Factor",
    "CCI20Factor",
    "CCI88Factor",
    "CR20Factor",
    "FiftyTwoWeekCloseRankFactor",
    "MASSFactor",
    "Plrc6Factor",
    "Plrc12Factor",
    "Plrc24Factor",
    "Price1mFactor",
    "Price3mFactor",
    "Price1yFactor",
    "Rank1mFactor",
    "SingleDayVPTFactor",
    "SingleDayVPT6Factor",
    "SingleDayVPT12Factor",
    "TRIX5Factor",
    "TRIX10Factor",
    "Volume1MFactor",
]
