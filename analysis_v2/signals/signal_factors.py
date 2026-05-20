"""
信号 → 截面因子桥接

将 signals/ 模块的离散信号事件转换为连续截面因子值，
使得信号强度可以直接通过 FactorAPI 用于选股排序。

设计思路:
    signals.detect() 输出离散事件: {date, type, direction, strength}
         ↓ 按日期聚合: buy=+strength, sell=-strength, 乘以 polarity
    SignalStrengthFactor.compute() → pd.Series(索引=日期)
         ↓ compute_batch 拼接
    DataFrame(索引=日期, 列=股票)  ← 标准截面因子面板
         ↓ FactorAPI
    选股排序、截面分析

向量化路径:
    对仅依赖 OHLCV 数据的简单信号（交叉、极值、突破类），
    直接基于 batch engine 函数实现 evaluate(ctx)，避免逐票逐日 fallback。

使用示例:
    from analysis_v2.factors import FactorAPI
    api = FactorAPI()
    result = api.get_factors(
        securities=["000001.SZ", "000002.SZ"],
        factors=["signal_ma_cross", "signal_rsi_ob_os"],
        end_date="2024-06-30",
    )
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import pandas as pd

from analysis_v2.factor_batch._group_rolling import (
    rolling_ewm_alpha,
    rolling_max,
    rolling_mean,
    rolling_min,
    rolling_std,
    rolling_sum,
    shift,
)
from analysis_v2.factor_batch.batch_vector_engine import (
    _cci_window,
    _kdj,
    _macd,
    _rsi,
)
from .divergence import MACDDivergenceSignal, RSIDivergenceSignal
from .multi_timeframe import (
    MTFBollingerSignal,
    MTFCrossSignal,
    MTFMACDSignal,
    MTFRSISignal,
)
from .support_resistance import ResistanceBreakSignal, SupportBounceSignal
from .trend_signals import ADXTrendSignal, AroonSignal, SuperTrendSignal
from .volume_signals import OBVDivergenceSignal

from analysis_v2.data._error import API_EXCEPTIONS
from analysis_v2.factors.base import Factor, FactorRegistry
from analysis_v2.factors.compute_fallback_factor import ComputeFallbackFactor

if TYPE_CHECKING:
    from analysis_v2.factors.context import DataContext

logger = logging.getLogger(__name__)


# ── 向量化辅助函数 ─────────────────────────────────────────────────
# ruff: noqa: PLR2004 (threshold values below match original signal parameters)


def _as_f64(arr):
    """安全转为 float64 数组。"""
    if isinstance(arr, np.ndarray):
        return arr.astype(np.float64, copy=False)
    return np.asarray(arr, dtype=np.float64)


def _cross_up_mask(a, b, prev_a, prev_b):
    """a 上穿 b 的布尔掩码。"""
    return (a > b) & (prev_a <= prev_b)


def _cross_down_mask(a, b, prev_a, prev_b):
    """a 下穿 b 的布尔掩码。"""
    return (a < b) & (prev_a >= prev_b)


def _cross_prev(a, gl):
    """per-group shift(1)，返回 float64 numpy 数组。"""
    return shift(a, gl, 1).to_numpy(dtype=np.float64, copy=False)


def _buy_polarity(value, polarity):
    """buy → +strength * polarity"""
    return value * polarity


def _sell_polarity(value, polarity):
    """sell → -strength * polarity"""
    return -value * polarity


# ── 向量化信号因子 ─────────────────────────────────────────────────
# 每类实现 evaluate(ctx)，直接操作 OHLCV numpy 数组 + group_labels。
# 输出语义与对应 SignalStrengthFactor.compute() 一致。


@FactorRegistry.register("signal_ma_cross")
class SignalMACrossFactor(Factor):
    """均线交叉信号因子（MA5╳MA20 SMA，向量化）"""

    name = "signal_ma_cross"
    category = "signal"
    description = "均线交叉信号强度因子（MA5/MA20 SMA）"
    detail = (
        "数据来源：OHLCV 日线(前复权) close\n"
        "构造/计算方法：计算快线 MA(5) 与慢线 MA(20)，上穿→+1，下穿→-1，无信号→NaN\n"
        "经济含义：金叉买入信号=正值，死叉卖出信号=负值；绝对值固定为1\n"
        "符号处理/解读：正值=均线金叉日，负值=死叉日\n"
        "缺失处理：MA未就绪日返回NaN\n"
        "使用场景/局限：稀疏事件因子（仅交叉日有值），适合于截面排序与其他因子融合"
    )
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "close": ("ohlcv", "close", "qfq"),
    }
    params: ClassVar[dict] = {"fast": 5, "slow": 20, "polarity": 1}

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        c = ctx["close"].astype(np.float64)
        gl = ctx.group_labels
        fast_ma = rolling_mean(c, gl, 5, 1).to_numpy(dtype=np.float64, copy=False)
        slow_ma = rolling_mean(c, gl, 20, 1).to_numpy(dtype=np.float64, copy=False)
        prev_fast = _cross_prev(fast_ma, gl)
        prev_slow = _cross_prev(slow_ma, gl)
        buy_mask = _cross_up_mask(fast_ma, slow_ma, prev_fast, prev_slow)
        sell_mask = _cross_down_mask(fast_ma, slow_ma, prev_fast, prev_slow)
        out = np.full(len(c), np.nan, dtype=np.float64)
        out[buy_mask] = 1.0
        out[sell_mask] = -1.0
        return out.astype(np.float32)


@FactorRegistry.register("signal_ema_cross")
class SignalEMACrossFactor(Factor):
    """EMA 交叉信号因子（EMA12╳EMA26，向量化）"""

    name = "signal_ema_cross"
    category = "signal"
    description = "EMA交叉信号强度因子（EMA12/EMA26）"
    detail = (
        "数据来源：OHLCV 日线(前复权) close\n"
        "构造/计算方法：计算快线 EMA(12) 与慢线 EMA(26)，上穿→+1，下穿→-1\n"
        "经济含义：金叉买入=正值，死叉卖出=负值\n"
        "符号处理/解读：正值=EMA金叉日，负值=EMA死叉日\n"
        "缺失处理：EMA未就绪日返回NaN\n"
        "使用场景/局限：稀疏事件因子，仅交叉日有值"
    )
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "close": ("ohlcv", "close", "qfq"),
    }
    params: ClassVar[dict] = {"fast": 12, "slow": 26, "polarity": 1}

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        c = ctx["close"].astype(np.float64)
        gl = ctx.group_labels
        alpha_fast = 2.0 / 13
        alpha_slow = 2.0 / 27
        fast_ema = rolling_ewm_alpha(c, gl, alpha_fast, 1).to_numpy(
            dtype=np.float64, copy=False
        )
        slow_ema = rolling_ewm_alpha(c, gl, alpha_slow, 1).to_numpy(
            dtype=np.float64, copy=False
        )
        prev_fast = _cross_prev(fast_ema, gl)
        prev_slow = _cross_prev(slow_ema, gl)
        buy_mask = _cross_up_mask(fast_ema, slow_ema, prev_fast, prev_slow)
        sell_mask = _cross_down_mask(fast_ema, slow_ema, prev_fast, prev_slow)
        out = np.full(len(c), np.nan, dtype=np.float64)
        out[buy_mask] = 1.0
        out[sell_mask] = -1.0
        return out.astype(np.float32)


@FactorRegistry.register("signal_macd_cross")
class SignalMACDCrossFactor(Factor):
    """MACD 交叉信号因子（DIF╳DEA，向量化）"""

    name = "signal_macd_cross"
    category = "signal"
    description = "MACD交叉信号强度因子（DIF/DEA）"
    detail = (
        "数据来源：OHLCV 日线(前复权) close\n"
        "构造/计算方法：计算 MACD(12,26,9) 的 DIF 与 DEA，上穿→+1，下穿→-1\n"
        "经济含义：DIF上穿DEA=MACD金叉买入，下穿=死叉卖出\n"
        "符号处理/解读：正值=金叉日，负值=死叉日\n"
        "缺失处理：指标未就绪日返回NaN\n"
        "使用场景/局限：稀疏事件因子，仅交叉日有值"
    )
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "close": ("ohlcv", "close", "qfq"),
    }
    params: ClassVar[dict] = {"fast": 12, "slow": 26, "signal_period": 9, "polarity": 1}

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        c = ctx["close"].astype(np.float64)
        gl = ctx.group_labels
        dif, dea, _ = _macd(c, gl)
        prev_dif = _cross_prev(dif, gl)
        prev_dea = _cross_prev(dea, gl)
        buy_mask = _cross_up_mask(dif, dea, prev_dif, prev_dea)
        sell_mask = _cross_down_mask(dif, dea, prev_dif, prev_dea)
        out = np.full(len(c), np.nan, dtype=np.float64)
        out[buy_mask] = 1.0
        out[sell_mask] = -1.0
        return out.astype(np.float32)


@FactorRegistry.register("signal_rsi_ob_os")
class SignalRSIOBOSFactor(Factor):
    """RSI 超买超卖信号因子（向量化）"""

    name = "signal_rsi_ob_os"
    category = "signal"
    description = "RSI超买超卖信号强度因子（RSI14/70/30）"
    detail = (
        "数据来源：OHLCV 日线(前复权) close\n"
        "构造/计算方法：RSI(14)≥70→超买(负值)，RSI≤30→超卖(正值)，极性=-1\n"
        "经济含义：超买=卖出信号，超卖=买入信号；强度与极端程度成正比\n"
        "符号处理/解读：正值=该日存在超买风险(应卖出)，负值=超卖机会(可买入)\n"
        "缺失处理：RSI未就绪或非极端区域返回NaN\n"
        "使用场景/局限：连续型因子（非仅交叉日），适合于每日截面排序"
    )
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "close": ("ohlcv", "close", "qfq"),
    }
    params: ClassVar[dict] = {
        "window": 14,
        "overbought": 70,
        "oversold": 30,
        "polarity": -1,
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        c = ctx["close"].astype(np.float64)
        gl = ctx.group_labels
        r = _rsi(c, gl, 14)
        out = np.full(len(c), np.nan, dtype=np.float64)
        ob_range = max(100.0 - 70, 1e-9)
        os_range = max(30.0, 1e-9)
        ob_mask = r >= 70
        os_mask = r <= 30
        out[ob_mask] = _sell_polarity((r[ob_mask] - 70) / ob_range, -1)
        out[os_mask] = _buy_polarity((30 - r[os_mask]) / os_range, -1)
        return out.astype(np.float32)


@FactorRegistry.register("signal_golden_cross")
class SignalGoldenCrossFactor(Factor):
    """金叉信号因子（EMA5╳EMA20，仅检测上穿，向量化）"""

    name = "signal_golden_cross"
    category = "signal"
    description = "金叉信号强度因子（EMA5/EMA20）"
    detail = (
        "数据来源：OHLCV 日线(前复权) close\n"
        "构造/计算方法：快线 EMA(5) 上穿慢线 EMA(20)→+1，否则 NaN\n"
        "经济含义：仅检测金叉(买入信号)，不检测死叉\n"
        "符号处理/解读：正值=金叉日，负值=无(NaN)\n"
        "缺失处理：EMA未就绪日返回NaN\n"
        "使用场景/局限：稀疏事件因子，仅金叉日有值"
    )
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "close": ("ohlcv", "close", "qfq"),
    }
    params: ClassVar[dict] = {"fast": 5, "slow": 20, "ma_type": "ema", "polarity": 1}

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        c = ctx["close"].astype(np.float64)
        gl = ctx.group_labels
        alpha_fast = 2.0 / 6  # span=5
        alpha_slow = 2.0 / 21  # span=20
        fast_line = rolling_ewm_alpha(c, gl, alpha_fast, 1).to_numpy(
            dtype=np.float64, copy=False
        )
        slow_line = rolling_ewm_alpha(c, gl, alpha_slow, 1).to_numpy(
            dtype=np.float64, copy=False
        )
        prev_fast = _cross_prev(fast_line, gl)
        prev_slow = _cross_prev(slow_line, gl)
        buy_mask = _cross_up_mask(fast_line, slow_line, prev_fast, prev_slow)
        out = np.full(len(c), np.nan, dtype=np.float64)
        out[buy_mask] = 1.0
        return out.astype(np.float32)


@FactorRegistry.register("signal_bias_extreme")
class SignalBIASExtremeFactor(Factor):
    """BIAS 极值信号因子（向量化）"""

    name = "signal_bias_extreme"
    category = "signal"
    description = "BIAS极值信号强度因子（BIAS6/5/-5）"
    detail = (
        "数据来源：OHLCV 日线(前复权) close\n"
        "构造/计算方法：BIAS=100*(close-MA(6))/MA(6)；BIAS≥5→超买卖出，BIAS≤-5→超卖买入\n"
        "经济含义：乖离率极值判断短期超买超卖\n"
        "符号处理/解读：正值=超买卖出信号，负值=超卖买入信号(极性=-1)\n"
        "缺失处理：MA未就绪或非极值区域返回NaN\n"
        "使用场景/局限：BIAS在极端行情中可偏离很大，强度受clip限制"
    )
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "close": ("ohlcv", "close", "qfq"),
    }
    params: ClassVar[dict] = {
        "window": 6,
        "overbought": 5,
        "oversold": -5,
        "polarity": -1,
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        c = ctx["close"].astype(np.float64)
        gl = ctx.group_labels
        ma6 = rolling_mean(c, gl, 6, 1).to_numpy(dtype=np.float64, copy=False)
        bias_val = np.where(ma6 != 0, 100.0 * (c - ma6) / ma6, np.nan)
        out = np.full(len(c), np.nan, dtype=np.float64)
        ob_mask = bias_val >= 5
        os_mask = bias_val <= -5
        out[ob_mask] = _sell_polarity(np.minimum((bias_val[ob_mask] - 5) / 10, 1.0), -1)
        out[os_mask] = _buy_polarity(np.minimum((-5 - bias_val[os_mask]) / 10, 1.0), -1)
        return out.astype(np.float32)


@FactorRegistry.register("signal_boll_break")
class SignalBollBreakFactor(Factor):
    """布林带突破信号因子（向量化）"""

    name = "signal_boll_break"
    category = "signal"
    description = "布林带突破信号强度因子（BOLL20/2）"
    detail = (
        "数据来源：OHLCV 日线(前复权) close\n"
        "构造/计算方法：MA20±2σ布林带；close>上轨→买入+strength，close<下轨→卖出-strength\n"
        "经济含义：突破上轨追涨，跌破下轨看跌\n"
        "符号处理/解读：正值=突破上轨买入强度，负值=跌破下轨卖出强度\n"
        "缺失处理：布林带未就绪返回NaN\n"
        "使用场景/局限：突破日有值，非突破日NaN，适合与其他因子融合"
    )
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "close": ("ohlcv", "close", "qfq"),
    }
    params: ClassVar[dict] = {"window": 20, "num_std": 2.0, "polarity": 1}

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        c = ctx["close"].astype(np.float64)
        gl = ctx.group_labels
        mid = rolling_mean(c, gl, 20, 1).to_numpy(dtype=np.float64, copy=False)
        std = rolling_std(c, gl, 20, 2).to_numpy(dtype=np.float64, copy=False)
        upper = mid + 2.0 * std
        lower = mid - 2.0 * std
        out = np.full(len(c), np.nan, dtype=np.float64)
        up_mask = c > upper
        down_mask = c < lower
        out[up_mask] = _buy_polarity((c[up_mask] - upper[up_mask]) / upper[up_mask], 1)
        out[down_mask] = _sell_polarity(
            (lower[down_mask] - c[down_mask]) / lower[down_mask], 1
        )
        return out.astype(np.float32)


@FactorRegistry.register("signal_kdj_ob_os")
class SignalKDJOBOSFactor(Factor):
    """KDJ 超买超卖信号因子（向量化）"""

    name = "signal_kdj_ob_os"
    category = "signal"
    description = "KDJ超买超卖信号强度因子（KDJ9/3/3/80/20）"
    detail = (
        "数据来源：OHLCV 日线(前复权) close, high, low\n"
        "构造/计算方法：KDJ(9,3,3)；K上穿D(金叉)且K<20→+1，K>80死叉→-1；J>100→-0.8，J<0→+0.8\n"
        "经济含义：超卖金叉=强买入，超买死叉=强卖出；J极值辅助判断\n"
        "符号处理/解读：正值=买入信号，负值=卖出信号(极性=-1)\n"
        "缺失处理：KDJ未就绪返回NaN\n"
        "使用场景/局限：稀疏事件因子，信号日有值"
    )
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
    }
    params: ClassVar[dict] = {
        "n": 9,
        "m1": 3,
        "m2": 3,
        "overbought": 80,
        "oversold": 20,
        "polarity": -1,
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        h = ctx["high"].astype(np.float64)
        lo = ctx["low"].astype(np.float64)
        c = ctx["close"].astype(np.float64)
        gl = ctx.group_labels
        k, d, j = _kdj(h, lo, c, gl, n=9)
        prev_k = _cross_prev(k, gl)
        prev_d = _cross_prev(d, gl)
        n = len(c)
        out = np.full(n, np.nan, dtype=np.float64)
        gc_mask = (k > d) & (prev_k <= prev_d)
        dc_mask = (k < d) & (prev_k >= prev_d)
        gc_low = gc_mask & (k < 20)
        gc_other = gc_mask & ~gc_low
        dc_high = dc_mask & (k > 80)
        dc_other = dc_mask & ~dc_high
        out[gc_low] = _buy_polarity(1.0, -1)
        out[gc_other] = _buy_polarity(0.6, -1)
        out[dc_high] = _sell_polarity(1.0, -1)
        out[dc_other] = _sell_polarity(0.6, -1)
        j_over = j > 100
        j_under = j < 0
        out[j_over] = _sell_polarity(0.8, -1)
        out[j_under] = _buy_polarity(0.8, -1)
        return out.astype(np.float32)


@FactorRegistry.register("signal_wr_ob_os")
class SignalWROBOSFactor(Factor):
    """威廉指标超买超卖信号因子（向量化）"""

    name = "signal_wr_ob_os"
    category = "signal"
    description = "威廉指标超买超卖信号强度因子（WR14/-20/-80）"
    detail = (
        "数据来源：OHLCV 日线(前复权) close, high, low\n"
        "构造/计算方法：WR(14)=(HHV(high,14)-close)/(HHV(high,14)-LLV(low,14))×(-100)\n"
        "WR>-20→超买卖出信号，WR<-80→超卖买入信号\n"
        "经济含义：威廉指标衡量收盘价在近期区间中的位置，极值预示反转\n"
        "符号处理/解读：正值=超买卖出信号，负值=超卖买入信号(极性=-1)\n"
        "缺失处理：WR未就绪或非极值区域返回NaN\n"
        "使用场景/局限：连续型因子，强度归一化到[0,1]"
    )
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
    }
    params: ClassVar[dict] = {
        "window": 14,
        "overbought": -20,
        "oversold": -80,
        "polarity": -1,
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        h = ctx["high"].astype(np.float64)
        lo = ctx["low"].astype(np.float64)
        c = ctx["close"].astype(np.float64)
        gl = ctx.group_labels
        hh = rolling_max(h, gl, 14, 1).to_numpy(dtype=np.float64, copy=False)
        ll = rolling_min(lo, gl, 14, 1).to_numpy(dtype=np.float64, copy=False)
        denom = hh - ll
        wr_val = np.where(denom != 0, (hh - c) / denom * -100, np.nan)
        out = np.full(len(c), np.nan, dtype=np.float64)
        ob_mask = wr_val > -20
        os_mask = wr_val < -80
        ob_span = max(0.0 - (-20), 1e-9)
        os_span = max((-80) + 100.0, 1e-9)
        out[ob_mask] = _sell_polarity(
            np.clip((wr_val[ob_mask] - (-20)) / ob_span, 0.0, 1.0), -1
        )
        out[os_mask] = _buy_polarity(
            np.clip(((-80) - wr_val[os_mask]) / os_span, 0.0, 1.0), -1
        )
        return out.astype(np.float32)


@FactorRegistry.register("signal_cci_ob_os")
class SignalCCIOBOSFactor(Factor):
    """CCI 超买超卖信号因子（向量化）"""

    name = "signal_cci_ob_os"
    category = "signal"
    description = "CCI超买超卖信号强度因子（CCI14/100/-100）"
    detail = (
        "数据来源：OHLCV 日线(前复权) close, high, low\n"
        "构造/计算方法：CCI(14)=(TP-MA(TP,14))/(0.015×MAD(TP,14))，TP=(H+L+C)/3\n"
        "CCI>100→超买卖出信号，CCI<-100→超卖买入信号\n"
        "经济含义：衡量价格偏离统计均值的程度\n"
        "符号处理/解读：正值=超买卖出信号，负值=超卖买入信号(极性=-1)\n"
        "缺失处理：CCI未就绪或非极值区域返回NaN\n"
        "使用场景/局限：连续型因子，强度归一化"
    )
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
    }
    params: ClassVar[dict] = {
        "window": 14,
        "overbought": 100,
        "oversold": -100,
        "polarity": -1,
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        h = ctx["high"].astype(np.float64)
        lo = ctx["low"].astype(np.float64)
        c = ctx["close"].astype(np.float64)
        gl = ctx.group_labels
        tp = (h + lo + c) / 3.0
        cci_val = _cci_window(tp, gl, 14)
        out = np.full(len(c), np.nan, dtype=np.float64)
        ob_mask = cci_val > 100
        os_mask = cci_val < -100
        out[ob_mask] = _sell_polarity(
            np.minimum(np.maximum(cci_val[ob_mask] / 200, 0.0), 1.0), -1
        )
        out[os_mask] = _buy_polarity(
            np.minimum(np.maximum(np.abs(cci_val[os_mask]) / 200, 0.0), 1.0), -1
        )
        return out.astype(np.float32)


@FactorRegistry.register("signal_breakout")
class SignalBreakoutFactor(Factor):
    """价格突破信号因子（向量化）"""

    name = "signal_breakout"
    category = "signal"
    description = "价格突破信号强度因子（N日最高/最低突破）"
    detail = (
        "数据来源：OHLCV 日线(前复权) close, high, low\n"
        "构造/计算方法：close>prev_HHV(high.shift(1),20)→买入+1，close<prev_LLV(low.shift(1),20)→卖出-1\n"
        "经济含义：突破前20日最高为追涨信号，跌破前20日最低为止损信号\n"
        "符号处理/解读：正值=向上突破，负值=向下突破\n"
        "缺失处理：窗口不足返回NaN\n"
        "使用场景/局限：稀疏事件因子，仅突破日有值"
    )
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
    }
    params: ClassVar[dict] = {"window": 20, "polarity": 1}

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        c = ctx["close"].astype(np.float64)
        h = ctx["high"].astype(np.float64)
        lo = ctx["low"].astype(np.float64)
        gl = ctx.group_labels
        prev_high = rolling_max(
            shift(h, gl, 1).to_numpy(dtype=np.float64, copy=False), gl, 20, 1
        ).to_numpy(dtype=np.float64, copy=False)
        prev_low = rolling_min(
            shift(lo, gl, 1).to_numpy(dtype=np.float64, copy=False), gl, 20, 1
        ).to_numpy(dtype=np.float64, copy=False)
        out = np.full(len(c), np.nan, dtype=np.float64)
        buy_mask = c > prev_high
        sell_mask = c < prev_low
        out[buy_mask] = 1.0
        out[sell_mask] = -1.0
        return out.astype(np.float32)


@FactorRegistry.register("signal_vol_breakout")
class SignalVolBreakoutFactor(Factor):
    """成交量突破信号因子（向量化）"""

    name = "signal_vol_breakout"
    category = "signal"
    description = "成交量突破信号强度因子（双向放量/缩量检测）"
    detail = (
        "数据来源：OHLCV 日线(前复权) volume\n"
        "构造/计算方法：vol/avg_vol(20)>2→放量买入+strength，vol/avg_vol<0.5→缩量卖出-strength\n"
        "经济含义：放量=资金进场，缩量=资金离场\n"
        "符号处理/解读：正值=放量信号，负值=缩量信号\n"
        "缺失处理：窗口不足返回NaN\n"
        "使用场景/局限：稀疏事件因子，连续监测量能异动"
    )
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "volume": ("ohlcv", "volume", "qfq"),
    }
    params: ClassVar[dict] = {
        "window": 20,
        "multiplier": 2.0,
        "direction": "both",
        "polarity": 1,
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        v = ctx["volume"].astype(np.float64)
        gl = ctx.group_labels
        avg_v = rolling_mean(v, gl, 20, 1).to_numpy(dtype=np.float64, copy=False)
        ratio = np.where(avg_v != 0, v / avg_v, np.nan)
        mult = 2.0
        out = np.full(len(v), np.nan, dtype=np.float64)
        surge = ratio > mult
        shrink = ratio < (1.0 / mult)
        out[surge] = np.minimum(np.maximum((ratio[surge] - mult) / mult, 0.0), 1.0)
        out[shrink] = _sell_polarity(
            np.minimum(
                np.maximum((1.0 - ratio[shrink]) / (1.0 - 1.0 / mult), 0.0), 1.0
            ),
            1,
        )
        return out.astype(np.float32)


@FactorRegistry.register("signal_mfi_extreme")
class SignalMFIExtremeFactor(Factor):
    """MFI 超买超卖信号因子（向量化）"""

    name = "signal_mfi_extreme"
    category = "signal"
    description = "MFI超买超卖信号强度因子（MFI14/80/20）"
    detail = (
        "数据来源：OHLCV 日线(前复权) close, high, low, volume\n"
        "构造/计算方法：MFI(14)=100-100/(1+正资金流/负资金流)；MFI≥80→超买卖出，MFI≤20→超卖买入\n"
        "经济含义：结合价格与成交量的资金流向指标，判断资金进出强度\n"
        "符号处理/解读：正值=超买卖出信号，负值=超卖买入信号(极性=-1)\n"
        "缺失处理：MFI未就绪或非极值区域返回NaN\n"
        "使用场景/局限：连续型因子，强度与极端程度成正比"
    )
    inputs: ClassVar[dict[str, tuple[str, str, str]]] = {
        "close": ("ohlcv", "close", "qfq"),
        "high": ("ohlcv", "high", "qfq"),
        "low": ("ohlcv", "low", "qfq"),
        "volume": ("ohlcv", "volume", "qfq"),
    }
    params: ClassVar[dict] = {
        "window": 14,
        "overbought": 80,
        "oversold": 20,
        "polarity": -1,
    }

    def evaluate(self, ctx: DataContext) -> np.ndarray:
        h = ctx["high"].astype(np.float64)
        lo = ctx["low"].astype(np.float64)
        c = ctx["close"].astype(np.float64)
        v = ctx["volume"].astype(np.float64)
        gl = ctx.group_labels
        tp = (h + lo + c) / 3.0
        mf = tp * v
        prev_tp = shift(tp, gl, 1).to_numpy(dtype=np.float64, copy=False)
        pos_mask = tp > prev_tp
        neg_mask = tp < prev_tp
        pos_mf = np.where(pos_mask, mf, 0.0)
        neg_mf = np.where(neg_mask, mf, 0.0)
        pos_sum = rolling_sum(pos_mf, gl, 14, 1).to_numpy(dtype=np.float64, copy=False)
        neg_sum = rolling_sum(neg_mf, gl, 14, 1).to_numpy(dtype=np.float64, copy=False)
        with np.errstate(divide="ignore", invalid="ignore"):
            mf_ratio = np.where(
                neg_sum == 0, np.where(pos_sum == 0, np.nan, np.inf), pos_sum / neg_sum
            )
        mfi_val = 100.0 - 100.0 / (1.0 + mf_ratio)
        out = np.full(len(c), np.nan, dtype=np.float64)
        ob_mask = mfi_val >= 80
        os_mask = mfi_val <= 20
        out[ob_mask] = _sell_polarity(
            np.minimum((mfi_val[ob_mask] - 80) / (100 - 80), 1.0), -1
        )
        out[os_mask] = _buy_polarity(np.minimum((20 - mfi_val[os_mask]) / 20, 1.0), -1)
        return out.astype(np.float32)


# ── 通用 SignalStrengthFactor（保留，用于复杂信号） ───────────────


class SignalStrengthFactor(ComputeFallbackFactor):
    """
    信号强度截面因子（fallback 路径）

    将任意信号的 detect() 输出（离散事件）转换为每日连续数值，
    使得信号强度可以像普通因子一样用于截面选股排序。

    转换规则:
        buy  signal → +strength
        sell signal → -strength
        hold signal → 0
        再乘以 polarity（部分信号 buy 才是负面含义）

    参数:
        signal_instance: 信号实例（已配置好参数）
        polarity: 极性。buy 为正贡献时 = 1, sell 为正贡献时 = -1
    """

    name: str = "signal_strength"
    category: str = "signal"
    inputs: ClassVar[dict] = {"close": ("ohlcv", "close", "qfq")}
    description: str = "信号强度截面因子"
    detail = (
        "数据来源：通过调用signals模块中对应信号类的detect方法获取离散事件信号\n"
        "构造/计算方法：将detect输出的事件按日期聚合，buy=+strength、sell=-strength、hold=0，再乘以极性系数polarity\n"
        "经济含义：将技术信号（金叉/死叉/超买/超卖/背离等）量化为连续因子值，用于截面选股排序\n"
        "符号处理/解读：正值表示buy信号强度，负值表示sell信号强度；极性参数可反转信号方向\n"
        "缺失处理：无信号日返回NaN（不填充0），避免无交易日引入噪音\n"
        "使用场景/局限：用于将各类技术分析信号纳入量化选股框架，支持多信号融合分析"
    )
    error_policy: str = "tolerant"

    def __init__(self, signal_instance, name: str, polarity: int = 1):
        super().__init__()
        self.signal = signal_instance
        self.name = name
        self.polarity = polarity
        if hasattr(signal_instance, "description") and signal_instance.description:
            self.description = f"[信号因子] {signal_instance.description}"

    def compute(self, symbol: str, end_date: str | None = None, **_kwargs) -> pd.Series:
        result = self.signal.detect(symbol, end_date)
        if result is None or result.empty:
            return pd.Series(dtype=float)

        df = result.copy()
        df["date"] = pd.to_datetime(df["date"])

        direction_map = {"buy": 1, "sell": -1, "hold": 0}
        df["sign"] = df["direction"].map(direction_map)

        df["value"] = df["strength"] * df["sign"] * self.polarity

        daily = df.groupby("date")["value"].mean()
        daily.name = self.name

        return daily


# ── 注册定义 ────────────────────────────────────────────────────
# 向量化因子已在类声明时通过 @FactorRegistry.register 自动注册。
# 以下仅注册无法向量化的复杂信号因子（仍走 ComputeFallbackFactor）。

_SIGNAL_FACTOR_DEFS = [
    # ═══════ 背离信号（需局部极值检测，保留 fallback） ═══════
    (RSIDivergenceSignal, {"window": 14, "lookback": 30}, "signal_rsi_diverg", 1),
    (MACDDivergenceSignal, {"lookback": 30}, "signal_macd_diverg", 1),
    (OBVDivergenceSignal, {"window": 14, "lookback": 30}, "signal_obv_diverg", 1),
    # ═══════ 趋势信号（迭代逻辑 / 复杂判断） ═══════
    (ADXTrendSignal, {"window": 14, "trend_threshold": 25}, "signal_adx_trend", 1),
    (SuperTrendSignal, {"atr_window": 10, "multiplier": 3.0}, "signal_supertrend", 1),
    (AroonSignal, {"window": 25, "upper": 70, "lower": 30}, "signal_aroon", 1),
    # ═══════ 支撑阻力信号（检测逻辑复杂） ═══════
    (
        SupportBounceSignal,
        {"window": 20, "tolerance": 0.02},
        "signal_support_bounce",
        1,
    ),
    (
        ResistanceBreakSignal,
        {"window": 20, "vol_confirm": True},
        "signal_resist_break",
        1,
    ),
    # ═══════ 多周期信号（需周线数据，保留 fallback） ═══════
    (MTFCrossSignal, {"fast": 5, "slow": 20}, "signal_mtf_cross", 1),
    (MTFRSISignal, {"window": 14}, "signal_mtf_rsi", -1),
    (MTFMACDSignal, {"fast": 12, "slow": 26, "signal": 9}, "signal_mtf_macd", 1),
    (MTFBollingerSignal, {"window": 20, "num_std": 2.0}, "signal_mtf_boll", 1),
]


def _register_all():
    """注册所有复杂信号因子到 FactorRegistry（向量化因子自动注册）。"""
    count = 0
    for cls, params, name, polarity in _SIGNAL_FACTOR_DEFS:
        try:
            instance = SignalStrengthFactor(cls(**params), name, polarity)
            FactorRegistry.register(name, instance)
            count += 1
        except API_EXCEPTIONS as e:
            logger.warning("Failed to register signal factor '%s': %s", name, e)

    logger.info("Registered %d fallback signal strength factors", count)
    return count


# 模块导入时自动注册
_registered_count = _register_all()
