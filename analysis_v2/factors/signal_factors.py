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

import pandas as pd

from analysis_v2.factors.base import FactorBase, FactorRegistry
from analysis_v2.signals import (
    # Trend 信号
    ADXTrendSignal,
    AroonSignal,
    # Extreme 信号
    BIASExtremeSignal,
    BollingerBreakoutSignal,
    # Breakthrough 信号
    BreakoutSignal,
    CCISignal,
    EMACrossSignal,
    # Patterns 信号
    GoldenCrossSignal,
    KDJSignal,
    MACDDivergenceSignal,
    MACDSignal,
    # Cross 信号
    MACrossSignal,
    MFIExtremeSignal,
    MTFBollingerSignal,
    # Multi-timeframe 信号
    MTFCrossSignal,
    MTFMACDSignal,
    MTFRSISignal,
    # Volume 信号
    OBVDivergenceSignal,
    ResistanceBreakSignal,
    # Divergence 信号
    RSIDivergenceSignal,
    RSISignal,
    SuperTrendSignal,
    # Support/Resistance 信号
    SupportBounceSignal,
    VolumeBreakoutSignal,
    WRSignal,
)

logger = logging.getLogger(__name__)


class SignalStrengthFactor(FactorBase):
    """
    信号强度截面因子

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
        # 继承信号本身的描述
        if hasattr(signal_instance, "description") and signal_instance.description:
            self.description = f"[信号因子] {signal_instance.description}"

    def compute(self, symbol: str, end_date: str | None = None, **kwargs) -> pd.Series:
        """
        计算该股在 end_date 附近的信号强度时序

        Returns:
            pd.Series(index=dates, values=signed_strength)
            无信号时返回空 Series
        """
        result = self.signal.detect(symbol, end_date)
        if result is None or result.empty:
            return pd.Series(dtype=float)

        df = result.copy()
        df["date"] = pd.to_datetime(df["date"])

        # direction → 符号映射
        # NaN = unknown (保留 NaN, 不填充 0), buy=+1, sell=-1, hold=0
        direction_map = {"buy": 1, "sell": -1, "hold": 0}
        df["sign"] = df["direction"].map(direction_map)

        # signed_strength = strength × direction_sign × polarity
        df["value"] = df["strength"] * df["sign"] * self.polarity

        # 按日期聚合（同一天多个信号取均值）
        daily = df.groupby("date")["value"].mean()
        daily.name = self.name

        return daily


# ── 注册定义 ────────────────────────────────────────────────────
# 每条: (信号类, 初始化参数字典, 因子名, 极性)
# polarity = 1  : buy 信号贡献正值（常规）
# polarity = -1 : sell 信号贡献正值（如超买信号，卖出才是正面）

_SIGNAL_FACTOR_DEFS = [
    # ═══════ 交叉信号 ═══════
    (MACrossSignal, {"fast": 5, "slow": 20, "ma_type": "sma"}, "signal_ma_cross", 1),
    (EMACrossSignal, {"fast": 12, "slow": 26}, "signal_ema_cross", 1),
    (MACDSignal, {"fast": 12, "slow": 26, "signal_period": 9}, "signal_macd_cross", 1),
    (
        RSISignal,
        {"window": 14, "overbought": 70, "oversold": 30},
        "signal_rsi_ob_os",
        -1,
    ),  # 超卖(buy)是正面→但超买(sell)才是卖出信号
    # ═══════ 突破信号 ═══════
    (BreakoutSignal, {"window": 20}, "signal_breakout", 1),
    (BollingerBreakoutSignal, {"window": 20, "num_std": 2.0}, "signal_boll_break", 1),
    (
        VolumeBreakoutSignal,
        {"window": 20, "multiplier": 2.0, "direction": "both"},
        "signal_vol_breakout",
        1,
    ),
    # ═══════ 形态信号 ═══════
    (
        GoldenCrossSignal,
        {"fast": 5, "slow": 20, "ma_type": "ema"},
        "signal_golden_cross",
        1,
    ),
    # ═══════ 极值信号 ═══════
    (
        BIASExtremeSignal,
        {"window": 6, "overbought": 5, "oversold": -5},
        "signal_bias_extreme",
        -1,
    ),
    (
        KDJSignal,
        {"n": 9, "m1": 3, "m2": 3, "overbought": 80, "oversold": 20},
        "signal_kdj_ob_os",
        -1,
    ),
    (
        WRSignal,
        {"window": 14, "overbought": -20, "oversold": -80},
        "signal_wr_ob_os",
        -1,
    ),
    (
        CCISignal,
        {"window": 14, "overbought": 100, "oversold": -100},
        "signal_cci_ob_os",
        -1,
    ),
    # ═══════ 背离信号 ═══════
    (RSIDivergenceSignal, {"window": 14, "lookback": 30}, "signal_rsi_diverg", 1),
    (MACDDivergenceSignal, {"lookback": 30}, "signal_macd_diverg", 1),
    # ═══════ 成交量信号 ═══════
    (OBVDivergenceSignal, {"window": 14, "lookback": 30}, "signal_obv_diverg", 1),
    (
        MFIExtremeSignal,
        {"window": 14, "overbought": 80, "oversold": 20},
        "signal_mfi_extreme",
        -1,
    ),
    # ═══════ 趋势信号 ═══════
    (ADXTrendSignal, {"window": 14, "trend_threshold": 25}, "signal_adx_trend", 1),
    (SuperTrendSignal, {"atr_window": 10, "multiplier": 3.0}, "signal_supertrend", 1),
    (AroonSignal, {"window": 25, "upper": 70, "lower": 30}, "signal_aroon", 1),
    # ═══════ 支撑阻力信号 ═══════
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
    # ═══════ 多周期信号 ═══════
    (MTFCrossSignal, {"fast": 5, "slow": 20}, "signal_mtf_cross", 1),
    (MTFRSISignal, {"window": 14}, "signal_mtf_rsi", -1),
    (MTFMACDSignal, {"fast": 12, "slow": 26, "signal": 9}, "signal_mtf_macd", 1),
    (MTFBollingerSignal, {"window": 20, "num_std": 2.0}, "signal_mtf_boll", 1),
]


def _register_all():
    """注册所有信号因子到 FactorRegistry"""
    count = 0
    for cls, params, name, polarity in _SIGNAL_FACTOR_DEFS:
        try:
            instance = SignalStrengthFactor(cls(**params), name, polarity)
            FactorRegistry.register(name, instance)
            count += 1
        except Exception as e:
            logger.warning("Failed to register signal factor '%s': %s", name, e)

    logger.info("Registered %d signal strength factors", count)
    return count


# 模块导入时自动注册
_registered_count = _register_all()
