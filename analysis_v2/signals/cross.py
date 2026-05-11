"""
均线交叉信号

示例信号实现，展示如何基于 core.indicators 构建
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import cross_down, cross_up, ema, ma, macd, rsi
from .base import SignalBase


class EMACrossSignal(SignalBase):
    """
    EMA交叉信号

    快线EMA上穿慢线EMA买入，下穿卖出

    使用示例:
        signal = EMACrossSignal(fast=12, slow=26)
        result = signal.detect("000001.SZ")
    """

    name = "ema_cross"
    signal_type = "cross"
    description = "EMA交叉信号"
    param_grid = {"fast": [5, 12, 20], "slow": [20, 26, 50]}

    def __init__(self, fast: int = 12, slow: int = 26, data_source=None):
        super().__init__(data_source)
        self.fast = fast
        self.slow = slow

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        """检测EMA交叉信号"""
        need_count = self.slow + 10
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need_count
        )

        if df.empty or len(df) < self.slow:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        if "close" not in df.columns:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        close = df["close"]
        fast_ema = ema(close, self.fast)
        slow_ema = ema(close, self.slow)

        buy_signals = cross_up(fast_ema, slow_ema)
        sell_signals = cross_down(fast_ema, slow_ema)

        signals = []
        for i in range(len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]

            if buy_signals.iloc[i]:
                signals.append(
                    {
                        "date": date,
                        "type": "ema_cross_up",
                        "direction": "buy",
                        "strength": 1.0,
                        "metadata": {
                            "fast_period": self.fast,
                            "slow_period": self.slow,
                            "fast_value": fast_ema.iloc[i],
                            "slow_value": slow_ema.iloc[i],
                        },
                    }
                )
            elif sell_signals.iloc[i]:
                signals.append(
                    {
                        "date": date,
                        "type": "ema_cross_down",
                        "direction": "sell",
                        "strength": 1.0,
                        "metadata": {
                            "fast_period": self.fast,
                            "slow_period": self.slow,
                            "fast_value": fast_ema.iloc[i],
                            "slow_value": slow_ema.iloc[i],
                        },
                    }
                )

        return pd.DataFrame(signals)


class VMACDCrossSignal(SignalBase):
    """
    VMACD交叉信号

    VMACD = (VEMA12 - VEMA26) / VEMA26 * 100
    VMACD由负转正买入，由正转负卖出

    使用示例:
        signal = VMACDCrossSignal()
        result = signal.detect("000001.SZ")
    """

    name = "vmacd_cross"
    signal_type = "cross"
    description = "VMACD交叉信号"
    param_grid = {"fast": [5, 12, 20], "slow": [20, 26, 50]}

    def __init__(self, fast: int = 12, slow: int = 26, data_source=None):
        super().__init__(data_source)
        self.fast = fast
        self.slow = slow

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        """检测VMACD交叉信号"""
        need_count = self.slow + 10
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need_count
        )

        if df.empty or len(df) < self.slow:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        if "volume" not in df.columns:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        volume = df["volume"]
        vema_fast = ema(volume, self.fast)
        vema_slow = ema(volume, self.slow)

        vmacd = np.where(
            vema_slow != 0, (vema_fast - vema_slow) / vema_slow * 100, np.nan
        )
        vmacd = pd.Series(vmacd, index=volume.index)

        zero_line = pd.Series(0.0, index=vmacd.index)
        buy_signals = cross_up(vmacd, zero_line)
        sell_signals = cross_down(vmacd, zero_line)

        signals = []
        for i in range(len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]

            if pd.isna(vmacd.iloc[i]):
                continue

            if buy_signals.iloc[i]:
                signals.append(
                    {
                        "date": date,
                        "type": "vmacd_cross_up",
                        "direction": "buy",
                        "strength": 1.0,
                        "metadata": {
                            "vmacd": vmacd.iloc[i],
                            "vema_fast": vema_fast.iloc[i],
                            "vema_slow": vema_slow.iloc[i],
                        },
                    }
                )
            elif sell_signals.iloc[i]:
                signals.append(
                    {
                        "date": date,
                        "type": "vmacd_cross_down",
                        "direction": "sell",
                        "strength": 1.0,
                        "metadata": {
                            "vmacd": vmacd.iloc[i],
                            "vema_fast": vema_fast.iloc[i],
                            "vema_slow": vema_slow.iloc[i],
                        },
                    }
                )

        return pd.DataFrame(signals)


class MACrossSignal(SignalBase):
    """
    均线交叉信号

    检测两条移动平均线的交叉，作为买入/卖出信号

    使用示例:
        signal = MACrossSignal(fast=5, slow=20)
        result = signal.detect("000001.SZ")
    """

    name = "ma_cross"
    signal_type = "cross"
    description = "均线交叉信号"
    param_grid = {"fast": [5, 10, 15], "slow": [20, 30, 50], "ma_type": ["sma", "ema"]}

    def __init__(
        self, fast: int = 5, slow: int = 20, ma_type: str = "sma", data_source=None
    ):
        """
        Args:
            fast: 快线周期
            slow: 慢线周期
            ma_type: 移动平均类型 ("sma" 或 "ema")
            data_source: 数据源
        """
        super().__init__(data_source)
        self.fast = fast
        self.slow = slow
        self.ma_type = ma_type

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        """检测均线交叉信号"""
        need_count = self.slow + 10
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need_count
        )

        if df.empty or len(df) < self.slow:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        if "close" not in df.columns:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        close = df["close"]

        if self.ma_type == "ema":
            fast_line = ema(close, self.fast)
            slow_line = ema(close, self.slow)
        else:
            fast_line = ma(close, self.fast)
            slow_line = ma(close, self.slow)

        # 检测上穿和下穿
        buy_signals = cross_up(fast_line, slow_line)
        sell_signals = cross_down(fast_line, slow_line)

        signals = []
        for i in range(len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]

            if buy_signals.iloc[i]:
                signals.append(
                    {
                        "date": date,
                        "type": "ma_cross_up",
                        "direction": "buy",
                        "strength": 1.0,
                        "metadata": {
                            "fast_period": self.fast,
                            "slow_period": self.slow,
                            "fast_value": fast_line.iloc[i],
                            "slow_value": slow_line.iloc[i],
                        },
                    }
                )
            elif sell_signals.iloc[i]:
                signals.append(
                    {
                        "date": date,
                        "type": "ma_cross_down",
                        "direction": "sell",
                        "strength": 1.0,
                        "metadata": {
                            "fast_period": self.fast,
                            "slow_period": self.slow,
                            "fast_value": fast_line.iloc[i],
                            "slow_value": slow_line.iloc[i],
                        },
                    }
                )

        return pd.DataFrame(signals)


class MACDSignal(SignalBase):
    """
    MACD交叉信号

    检测MACD的DIF与DEA交叉

    使用示例:
        signal = MACDSignal(fast=12, slow=26, signal=9)
        result = signal.detect("000001.SZ")
    """

    name = "macd_cross"
    signal_type = "cross"
    description = "MACD交叉信号"
    param_grid = {
        "fast": [8, 12, 20],
        "slow": [20, 26, 40],
        "signal_period": [7, 9, 12],
    }

    def __init__(
        self, fast: int = 12, slow: int = 26, signal_period: int = 9, data_source=None
    ):
        super().__init__(data_source)
        self.fast = fast
        self.slow = slow
        self.signal_period = signal_period

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        """检测MACD交叉信号"""
        need_count = self.slow + self.signal_period + 10
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=need_count
        )

        if df.empty or len(df) < self.slow + self.signal_period:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        if "close" not in df.columns:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        close = df["close"]
        dif, dea, hist = macd(close, self.fast, self.slow, self.signal_period)

        buy_signals = cross_up(dif, dea)
        sell_signals = cross_down(dif, dea)

        signals = []
        for i in range(len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]

            if buy_signals.iloc[i]:
                signals.append(
                    {
                        "date": date,
                        "type": "macd_cross_up",
                        "direction": "buy",
                        "strength": 1.0,
                        "metadata": {
                            "dif": dif.iloc[i],
                            "dea": dea.iloc[i],
                            "hist": hist.iloc[i],
                        },
                    }
                )
            elif sell_signals.iloc[i]:
                signals.append(
                    {
                        "date": date,
                        "type": "macd_cross_down",
                        "direction": "sell",
                        "strength": 1.0,
                        "metadata": {
                            "dif": dif.iloc[i],
                            "dea": dea.iloc[i],
                            "hist": hist.iloc[i],
                        },
                    }
                )

        return pd.DataFrame(signals)


class RSISignal(SignalBase):
    """
    RSI超买超卖信号

    使用示例:
        signal = RSISignal(window=14, overbought=70, oversold=30)
        result = signal.detect("000001.SZ")
    """

    name = "rsi_signal"
    signal_type = "extreme"
    description = "RSI超买超卖信号"
    param_grid = {"window": [6, 14, 20], "overbought": [70, 80], "oversold": [20, 30]}

    def __init__(
        self,
        window: int = 14,
        overbought: float = 70,
        oversold: float = 30,
        data_source=None,
    ):
        super().__init__(data_source)
        self.window = window
        self.overbought = overbought
        self.oversold = oversold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        """检测RSI超买超卖信号"""
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.window + 10
        )

        if df.empty or len(df) < self.window:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        if "close" not in df.columns:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        close = df["close"]
        rsi_value = rsi(close, self.window)

        signals = []
        for i in range(len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            rsi_val = rsi_value.iloc[i]

            if pd.isna(rsi_val):
                continue

            if rsi_val >= self.overbought:
                ob_range = max(100.0 - self.overbought, 1e-9)
                signals.append(
                    {
                        "date": date,
                        "type": "rsi_overbought",
                        "direction": "sell",
                        "strength": (rsi_val - self.overbought) / ob_range,
                        "metadata": {"rsi": rsi_val},
                    }
                )
            elif rsi_val <= self.oversold:
                os_range = max(self.oversold, 1e-9)
                signals.append(
                    {
                        "date": date,
                        "type": "rsi_oversold",
                        "direction": "buy",
                        "strength": (self.oversold - rsi_val) / os_range,
                        "metadata": {"rsi": rsi_val},
                    }
                )

        return pd.DataFrame(signals)
