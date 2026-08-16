"""
突破信号

检测价格突破支撑/阻力位的信号
"""

from __future__ import annotations

import pandas as pd

from analysis_v2.core.detectors import BREAKOUT, SignalDetectorRegistry

from ..indicators import hhv, llv
from .base import SignalBase


class VolumeBreakoutSignal(SignalBase):
    """
    成交量突破信号

    检测成交量相对均量的异常波动。

    direction 参数控制检测方向:
        - "both" (默认): 同时检测放量和缩量
        - "surge": 只检测放量 (成交量 > 均量 * multiplier)
        - "shrink": 只检测缩量 (成交量 < 均量 / multiplier)

    使用示例:
        # 双向检测
        signal = VolumeBreakoutSignal(window=20, multiplier=2.0)

        # 只检测放量
        signal = VolumeBreakoutSignal(window=20, multiplier=1.5, direction="surge")

        # 只检测缩量
        signal = VolumeBreakoutSignal(window=20, multiplier=2.0, direction="shrink")

        result = signal.detect("000001.SZ")
    """

    name = "volume_breakout"
    signal_type = "breakthrough"
    description = "成交量突破信号（放量/缩量）"
    param_grid = {
        "window": [10, 20, 30],
        "multiplier": [1.5, 2.0, 3.0],
        "direction": ["both", "surge"],
    }

    def __init__(
        self,
        window: int = 20,
        multiplier: float = 2.0,
        direction: str = "both",
        data_source=None,
    ):
        super().__init__(data_source)
        self.window = window
        self.multiplier = multiplier
        self.direction = direction

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        """检测成交量突破信号"""
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.window + 10
        )

        if df.empty or len(df) < self.window:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["volume"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        mult = max(self.multiplier, 1.01)

        volume = df["volume"]
        avg_volume = volume.rolling(window=self.window).mean()

        signals = []
        for i in range(self.window, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]

            if pd.isna(avg_volume.iloc[i]) or avg_volume.iloc[i] == 0:
                continue

            ratio = volume.iloc[i] / avg_volume.iloc[i]

            # 放量检测
            if self.direction in ("both", "surge") and ratio > mult:
                signals.append(
                    {
                        "date": date,
                        "type": "volume_surge",
                        "direction": "buy",
                        "strength": min(max((ratio - mult) / mult, 0.0), 1.0),
                        "metadata": {
                            "volume": int(volume.iloc[i]),
                            "avg_volume": float(avg_volume.iloc[i]),
                            "ratio": float(ratio),
                            "window": self.window,
                            "multiplier": mult,
                        },
                    }
                )

            # 缩量检测
            elif self.direction in ("both", "shrink") and ratio < 1 / mult:
                signals.append(
                    {
                        "date": date,
                        "type": "volume_shrink",
                        "direction": "sell",
                        "strength": min(max((1 - ratio) / (1 - 1 / mult), 0.0), 1.0),
                        "metadata": {
                            "volume": int(volume.iloc[i]),
                            "avg_volume": float(avg_volume.iloc[i]),
                            "ratio": float(ratio),
                            "window": self.window,
                            "multiplier": mult,
                        },
                    }
                )

        return pd.DataFrame(signals)


class BreakoutSignal(SignalBase):
    """
    价格突破信号

    检测价格突破N日最高/最低

    使用示例:
        signal = BreakoutSignal(window=20)
        result = signal.detect("000001.SZ")
    """

    name = "breakout"
    signal_type = "breakthrough"
    description = "价格突破信号"
    param_grid = {"window": [10, 20, 30]}

    def __init__(self, window: int = 20, data_source=None):
        super().__init__(data_source)
        self.window = window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        """检测突破信号"""
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.window + 10
        )

        if df.empty or len(df) < self.window:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        high = df["high"]
        low = df["low"]
        close = df["close"]

        # N日最高最低（不包含当日）
        prev_high = hhv(high.shift(1), self.window)
        prev_low = llv(low.shift(1), self.window)

        signals = []
        for i in range(self.window, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]

            # 向上突破
            if close.iloc[i] > prev_high.iloc[i]:
                signals.append(
                    {
                        "date": date,
                        "type": "breakout_up",
                        "direction": "buy",
                        "strength": 1.0,
                        "metadata": {
                            "breakout_level": prev_high.iloc[i],
                            "current_price": close.iloc[i],
                            "window": self.window,
                        },
                    }
                )

            # 向下突破
            elif close.iloc[i] < prev_low.iloc[i]:
                signals.append(
                    {
                        "date": date,
                        "type": "breakout_down",
                        "direction": "sell",
                        "strength": 1.0,
                        "metadata": {
                            "breakout_level": prev_low.iloc[i],
                            "current_price": close.iloc[i],
                            "window": self.window,
                        },
                    }
                )

        return pd.DataFrame(signals)


class HighLowSignal(SignalBase):
    """
    创高/新低信号

    检测价格创N日新高或新低

    使用示例:
        signal = HighLowSignal(window=20)
        result = signal.detect("000001.SZ")
    """

    name = "new_high_low"
    signal_type = "breakthrough"
    description = "创N日新高/新低信号"
    param_grid = {"window": [10, 20, 30]}

    def __init__(self, window: int = 20, data_source=None):
        super().__init__(data_source)
        self.window = window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.window + 10
        )

        if df.empty or len(df) < self.window:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        high = df["high"]
        low = df["low"]
        close = df["close"]

        prev_high = hhv(high.shift(1), self.window)
        prev_low = llv(low.shift(1), self.window)

        signals = []
        for i in range(self.window, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]

            if close.iloc[i] >= prev_high.iloc[i]:
                signals.append(
                    {
                        "date": date,
                        "type": "new_high_20"
                        if self.window == 20
                        else f"new_high_{self.window}",
                        "direction": "buy",
                        "strength": 1.0,
                        "metadata": {
                            "level": prev_high.iloc[i],
                            "current_price": close.iloc[i],
                            "window": self.window,
                        },
                    }
                )

            if close.iloc[i] <= prev_low.iloc[i]:
                signals.append(
                    {
                        "date": date,
                        "type": "new_low_20"
                        if self.window == 20
                        else f"new_low_{self.window}",
                        "direction": "sell",
                        "strength": 1.0,
                        "metadata": {
                            "level": prev_low.iloc[i],
                            "current_price": close.iloc[i],
                            "window": self.window,
                        },
                    }
                )

        return pd.DataFrame(signals)


class BollingerBreakoutSignal(SignalBase):
    """
    布林带突破信号

    检测价格突破布林带上下轨

    使用示例:
        signal = BollingerBreakoutSignal(window=20, num_std=2)
        result = signal.detect("000001.SZ")
    """

    name = "boll_breakout"
    signal_type = "breakthrough"
    description = "布林带突破信号"
    param_grid = {"window": [10, 20, 30], "num_std": [1.5, 2.0, 2.5]}

    def __init__(self, window: int = 20, num_std: float = 2.0, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.num_std = num_std

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        """检测布林带突破信号"""
        from ..indicators import boll

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.window + 10
        )

        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        if "close" not in df.columns:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        close = df["close"]
        upper, mid, lower = boll(close, self.window, self.num_std)

        signals = []
        for i in range(self.window, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]

            # 突破上轨
            if close.iloc[i] > upper.iloc[i]:
                signals.append(
                    {
                        "date": date,
                        "type": "boll_breakout_up",
                        "direction": "buy",
                        "strength": (close.iloc[i] - upper.iloc[i]) / upper.iloc[i],
                        "metadata": {
                            "upper": upper.iloc[i],
                            "mid": mid.iloc[i],
                            "lower": lower.iloc[i],
                            "price": close.iloc[i],
                        },
                    }
                )

            # 突破下轨
            elif close.iloc[i] < lower.iloc[i]:
                signals.append(
                    {
                        "date": date,
                        "type": "boll_breakout_down",
                        "direction": "sell",
                        "strength": (lower.iloc[i] - close.iloc[i]) / lower.iloc[i],
                        "metadata": {
                            "upper": upper.iloc[i],
                            "mid": mid.iloc[i],
                            "lower": lower.iloc[i],
                            "price": close.iloc[i],
                        },
                    }
                )

        return pd.DataFrame(signals)


# 把价格突破检测器注册到 Layer 0 的注入点，供 `factors/synergy_factor.py`
# 的主题共振因子使用——factors 在 L1、signals 在 L2，只能由这边往下注册，
# 不能由那边往上 import（见 core/detectors.py）。
SignalDetectorRegistry.register(BREAKOUT, BreakoutSignal)
