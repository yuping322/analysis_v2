"""
K线形态信号

检测常见K线形态事件：金叉/死叉、跳空、三连阳/阴等
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import cross_down, cross_up, ema, ma
from .base import SignalBase


class GoldenCrossSignal(SignalBase):
    """
    金叉信号

    短期均线上穿长期均线

    使用示例:
        signal = GoldenCrossSignal(fast=5, slow=20)
        result = signal.detect("000001.SZ")
    """

    name = "golden_cross"
    signal_type = "cross"
    description = "金叉信号（短期均线上穿长期均线）"
    param_grid = {"fast": [5, 10, 15], "slow": [20, 30, 50], "ma_type": ["sma", "ema"]}

    def __init__(
        self, fast: int = 5, slow: int = 20, ma_type: str = "ema", data_source=None
    ):
        super().__init__(data_source)
        self.fast = fast
        self.slow = slow
        self.ma_type = ma_type

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.slow + 10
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

        buy_signals = cross_up(fast_line, slow_line)

        signals = []
        for i in range(len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            if buy_signals.iloc[i]:
                signals.append(
                    {
                        "date": date,
                        "type": "golden_cross",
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

        return pd.DataFrame(signals)


class DeathCrossSignal(SignalBase):
    """
    死叉信号

    短期均线下穿长期均线

    使用示例:
        signal = DeathCrossSignal(fast=5, slow=20)
        result = signal.detect("000001.SZ")
    """

    name = "death_cross"
    signal_type = "cross"
    description = "死叉信号（短期均线下穿长期均线）"
    param_grid = {"fast": [5, 10, 15], "slow": [20, 30, 50], "ma_type": ["sma", "ema"]}

    def __init__(
        self, fast: int = 5, slow: int = 20, ma_type: str = "ema", data_source=None
    ):
        super().__init__(data_source)
        self.fast = fast
        self.slow = slow
        self.ma_type = ma_type

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.slow + 10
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

        sell_signals = cross_down(fast_line, slow_line)

        signals = []
        for i in range(len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            if sell_signals.iloc[i]:
                signals.append(
                    {
                        "date": date,
                        "type": "death_cross",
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


class GapUpSignal(SignalBase):
    """
    向上跳空信号

    今日最低价 > 昨日最高价

    使用示例:
        signal = GapUpSignal()
        result = signal.detect("000001.SZ")
    """

    name = "gap_up"
    signal_type = "pattern"
    description = "向上跳空（今日最低价大于昨日最高价）"

    def __init__(self, data_source=None):
        super().__init__(data_source)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=60)

        if df.empty or len(df) < 2:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        prev_high = df["high"].shift(1)
        gap_up = df["low"] > prev_high

        signals = []
        for i in range(1, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            if gap_up.iloc[i]:
                if prev_high.iloc[i] == 0:
                    continue
                gap_pct = (df["low"].iloc[i] - prev_high.iloc[i]) / prev_high.iloc[i]
                strength = min(gap_pct / 0.02, 1.0)
                if pd.isna(strength):
                    continue
                signals.append(
                    {
                        "date": date,
                        "type": "gap_up",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {
                            "gap_pct": gap_pct,
                            "prev_high": prev_high.iloc[i],
                            "today_low": df["low"].iloc[i],
                        },
                    }
                )

        return pd.DataFrame(signals)


class GapDownSignal(SignalBase):
    """
    向下跳空信号

    今日最高价 < 昨日最低价

    使用示例:
        signal = GapDownSignal()
        result = signal.detect("000001.SZ")
    """

    name = "gap_down"
    signal_type = "pattern"
    description = "向下跳空（今日最高价小于昨日最低价）"

    def __init__(self, data_source=None):
        super().__init__(data_source)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=60)

        if df.empty or len(df) < 2:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        prev_low = df["low"].shift(1)
        gap_down = df["high"] < prev_low

        signals = []
        for i in range(1, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            if gap_down.iloc[i]:
                if prev_low.iloc[i] == 0:
                    continue
                gap_pct = (prev_low.iloc[i] - df["high"].iloc[i]) / prev_low.iloc[i]
                strength = min(gap_pct / 0.02, 1.0)
                if pd.isna(strength):
                    continue
                signals.append(
                    {
                        "date": date,
                        "type": "gap_down",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {
                            "gap_pct": gap_pct,
                            "prev_low": prev_low.iloc[i],
                            "today_high": df["high"].iloc[i],
                        },
                    }
                )

        return pd.DataFrame(signals)


class ThreeRisingCandlesSignal(SignalBase):
    """
    三连阳信号

    连续3日收阳

    使用示例:
        signal = ThreeRisingCandlesSignal()
        result = signal.detect("000001.SZ")
    """

    name = "three_rising_candles"
    signal_type = "pattern"
    description = "三连阳形态（连续3日收阳）"

    def __init__(self, min_body_ratio: float = 0.0, data_source=None):
        super().__init__(data_source)
        self.min_body_ratio = min_body_ratio

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=60)

        if df.empty or len(df) < 3:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "open", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        bullish = df["close"] > df["open"]
        if self.min_body_ratio > 0:
            body = (df["close"] - df["open"]).abs()
            amplitude = df["high"] - df["low"]
            amplitude = amplitude.replace(0, np.nan)
            body_strong = (body / amplitude) >= self.min_body_ratio
            bullish = bullish & body_strong

        three_rising = bullish & bullish.shift(1) & bullish.shift(2)

        signals = []
        for i in range(2, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            if three_rising.iloc[i]:
                cum_return = df["close"].iloc[i] / df["close"].iloc[i - 2] - 1
                signals.append(
                    {
                        "date": date,
                        "type": "three_rising_candles",
                        "direction": "buy",
                        "strength": min(abs(cum_return) / 0.05, 1.0),
                        "metadata": {
                            "cum_return": cum_return,
                            "body_ratios": [
                                abs(df["close"].iloc[i - j] - df["open"].iloc[i - j])
                                / max(
                                    df["high"].iloc[i - j] - df["low"].iloc[i - j],
                                    1e-12,
                                )
                                for j in range(3)
                            ],
                        },
                    }
                )

        return pd.DataFrame(signals)


class ThreeFallingCandlesSignal(SignalBase):
    """
    三连阴信号

    连续3日收阴

    使用示例:
        signal = ThreeFallingCandlesSignal()
        result = signal.detect("000001.SZ")
    """

    name = "three_falling_candles"
    signal_type = "pattern"
    description = "三连阴形态（连续3日收阴）"

    def __init__(self, min_body_ratio: float = 0.0, data_source=None):
        super().__init__(data_source)
        self.min_body_ratio = min_body_ratio

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=60)

        if df.empty or len(df) < 3:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "open", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        bearish = df["close"] < df["open"]
        if self.min_body_ratio > 0:
            body = (df["close"] - df["open"]).abs()
            amplitude = df["high"] - df["low"]
            amplitude = amplitude.replace(0, np.nan)
            body_strong = (body / amplitude) >= self.min_body_ratio
            bearish = bearish & body_strong

        three_falling = bearish & bearish.shift(1) & bearish.shift(2)

        signals = []
        for i in range(2, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            if three_falling.iloc[i]:
                cum_return = df["close"].iloc[i] / df["close"].iloc[i - 2] - 1
                signals.append(
                    {
                        "date": date,
                        "type": "three_falling_candles",
                        "direction": "sell",
                        "strength": min(abs(cum_return) / 0.05, 1.0),
                        "metadata": {
                            "cum_return": cum_return,
                            "body_ratios": [
                                abs(df["close"].iloc[i - j] - df["open"].iloc[i - j])
                                / max(
                                    df["high"].iloc[i - j] - df["low"].iloc[i - j],
                                    1e-12,
                                )
                                for j in range(3)
                            ],
                        },
                    }
                )

        return pd.DataFrame(signals)


class BullishCandleSignal(SignalBase):
    """
    阳线信号

    检测单日是否为阳线（收盘 > 开盘）

    使用示例:
        signal = BullishCandleSignal(min_body_ratio=0.5)
        result = signal.detect("000001.SZ")
    """

    name = "bullish_candle"
    signal_type = "pattern"
    description = "阳线信号（收盘价大于开盘价）"

    def __init__(self, min_body_ratio: float = 0.0, data_source=None):
        super().__init__(data_source)
        self.min_body_ratio = min_body_ratio

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=60)

        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "open", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        bullish = df["close"] > df["open"]

        if self.min_body_ratio > 0:
            body = df["close"] - df["open"]
            amplitude = df["high"] - df["low"]
            amplitude = amplitude.replace(0, np.nan)
            body_ratio = body / amplitude
            bullish = bullish & (body_ratio >= self.min_body_ratio)

        signals = []
        for i in range(len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            if bullish.iloc[i]:
                body = df["close"].iloc[i] - df["open"].iloc[i]
                amplitude = df["high"].iloc[i] - df["low"].iloc[i]
                signals.append(
                    {
                        "date": date,
                        "type": "bullish_candle",
                        "direction": "buy",
                        "strength": min(body / max(amplitude, 1e-12), 1.0),
                        "metadata": {
                            "open": df["open"].iloc[i],
                            "close": df["close"].iloc[i],
                            "body": body,
                            "amplitude": amplitude,
                        },
                    }
                )

        return pd.DataFrame(signals)
