"""Minute versions of existing daily signals.

Duplicate-pattern signal classes that mirror existing daily signal logic
but use get_stock_minute() instead of get_stock_daily().
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import ma, macd, rsi
from .base import SignalBase


class MinuteMACrossSignal(SignalBase):
    name = "minute_ma_cross"
    signal_type = "intraday"
    description = "MA Cross on 5-min bars (5分钟级别均线交叉信号)"
    timeframe = "minute"

    def __init__(self, fast: int = 5, slow: int = 20, data_source=None):
        super().__init__(data_source)
        self.fast = fast
        self.slow = slow

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_minute(symbol, date=end_date, freq="5min")
        if df.empty or "close" not in df.columns or len(df) < self.slow:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        df = df.sort_index()
        close = df["close"]
        fast_ma = ma(close, self.fast)
        slow_ma = ma(close, self.slow)
        prev_fast = fast_ma.shift(1)
        prev_slow = slow_ma.shift(1)
        signals = []
        for i in range(self.slow, len(df)):
            if pd.isna(fast_ma.iloc[i]) or pd.isna(slow_ma.iloc[i]):
                continue
            if (
                prev_fast.iloc[i] <= prev_slow.iloc[i]
                and fast_ma.iloc[i] > slow_ma.iloc[i]
            ):
                s = min(
                    abs(fast_ma.iloc[i] - slow_ma.iloc[i]) / close.iloc[i] * 100, 1.0
                )
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "minute_ma_golden_cross",
                        "direction": "buy",
                        "strength": max(s, 0.3),
                        "metadata": {
                            "fast": float(fast_ma.iloc[i]),
                            "slow": float(slow_ma.iloc[i]),
                        },
                    }
                )
            elif (
                prev_fast.iloc[i] >= prev_slow.iloc[i]
                and fast_ma.iloc[i] < slow_ma.iloc[i]
            ):
                s = min(
                    abs(fast_ma.iloc[i] - slow_ma.iloc[i]) / close.iloc[i] * 100, 1.0
                )
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "minute_ma_death_cross",
                        "direction": "sell",
                        "strength": max(s, 0.3),
                        "metadata": {
                            "fast": float(fast_ma.iloc[i]),
                            "slow": float(slow_ma.iloc[i]),
                        },
                    }
                )
        return pd.DataFrame(signals)


class MinuteRSISignal(SignalBase):
    name = "minute_rsi"
    signal_type = "intraday"
    description = "RSI on 5-min bars (5分钟级别RSI信号)"
    timeframe = "minute"

    def __init__(
        self,
        window: int = 14,
        overbought: int = 70,
        oversold: int = 30,
        data_source=None,
    ):
        super().__init__(data_source)
        self.window = window
        self.overbought = overbought
        self.oversold = oversold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_minute(symbol, date=end_date, freq="5min")
        if df.empty or "close" not in df.columns or len(df) < self.window:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        df = df.sort_index()
        rsi_vals = rsi(df["close"], self.window)
        prev_rsi = rsi_vals.shift(1)
        signals = []
        for i in range(self.window, len(df)):
            r = rsi_vals.iloc[i]
            if pd.isna(r):
                continue
            if r <= self.oversold:
                denom = max(self.oversold, 1e-10)
                s = min((self.oversold - r) / denom * 2, 1.0)
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "minute_rsi_oversold",
                        "direction": "buy",
                        "strength": max(s, 0.3),
                        "metadata": {"rsi": float(r), "window": self.window},
                    }
                )
            elif r >= self.overbought:
                denom = max(100 - self.overbought, 1e-10)
                s = min((r - self.overbought) / denom * 2, 1.0)
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "minute_rsi_overbought",
                        "direction": "sell",
                        "strength": max(s, 0.3),
                        "metadata": {"rsi": float(r), "window": self.window},
                    }
                )
            if prev_rsi.iloc[i] <= self.oversold and r > self.oversold:
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "minute_rsi_exit_oversold",
                        "direction": "buy",
                        "strength": 0.5,
                        "metadata": {"rsi": float(r)},
                    }
                )
            elif prev_rsi.iloc[i] >= self.overbought and r < self.overbought:
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "minute_rsi_exit_overbought",
                        "direction": "sell",
                        "strength": 0.5,
                        "metadata": {"rsi": float(r)},
                    }
                )
        return pd.DataFrame(signals)


class MinuteMACDSignal(SignalBase):
    name = "minute_macd"
    signal_type = "intraday"
    description = "MACD on 5-min bars (5分钟级别MACD信号)"
    timeframe = "minute"

    def __init__(
        self, fast: int = 12, slow: int = 26, signal: int = 9, data_source=None
    ):
        super().__init__(data_source)
        self.fast = fast
        self.slow = slow
        self.signal = signal

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_minute(symbol, date=end_date, freq="5min")
        if df.empty or "close" not in df.columns or len(df) < self.slow:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        df = df.sort_index()
        dif, dea, _hist = macd(df["close"], self.fast, self.slow, self.signal)
        prev_dif = dif.shift(1)
        prev_dea = dea.shift(1)
        signals = []
        for i in range(self.slow, len(df)):
            d, de = dif.iloc[i], dea.iloc[i]
            if pd.isna(d) or pd.isna(de):
                continue
            if prev_dif.iloc[i] <= prev_dea.iloc[i] and d > de:
                s = min(abs(d - de) / (abs(de) + 1e-10) * 10, 1.0)
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "minute_macd_golden_cross",
                        "direction": "buy",
                        "strength": max(s, 0.3),
                        "metadata": {"dif": float(d), "dea": float(de)},
                    }
                )
            elif prev_dif.iloc[i] >= prev_dea.iloc[i] and d < de:
                s = min(abs(d - de) / (abs(de) + 1e-10) * 10, 1.0)
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "minute_macd_death_cross",
                        "direction": "sell",
                        "strength": max(s, 0.3),
                        "metadata": {"dif": float(d), "dea": float(de)},
                    }
                )
            if prev_dif.iloc[i] < 0 and d >= 0:
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "minute_macd_above_zero",
                        "direction": "buy",
                        "strength": 0.5,
                        "metadata": {"dif": float(d)},
                    }
                )
            elif prev_dif.iloc[i] > 0 and d <= 0:
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "minute_macd_below_zero",
                        "direction": "sell",
                        "strength": 0.5,
                        "metadata": {"dif": float(d)},
                    }
                )
        return pd.DataFrame(signals)


class MinuteBollingerBreakoutSignal(SignalBase):
    name = "minute_bollinger_breakout"
    signal_type = "intraday"
    description = "Bollinger Band breakout on 5-min bars (5分钟级别布林带突破信号)"
    timeframe = "minute"

    def __init__(self, window: int = 20, num_std: float = 2.0, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.num_std = num_std

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_minute(symbol, date=end_date, freq="5min")
        if df.empty or "close" not in df.columns or len(df) < self.window:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        df = df.sort_index()
        close = df["close"]
        mid = close.rolling(self.window, min_periods=min(self.window, 5)).mean()
        std = close.rolling(self.window, min_periods=min(self.window, 5)).std()
        upper = mid + self.num_std * std
        lower = mid - self.num_std * std
        signals = []
        for i in range(self.window, len(df)):
            if pd.isna(upper.iloc[i]) or pd.isna(lower.iloc[i]):
                continue
            bw = upper.iloc[i] - lower.iloc[i]
            if bw < 1e-10:
                continue
            pos = (close.iloc[i] - lower.iloc[i]) / bw
            if pos <= 0.05:
                s = min(max(1.0 - pos / 0.05, 0.3), 1.0)
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "minute_bollinger_bounce",
                        "direction": "buy",
                        "strength": s,
                        "metadata": {
                            "position": float(pos),
                            "lower": float(lower.iloc[i]),
                            "close": float(close.iloc[i]),
                        },
                    }
                )
            elif pos >= 0.95:
                s = min(max((pos - 0.95) / 0.05, 0.3), 1.0)
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "minute_bollinger_top",
                        "direction": "sell",
                        "strength": s,
                        "metadata": {
                            "position": float(pos),
                            "upper": float(upper.iloc[i]),
                            "close": float(close.iloc[i]),
                        },
                    }
                )
        return pd.DataFrame(signals)


class MinuteVolumeBreakoutSignal(SignalBase):
    name = "minute_volume_breakout"
    signal_type = "intraday"
    description = "Volume breakout on 5-min bars (5分钟级别成交量突破信号)"
    timeframe = "minute"

    def __init__(self, window: int = 20, multiplier: float = 2.0, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.multiplier = multiplier

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_minute(symbol, date=end_date, freq="5min")
        if df.empty or "volume" not in df.columns or len(df) < self.window:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        df = df.sort_index()
        vol = df["volume"].astype(float)
        avg_vol = vol.rolling(self.window, min_periods=min(self.window, 5)).mean()
        ratio = vol / avg_vol.replace(0, np.nan)
        prev_close = df["close"].shift(1)
        signals = []
        for i in range(self.window, len(df)):
            r = ratio.iloc[i]
            if pd.isna(r) or r < self.multiplier:
                continue
            denom = max(self.multiplier, 1e-10)
            if df["close"].iloc[i] > prev_close.iloc[i]:
                s = min((r - self.multiplier) / denom, 1.0)
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "minute_volume_surge_bullish",
                        "direction": "buy",
                        "strength": max(s, 0.3),
                        "metadata": {
                            "ratio": float(r),
                            "volume": float(vol.iloc[i]),
                            "avg_vol": float(avg_vol.iloc[i]),
                        },
                    }
                )
            else:
                s = min((r - self.multiplier) / denom, 1.0)
                signals.append(
                    {
                        "date": df.index[i],
                        "type": "minute_volume_surge_bearish",
                        "direction": "sell",
                        "strength": max(s, 0.3),
                        "metadata": {
                            "ratio": float(r),
                            "volume": float(vol.iloc[i]),
                            "avg_vol": float(avg_vol.iloc[i]),
                        },
                    }
                )
        return pd.DataFrame(signals)


__all__ = [
    "MinuteBollingerBreakoutSignal",
    "MinuteMACDSignal",
    "MinuteMACrossSignal",
    "MinuteRSISignal",
    "MinuteVolumeBreakoutSignal",
]
