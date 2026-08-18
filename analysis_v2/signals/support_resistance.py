from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import hhv, llv
from .base import SignalBase


class SupportBounceSignal(SignalBase):
    name = "support_bounce"
    signal_type = "sr"
    description = "支撑位反弹信号"

    def __init__(self, window: int = 20, tolerance: float = 0.02, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.tolerance = tolerance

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

        low = df["low"]
        close = df["close"]
        n_day_low = llv(low, self.window)

        signals = []
        for i in range(self.window, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            if pd.isna(n_day_low.iloc[i]):
                continue
            if close.iloc[i] > n_day_low.iloc[i] * (1 + self.tolerance):
                prev_low = n_day_low.iloc[i - 1] if i > 0 else n_day_low.iloc[i]
                if prev_low == n_day_low.iloc[i - 1] and i > 0:
                    signals.append(
                        {
                            "date": date,
                            "type": "support_bounce",
                            "direction": "buy",
                            "strength": min(
                                (close.iloc[i] - n_day_low.iloc[i])
                                / (n_day_low.iloc[i] * self.tolerance),
                                1.0,
                            ),
                            "metadata": {
                                "support_level": n_day_low.iloc[i],
                                "current_price": close.iloc[i],
                                "window": self.window,
                                "tolerance": self.tolerance,
                            },
                        }
                    )

        return pd.DataFrame(signals)


class ResistanceBreakSignal(SignalBase):
    name = "resistance_break"
    signal_type = "sr"
    description = "阻力位突破信号"

    def __init__(self, window: int = 20, vol_confirm: bool = True, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.vol_confirm = vol_confirm

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.window + 10
        )
        if df.empty or len(df) < self.window:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low", "volume"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        high = df["high"]
        close = df["close"]
        volume = df["volume"]
        n_day_high = hhv(high.shift(1), self.window)
        avg_volume = volume.rolling(window=self.window).mean()

        signals = []
        for i in range(self.window, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            if pd.isna(n_day_high.iloc[i]):
                continue
            if close.iloc[i] > n_day_high.iloc[i]:
                strength = 1.0
                metadata = {
                    "resistance_level": n_day_high.iloc[i],
                    "current_price": close.iloc[i],
                    "window": self.window,
                }
                if (
                    self.vol_confirm
                    and not pd.isna(avg_volume.iloc[i])
                    and avg_volume.iloc[i] > 0
                ):
                    vol_ratio = volume.iloc[i] / avg_volume.iloc[i]
                    metadata["vol_ratio"] = vol_ratio
                    if vol_ratio > 1.5:
                        strength = min(strength + 0.5, 1.0)
                        metadata["volume_confirmed"] = True
                    else:
                        strength = strength * 0.5
                        metadata["volume_confirmed"] = False
                signals.append(
                    {
                        "date": date,
                        "type": "resistance_break",
                        "direction": "buy"
                        if not self.vol_confirm or (metadata.get("volume_confirmed"))
                        else "hold",
                        "strength": strength,
                        "metadata": metadata,
                    }
                )

        return pd.DataFrame(signals)


class PivotPointSignal(SignalBase):
    name = "pivot_points"
    signal_type = "sr"
    description = "枢轴点支撑阻力信号"

    def __init__(self, pivot_type: str = "camarilla", data_source=None):
        super().__init__(data_source)
        self.pivot_type = pivot_type

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=5)
        if df.empty or len(df) < 2:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low", "open"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        last = df.iloc[-1]
        prev = df.iloc[-2]
        H, L, C = prev["high"], prev["low"], prev["close"]

        R1 = C + (H - L) * 1.1 / 12
        R2 = C + (H - L) * 1.1 / 6
        R3 = C + (H - L) * 1.1 / 4
        R4 = C + (H - L) * 1.1 / 2
        S1 = C - (H - L) * 1.1 / 12
        S2 = C - (H - L) * 1.1 / 6
        S3 = C - (H - L) * 1.1 / 4
        S4 = C - (H - L) * 1.1 / 2

        close = last["close"]
        open_ = last["open"]

        signals = []
        levels = {
            "R4": R4,
            "R3": R3,
            "R2": R2,
            "R1": R1,
            "S1": S1,
            "S2": S2,
            "S3": S3,
            "S4": S4,
        }

        for name, level in levels.items():
            dist = abs(close - level) / level
            if dist < 0.005:
                is_resistance = name.startswith("R")
                signals.append(
                    {
                        "date": df.index[-1]
                        if "date" not in df.columns
                        else last.get("date", df.index[-1]),
                        "type": "pivot_near",
                        "direction": "sell" if is_resistance else "buy",
                        "strength": 1.0 - dist * 200,
                        "metadata": {
                            "pivot_type": self.pivot_type,
                            "level_name": name,
                            "level_value": level,
                            "current_price": close,
                        },
                    }
                )

        if open_ <= R1 and close > R1:
            signals.append(
                {
                    "date": df.index[-1]
                    if "date" not in df.columns
                    else last.get("date", df.index[-1]),
                    "type": "pivot_cross",
                    "direction": "buy",
                    "strength": 0.8,
                    "metadata": {
                        "pivot_type": self.pivot_type,
                        "cross_level": "R1",
                        "level_value": R1,
                        "current_price": close,
                    },
                }
            )
        elif open_ >= S1 and close < S1:
            signals.append(
                {
                    "date": df.index[-1]
                    if "date" not in df.columns
                    else last.get("date", df.index[-1]),
                    "type": "pivot_cross",
                    "direction": "sell",
                    "strength": 0.8,
                    "metadata": {
                        "pivot_type": self.pivot_type,
                        "cross_level": "S1",
                        "level_value": S1,
                        "current_price": close,
                    },
                }
            )

        return pd.DataFrame(signals)


class FibonacciRetraceSignal(SignalBase):
    name = "fibonacci"
    signal_type = "sr"
    description = "斐波那契回调信号"

    def __init__(self, auto_swing_window: int = 20, data_source=None):
        super().__init__(data_source)
        self.auto_swing_window = auto_swing_window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.auto_swing_window + 10
        )
        if df.empty or len(df) < self.auto_swing_window:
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

        swing_high = hhv(high, self.auto_swing_window)
        swing_low = llv(low, self.auto_swing_window)

        fib_levels_map = {
            0.0: 0.0,
            0.236: 0.236,
            0.382: 0.382,
            0.5: 0.5,
            0.618: 0.618,
            0.786: 0.786,
            1.0: 1.0,
        }

        signals = []
        for i in range(self.auto_swing_window, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            sh = swing_high.iloc[i]
            sl = swing_low.iloc[i]
            if pd.isna(sh) or pd.isna(sl) or sh == sl:
                continue

            diff = sh - sl
            current_close = close.iloc[i]

            for _fib_key, fib_ratio in fib_levels_map.items():
                fib_price = sh - diff * fib_ratio
                dist = abs(current_close - fib_price) / fib_price

                if dist < 0.01:
                    if current_close <= fib_price:
                        strength = 0.5
                        is_key_level = abs(fib_ratio - 0.618) < 0.001
                        if is_key_level:
                            strength = 0.8
                        signals.append(
                            {
                                "date": date,
                                "type": "fibonacci_support"
                                if is_key_level
                                else "fibonacci_bounce",
                                "direction": "buy",
                                "strength": strength,
                                "metadata": {
                                    "fib_level": fib_ratio,
                                    "fib_price": fib_price,
                                    "swing_high": sh,
                                    "swing_low": sl,
                                    "current_price": current_close,
                                },
                            }
                        )
                    else:
                        is_key_level = abs(fib_ratio - 0.618) < 0.001
                        strength = 0.7 if is_key_level else 0.3
                        signals.append(
                            {
                                "date": date,
                                "type": "fibonacci_break"
                                if is_key_level
                                else "fibonacci_resistance",
                                "direction": "sell" if fib_ratio > 0.5 else "buy",
                                "strength": strength,
                                "metadata": {
                                    "fib_level": fib_ratio,
                                    "fib_price": fib_price,
                                    "swing_high": sh,
                                    "swing_low": sl,
                                    "current_price": current_close,
                                },
                            }
                        )
                    break

        return pd.DataFrame(signals)


class RoundNumberSignal(SignalBase):
    name = "round_number"
    signal_type = "sr"
    description = "整数关口支撑阻力信号"

    def __init__(self, tolerance_pct: float = 0.5, data_source=None):
        super().__init__(data_source)
        self.tolerance_pct = tolerance_pct

    def _get_round_levels(self, price: float):
        levels = []
        if pd.isna(price) or np.isinf(price) or price <= 0:
            return []
        if price < 10:
            for level in [round(price), round(price * 2) / 2, round(price * 4) / 4]:
                if level > 0:
                    levels.append(level)
        elif price < 100:
            levels = [round(price / 5) * 5, round(price / 10) * 10]
        elif price < 1000:
            levels = [round(price / 50) * 50, round(price / 100) * 100]
        else:
            levels = [
                round(price / 100) * 100,
                round(price / 500) * 500,
                round(price / 1000) * 1000,
            ]
        return sorted(set(levels))

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=30)
        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low", "volume"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        close = df["close"]
        volume = df["volume"]
        avg_volume = volume.rolling(window=20).mean()

        signals = []
        for i in range(1, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            current_close = close.iloc[i]
            prev_close = close.iloc[i - 1]

            round_levels = self._get_round_levels(current_close)
            for level in round_levels:
                dist = abs(current_close - level) / level * 100
                if dist <= self.tolerance_pct:
                    direction = "buy" if current_close > prev_close else "sell"
                    sig_type = (
                        "round_support" if direction == "buy" else "round_resistance"
                    )
                    vol_ratio = (
                        volume.iloc[i] / avg_volume.iloc[i]
                        if not pd.isna(avg_volume.iloc[i]) and avg_volume.iloc[i] > 0
                        else 1.0
                    )
                    strength = min(
                        (1 - dist / self.tolerance_pct)
                        * (0.5 + 0.5 * min(vol_ratio, 2.0) / 2.0),
                        1.0,
                    )
                    signals.append(
                        {
                            "date": date,
                            "type": sig_type,
                            "direction": direction,
                            "strength": strength,
                            "metadata": {
                                "round_level": level,
                                "distance_pct": dist,
                                "current_price": current_close,
                                "tolerance_pct": self.tolerance_pct,
                            },
                        }
                    )
                    break

        return pd.DataFrame(signals)


__all__ = [
    "FibonacciRetraceSignal",
    "PivotPointSignal",
    "ResistanceBreakSignal",
    "RoundNumberSignal",
    "SupportBounceSignal",
]
