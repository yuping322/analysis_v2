"""
K线形态信号

检测常见K线形态事件：金叉/死叉、跳空、三连阳/阴等
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..indicators import cross_down, cross_up, ema, ma
from .base import SignalBase

logger = logging.getLogger(__name__)


def _strict_local_extrema(arr: np.ndarray, side: str = "high") -> list[int]:
    """Strict 5-point local extrema detector.

    A point ``i`` is a local high (or low) if it is **strictly** greater (or
    less) than its four immediate neighbours at ``i-2, i-1, i+1, i+2``.

    This is intentionally **different** from
    :func:`analysis_v2.signals.divergence._find_local_extrema`, which uses a
    rolling-window maximum (``window=5``) plus ``> i-1, i-2`` checks; that
    version treats window ties as ``True`` whereas this strict version does
    not. See ``docs/refactor/signals_consolidation_plan.md`` for context.
    """
    if side not in ("high", "low"):
        raise ValueError(f"side must be 'high' or 'low', got {side!r}")
    n = len(arr)
    if n < 5:
        return []
    center = arr[2:-2]
    if side == "high":
        mask = (
            (center > arr[1:-3])
            & (center > arr[3:-1])
            & (center > arr[:-4])
            & (center > arr[4:])
        )
    else:
        mask = (
            (center < arr[1:-3])
            & (center < arr[3:-1])
            & (center < arr[:-4])
            & (center < arr[4:])
        )
    return (np.flatnonzero(mask) + 2).tolist()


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


class HeadShouldersTopSignal(SignalBase):
    name = "head_shoulders_top"
    signal_type = "pattern"
    description = "头肩顶形态反转信号"

    def __init__(self, lookback: int = 60, data_source=None):
        super().__init__(data_source)
        self.lookback = lookback

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            df = self.data_source.get_stock_daily(
                symbol, end_date=end_date, count=self.lookback + 10
            )
            if df.empty or len(df) < self.lookback:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )
            needed = ["close", "high", "low"]
            if any(c not in df.columns for c in needed):
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            high = df["high"].values
            low = df["low"].values
            close = df["close"].values

            peaks = [(i, high[i]) for i in _strict_local_extrema(high, side="high")]

            if len(peaks) < 3:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            n = len(high)
            region_size = n // 3
            left_region = [(idx, val) for idx, val in peaks if idx < region_size]
            center_region = [
                (idx, val) for idx, val in peaks if region_size <= idx < 2 * region_size
            ]
            right_region = [(idx, val) for idx, val in peaks if idx >= 2 * region_size]

            if not (left_region and center_region and right_region):
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            left_peak = max(left_region, key=lambda x: x[1])
            head_peak = max(center_region, key=lambda x: x[1])
            right_peak = max(right_region, key=lambda x: x[1])

            if not (left_peak[1] < head_peak[1] and right_peak[1] < head_peak[1]):
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            low_lh = np.min(low[left_peak[0] : head_peak[0] + 1])
            low_hr = np.min(low[head_peak[0] : right_peak[0] + 1])
            neckline = min(low_lh, low_hr)

            last_close = close[-1]
            if last_close >= neckline:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            strength = min((neckline - last_close) / last_close * 10, 1.0)
            date = df.index[-1] if "date" not in df.columns else df["date"].iloc[-1]

            signals = [
                {
                    "date": date,
                    "type": "head_shoulders_top",
                    "direction": "sell",
                    "strength": strength,
                    "metadata": {
                        "head_price": float(head_peak[1]),
                        "neckline": float(neckline),
                        "left_shoulder": float(left_peak[1]),
                        "right_shoulder": float(right_peak[1]),
                    },
                }
            ]
            return pd.DataFrame(signals)
        except Exception as e:
            logger.warning(
                "HeadShouldersTopSignal detection failed for %s: %s", symbol, e
            )
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )


class HeadShouldersBottomSignal(SignalBase):
    name = "head_shoulders_bottom"
    signal_type = "pattern"
    description = "头肩底形态反转信号"

    def __init__(self, lookback: int = 60, data_source=None):
        super().__init__(data_source)
        self.lookback = lookback

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            df = self.data_source.get_stock_daily(
                symbol, end_date=end_date, count=self.lookback + 10
            )
            if df.empty or len(df) < self.lookback:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )
            needed = ["close", "high", "low"]
            if any(c not in df.columns for c in needed):
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            high = df["high"].values
            low = df["low"].values
            close = df["close"].values

            troughs = [(i, low[i]) for i in _strict_local_extrema(low, side="low")]

            if len(troughs) < 3:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            n = len(low)
            region_size = n // 3
            left_region = [(idx, val) for idx, val in troughs if idx < region_size]
            center_region = [
                (idx, val)
                for idx, val in troughs
                if region_size <= idx < 2 * region_size
            ]
            right_region = [
                (idx, val) for idx, val in troughs if idx >= 2 * region_size
            ]

            if not (left_region and center_region and right_region):
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            left_trough = min(left_region, key=lambda x: x[1])
            head_trough = min(center_region, key=lambda x: x[1])
            right_trough = min(right_region, key=lambda x: x[1])

            if not (
                left_trough[1] > head_trough[1] and right_trough[1] > head_trough[1]
            ):
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            high_lh = np.max(high[left_trough[0] : head_trough[0] + 1])
            high_hr = np.max(high[head_trough[0] : right_trough[0] + 1])
            neckline = max(high_lh, high_hr)

            last_close = close[-1]
            if last_close <= neckline:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            strength = min((last_close - neckline) / neckline * 10, 1.0)
            date = df.index[-1] if "date" not in df.columns else df["date"].iloc[-1]

            signals = [
                {
                    "date": date,
                    "type": "head_shoulders_bottom",
                    "direction": "buy",
                    "strength": strength,
                    "metadata": {
                        "head_price": float(head_trough[1]),
                        "neckline": float(neckline),
                        "left_shoulder": float(left_trough[1]),
                        "right_shoulder": float(right_trough[1]),
                    },
                }
            ]
            return pd.DataFrame(signals)
        except Exception as e:
            logger.warning(
                "HeadShouldersBottomSignal detection failed for %s: %s", symbol, e
            )
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )


class TriangleBreakoutSignal(SignalBase):
    name = "triangle_breakout"
    signal_type = "pattern"
    description = "收敛三角形突破信号"

    def __init__(self, lookback: int = 30, min_touch: int = 2, data_source=None):
        super().__init__(data_source)
        self.lookback = lookback
        self.min_touch = min_touch

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            df = self.data_source.get_stock_daily(
                symbol, end_date=end_date, count=self.lookback + 10
            )
            if df.empty or len(df) < self.lookback:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )
            needed = ["close", "high", "low"]
            if any(c not in df.columns for c in needed):
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            high = df["high"].values
            low = df["low"].values
            close = df["close"].values

            peaks_idx = _strict_local_extrema(high, side="high")
            troughs_idx = _strict_local_extrema(low, side="low")

            if len(peaks_idx) < self.min_touch or len(troughs_idx) < self.min_touch:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            peak_vals = high[peaks_idx]
            trough_vals = low[troughs_idx]

            if len(peaks_idx) >= 2:
                high_slope = np.polyfit(peaks_idx, peak_vals, 1)[0]
            else:
                high_slope = 0.0

            if len(troughs_idx) >= 2:
                low_slope = np.polyfit(troughs_idx, trough_vals, 1)[0]
            else:
                low_slope = 0.0

            is_converging = high_slope < 0 and low_slope > 0

            if not is_converging:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            last_high = high[peaks_idx[-1]]
            last_low = low[troughs_idx[-1]]
            last_close = close[-1]

            if last_close > last_high:
                breakout_pct = (last_close - last_high) / last_high
                direction = "buy"
            elif last_close < last_low:
                breakout_pct = (last_low - last_close) / last_low
                direction = "sell"
            else:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            strength = min(breakout_pct / 0.03, 1.0)
            date = df.index[-1] if "date" not in df.columns else df["date"].iloc[-1]

            signals = [
                {
                    "date": date,
                    "type": "triangle_breakout",
                    "direction": direction,
                    "strength": strength,
                    "metadata": {
                        "high_line_slope": float(high_slope),
                        "low_line_slope": float(low_slope),
                        "breakout_price": float(last_close),
                        "breakout_pct": float(breakout_pct),
                    },
                }
            ]
            return pd.DataFrame(signals)
        except Exception as e:
            logger.warning(
                "TriangleBreakoutSignal detection failed for %s: %s", symbol, e
            )
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )


class IslandReversalSignal(SignalBase):
    name = "island_reversal"
    signal_type = "pattern"
    description = "岛形反转信号"

    def __init__(self, gap_window: int = 2, data_source=None):
        super().__init__(data_source)
        self.gap_window = gap_window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        try:
            df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=60)
            if df.empty or len(df) < 3:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )
            needed = ["close", "high", "low", "open"]
            if any(c not in df.columns for c in needed):
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            high = df["high"].values
            low = df["low"].values

            gaps = []
            for i in range(1, len(df)):
                if low[i] > high[i - 1]:
                    gap_pct = (low[i] - high[i - 1]) / high[i - 1]
                    gaps.append((i, "up", gap_pct))
                elif high[i] < low[i - 1]:
                    gap_pct = (low[i - 1] - high[i]) / low[i - 1]
                    gaps.append((i, "down", gap_pct))

            if len(gaps) < 2:
                return pd.DataFrame(
                    columns=["date", "type", "direction", "strength", "metadata"]
                )

            for g1_idx, g1_type, g1_pct in gaps:
                for g2_idx, g2_type, g2_pct in gaps:
                    if g2_idx <= g1_idx:
                        continue
                    island_days = g2_idx - g1_idx - 1
                    if island_days > self.gap_window:
                        continue

                    if g1_type == "up" and g2_type == "down":
                        direction = "sell"
                        metadata = {
                            "gap1_type": "up",
                            "gap1_pct": float(g1_pct),
                            "gap2_type": "down",
                            "gap2_pct": float(g2_pct),
                            "island_days": island_days,
                        }
                    elif g1_type == "down" and g2_type == "up":
                        direction = "buy"
                        metadata = {
                            "gap1_type": "down",
                            "gap1_pct": float(g1_pct),
                            "gap2_type": "up",
                            "gap2_pct": float(g2_pct),
                            "island_days": island_days,
                        }
                    else:
                        continue

                    gap_size_avg = (abs(g1_pct) + abs(g2_pct)) / 2
                    strength = min(gap_size_avg / 0.02, 1.0)
                    date = (
                        df.index[g2_idx]
                        if "date" not in df.columns
                        else df["date"].iloc[g2_idx]
                    )

                    signals = [
                        {
                            "date": date,
                            "type": "island_reversal",
                            "direction": direction,
                            "strength": strength,
                            "metadata": metadata,
                        }
                    ]
                    return pd.DataFrame(signals)

            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
        except Exception as e:
            logger.warning(
                "IslandReversalSignal detection failed for %s: %s", symbol, e
            )
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )
