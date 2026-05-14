"""
K线形态信号
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .base import SignalBase


class DojiSignal(SignalBase):
    name = "doji"
    signal_type = "candlestick"
    description = "十字星形态"

    def __init__(
        self,
        body_ratio: float = 0.1,
        shadow_ratio_imbalance: float = 2.0,
        data_source=None,
    ):
        super().__init__(data_source)
        self.body_ratio = body_ratio
        self.shadow_ratio_imbalance = shadow_ratio_imbalance

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=60)
        if df.empty or len(df) < 2:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "open", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        body = abs(df["close"] - df["open"])
        amplitude = df["high"] - df["low"]
        amplitude = amplitude.replace(0, np.nan)
        is_doji = (body / amplitude) < self.body_ratio

        upper_shadow = df["high"] - df[["close", "open"]].max(axis=1)
        lower_shadow = df[["close", "open"]].min(axis=1) - df["low"]

        signals = []
        for i in range(1, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            if not is_doji.iloc[i]:
                continue
            if pd.isna(amplitude.iloc[i]) or amplitude.iloc[i] == 0:
                continue

            if (
                upper_shadow.iloc[i]
                > lower_shadow.iloc[i] * self.shadow_ratio_imbalance
            ):
                direction, sig_type = "sell", "gravestone_doji"
                strength = min(upper_shadow.iloc[i] / amplitude.iloc[i] * 2, 1.0)
            elif (
                lower_shadow.iloc[i]
                > upper_shadow.iloc[i] * self.shadow_ratio_imbalance
            ):
                direction, sig_type = "buy", "dragonfly_doji"
                strength = min(lower_shadow.iloc[i] / amplitude.iloc[i] * 2, 1.0)
            else:
                direction, sig_type = "hold", "neutral_doji"
                strength = 0.3

            signals.append(
                {
                    "date": date,
                    "type": sig_type,
                    "direction": direction,
                    "strength": strength,
                    "metadata": {
                        "body_ratio": float(body.iloc[i] / amplitude.iloc[i])
                        if amplitude.iloc[i] != 0
                        else 0,
                        "upper_shadow": upper_shadow.iloc[i],
                        "lower_shadow": lower_shadow.iloc[i],
                    },
                }
            )

        return pd.DataFrame(signals)


class HammerSignal(SignalBase):
    name = "hammer"
    signal_type = "candlestick"
    description = "锤头线（底部反转）"

    def __init__(
        self,
        body_ratio: float = 0.3,
        lower_shadow_mult: float = 2.0,
        downtrend_window: int = 5,
        data_source=None,
    ):
        super().__init__(data_source)
        self.body_ratio = body_ratio
        self.lower_shadow_mult = lower_shadow_mult
        self.downtrend_window = downtrend_window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=60)
        if df.empty or len(df) < self.downtrend_window + 1:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "open", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        body = abs(df["close"] - df["open"])
        amplitude = (df["high"] - df["low"]).replace(0, np.nan)
        lower_shadow = df[["close", "open"]].min(axis=1) - df["low"]
        upper_shadow = df["high"] - df[["close", "open"]].max(axis=1)

        prior_returns = df["close"].pct_change(self.downtrend_window)
        in_downtrend = prior_returns < -0.02

        signals = []
        for i in range(self.downtrend_window, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            if not in_downtrend.iloc[i]:
                continue
            if pd.isna(amplitude.iloc[i]) or amplitude.iloc[i] == 0:
                continue
            body_ratio_val = body.iloc[i] / amplitude.iloc[i]
            if body_ratio_val > self.body_ratio:
                continue
            if lower_shadow.iloc[i] < body.iloc[i] * self.lower_shadow_mult:
                continue
            if upper_shadow.iloc[i] > lower_shadow.iloc[i] * 0.5:
                continue

            signals.append(
                {
                    "date": date,
                    "type": "hammer",
                    "direction": "buy",
                    "strength": min(abs(prior_returns.iloc[i]) * 5, 1.0),
                    "metadata": {
                        "body_ratio": body_ratio_val,
                        "lower_shadow": lower_shadow.iloc[i],
                        "amplitude": amplitude.iloc[i],
                        "prior_return": prior_returns.iloc[i],
                    },
                }
            )

        return pd.DataFrame(signals)


class HangingManSignal(SignalBase):
    name = "hanging_man"
    signal_type = "candlestick"
    description = "吊颈线（顶部反转）"

    def __init__(
        self,
        body_ratio: float = 0.3,
        lower_shadow_mult: float = 2.0,
        uptrend_window: int = 5,
        data_source=None,
    ):
        super().__init__(data_source)
        self.body_ratio = body_ratio
        self.lower_shadow_mult = lower_shadow_mult
        self.uptrend_window = uptrend_window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=60)
        if df.empty or len(df) < self.uptrend_window + 1:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "open", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        body = abs(df["close"] - df["open"])
        amplitude = (df["high"] - df["low"]).replace(0, np.nan)
        lower_shadow = df[["close", "open"]].min(axis=1) - df["low"]
        upper_shadow = df["high"] - df[["close", "open"]].max(axis=1)

        prior_returns = df["close"].pct_change(self.uptrend_window)
        in_uptrend = prior_returns > 0.02

        signals = []
        for i in range(self.uptrend_window, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            if not in_uptrend.iloc[i]:
                continue
            if pd.isna(amplitude.iloc[i]) or amplitude.iloc[i] == 0:
                continue
            body_ratio_val = body.iloc[i] / amplitude.iloc[i]
            if body_ratio_val > self.body_ratio:
                continue
            if lower_shadow.iloc[i] < body.iloc[i] * self.lower_shadow_mult:
                continue
            if upper_shadow.iloc[i] > lower_shadow.iloc[i] * 0.5:
                continue

            signals.append(
                {
                    "date": date,
                    "type": "hanging_man",
                    "direction": "sell",
                    "strength": min(prior_returns.iloc[i] * 5, 1.0),
                    "metadata": {
                        "body_ratio": body_ratio_val,
                        "lower_shadow": lower_shadow.iloc[i],
                        "upper_shadow": upper_shadow.iloc[i],
                        "prior_return": prior_returns.iloc[i],
                    },
                }
            )

        return pd.DataFrame(signals)


class ShootingStarSignal(SignalBase):
    name = "shooting_star"
    signal_type = "candlestick"
    description = "射击之星（顶部反转）"

    def __init__(
        self,
        body_ratio: float = 0.3,
        upper_shadow_mult: float = 2.0,
        uptrend_window: int = 5,
        data_source=None,
    ):
        super().__init__(data_source)
        self.body_ratio = body_ratio
        self.upper_shadow_mult = upper_shadow_mult
        self.uptrend_window = uptrend_window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=60)
        if df.empty or len(df) < self.uptrend_window + 1:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "open", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        body = abs(df["close"] - df["open"])
        amplitude = (df["high"] - df["low"]).replace(0, np.nan)
        upper_shadow = df["high"] - df[["close", "open"]].max(axis=1)
        lower_shadow = df[["close", "open"]].min(axis=1) - df["low"]

        prior_returns = df["close"].pct_change(self.uptrend_window)
        in_uptrend = prior_returns > 0.02

        signals = []
        for i in range(self.uptrend_window, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            if not in_uptrend.iloc[i]:
                continue
            if pd.isna(amplitude.iloc[i]) or amplitude.iloc[i] == 0:
                continue
            body_ratio_val = body.iloc[i] / amplitude.iloc[i]
            if body_ratio_val > self.body_ratio:
                continue
            if upper_shadow.iloc[i] < body.iloc[i] * self.upper_shadow_mult:
                continue
            if lower_shadow.iloc[i] > upper_shadow.iloc[i] * 0.5:
                continue

            signals.append(
                {
                    "date": date,
                    "type": "shooting_star",
                    "direction": "sell",
                    "strength": min(prior_returns.iloc[i] * 5, 1.0),
                    "metadata": {
                        "body_ratio": body_ratio_val,
                        "upper_shadow": upper_shadow.iloc[i],
                        "open": df["open"].iloc[i],
                        "close": df["close"].iloc[i],
                    },
                }
            )

        return pd.DataFrame(signals)


class InvertedHammerSignal(SignalBase):
    name = "inverted_hammer"
    signal_type = "candlestick"
    description = "倒锤头（底部反转）"

    def __init__(
        self,
        body_ratio: float = 0.3,
        upper_shadow_mult: float = 2.0,
        downtrend_window: int = 5,
        data_source=None,
    ):
        super().__init__(data_source)
        self.body_ratio = body_ratio
        self.upper_shadow_mult = upper_shadow_mult
        self.downtrend_window = downtrend_window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=60)
        if df.empty or len(df) < self.downtrend_window + 1:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "open", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        body = abs(df["close"] - df["open"])
        amplitude = (df["high"] - df["low"]).replace(0, np.nan)
        upper_shadow = df["high"] - df[["close", "open"]].max(axis=1)
        lower_shadow = df[["close", "open"]].min(axis=1) - df["low"]

        prior_returns = df["close"].pct_change(self.downtrend_window)
        in_downtrend = prior_returns < -0.02

        signals = []
        for i in range(self.downtrend_window, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            if not in_downtrend.iloc[i]:
                continue
            if pd.isna(amplitude.iloc[i]) or amplitude.iloc[i] == 0:
                continue
            body_ratio_val = body.iloc[i] / amplitude.iloc[i]
            if body_ratio_val > self.body_ratio:
                continue
            if upper_shadow.iloc[i] < body.iloc[i] * self.upper_shadow_mult:
                continue
            if lower_shadow.iloc[i] > upper_shadow.iloc[i] * 0.5:
                continue

            signals.append(
                {
                    "date": date,
                    "type": "inverted_hammer",
                    "direction": "buy",
                    "strength": min(abs(prior_returns.iloc[i]) * 5, 1.0),
                    "metadata": {
                        "body_ratio": body_ratio_val,
                        "upper_shadow": upper_shadow.iloc[i],
                        "prior_return": prior_returns.iloc[i],
                    },
                }
            )

        return pd.DataFrame(signals)


class EngulfingSignal(SignalBase):
    name = "engulfing"
    signal_type = "candlestick"
    description = "吞没形态"

    def __init__(self, min_ratio: float = 1.0, data_source=None):
        super().__init__(data_source)
        self.min_ratio = min_ratio

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=60)
        if df.empty or len(df) < 2:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "open", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        prev_body = abs(df["close"].shift(1) - df["open"].shift(1))
        curr_body = abs(df["close"] - df["open"])
        prev_amplitude = (df["high"].shift(1) - df["low"].shift(1)).replace(0, np.nan)

        df["close"].shift(2)

        signals = []
        for i in range(1, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            if pd.isna(prev_amplitude.iloc[i]) or prev_amplitude.iloc[i] == 0:
                continue
            prev_open = df["open"].iloc[i - 1]
            prev_close = df["close"].iloc[i - 1]
            curr_open = df["open"].iloc[i]
            curr_close = df["close"].iloc[i]
            df["high"].iloc[i]
            df["low"].iloc[i]

            prev_bullish = prev_close > prev_open
            curr_body_val = curr_body.iloc[i]
            prev_body_val = prev_body.iloc[i]

            if curr_body_val < prev_body_val * self.min_ratio:
                continue

            if (
                prev_bullish
                and curr_close < curr_open
                and curr_open > prev_close
                and curr_close < prev_open
            ):
                signals.append(
                    {
                        "date": date,
                        "type": "bearish_engulfing",
                        "direction": "sell",
                        "strength": min(curr_body_val / prev_body_val * 0.5, 1.0)
                        if prev_body_val != 0
                        else 0.0,
                        "metadata": {
                            "prev_open": prev_open,
                            "prev_close": prev_close,
                            "curr_open": curr_open,
                            "curr_close": curr_close,
                        },
                    }
                )
            elif (
                not prev_bullish
                and curr_close > curr_open
                and curr_open < prev_close
                and curr_close > prev_open
            ):
                signals.append(
                    {
                        "date": date,
                        "type": "bullish_engulfing",
                        "direction": "buy",
                        "strength": min(curr_body_val / prev_body_val * 0.5, 1.0)
                        if prev_body_val != 0
                        else 0.0,
                        "metadata": {
                            "prev_open": prev_open,
                            "prev_close": prev_close,
                            "curr_open": curr_open,
                            "curr_close": curr_close,
                        },
                    }
                )

        return pd.DataFrame(signals)


class HaramiSignal(SignalBase):
    name = "harami"
    signal_type = "candlestick"
    description = "孕线形态"

    def __init__(self, min_prior_body: float = 2.0, data_source=None):
        super().__init__(data_source)
        self.min_prior_body = min_prior_body

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=60)
        if df.empty or len(df) < 2:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "open"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        signals = []
        for i in range(1, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            prev_open = df["open"].iloc[i - 1]
            prev_close = df["close"].iloc[i - 1]
            curr_open = df["open"].iloc[i]
            curr_close = df["close"].iloc[i]

            prev_body = abs(prev_close - prev_open)
            curr_body = abs(curr_close - curr_open)
            if prev_body == 0:
                continue

            if curr_body > prev_body / self.min_prior_body:
                continue
            if curr_open <= min(prev_open, prev_close) or curr_close >= max(
                prev_open, prev_close
            ):
                continue
            prev_bullish = prev_close > prev_open

            if prev_bullish and curr_close <= curr_open:
                signals.append(
                    {
                        "date": date,
                        "type": "bearish_harami",
                        "direction": "sell",
                        "strength": 0.6,
                        "metadata": {
                            "prev_open": prev_open,
                            "prev_close": prev_close,
                            "curr_open": curr_open,
                            "curr_close": curr_close,
                        },
                    }
                )
            elif not prev_bullish and curr_close > curr_open:
                signals.append(
                    {
                        "date": date,
                        "type": "bullish_harami",
                        "direction": "buy",
                        "strength": 0.6,
                        "metadata": {
                            "prev_open": prev_open,
                            "prev_close": prev_close,
                            "curr_open": curr_open,
                            "curr_close": curr_close,
                        },
                    }
                )

        return pd.DataFrame(signals)


class MorningStarSignal(SignalBase):
    name = "morning_star"
    signal_type = "candlestick"
    description = "晨星形态"

    def __init__(
        self, gap_ratio: float = 0.0, penetration: float = 0.5, data_source=None
    ):
        super().__init__(data_source)
        self.gap_ratio = gap_ratio
        self.penetration = penetration

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=60)
        if df.empty or len(df) < 3:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "open"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        signals = []
        for i in range(2, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            c1_close, c1_open = df["close"].iloc[i - 2], df["open"].iloc[i - 2]
            c2_close, c2_open = df["close"].iloc[i - 1], df["open"].iloc[i - 1]
            c3_close, c3_open = df["close"].iloc[i], df["open"].iloc[i]

            day1_bearish = c1_close < c1_open
            day2_small_body = abs(c2_close - c2_open) < abs(c1_close - c1_open)
            day3_bullish = c3_close > c3_open

            if not (day1_bearish and day2_small_body and day3_bullish):
                continue

            c2_high = max(c2_close, c2_open)
            if c2_high >= c1_close * (1 - self.gap_ratio):
                continue

            mid_day1 = (c1_close + c1_open) / 2
            if c3_close <= mid_day1:
                continue

            strength = min(
                (c3_close - mid_day1) / max(abs(c1_close - c1_open), 1e-12), 1.0
            )
            if pd.isna(strength):
                continue
            signals.append(
                {
                    "date": date,
                    "type": "morning_star",
                    "direction": "buy",
                    "strength": strength,
                    "metadata": {
                        "day1_close": c1_close,
                        "day2_close": c2_close,
                        "day3_close": c3_close,
                    },
                }
            )

        return pd.DataFrame(signals)


class EveningStarSignal(SignalBase):
    name = "evening_star"
    signal_type = "candlestick"
    description = "暮星形态"

    def __init__(
        self, gap_ratio: float = 0.0, penetration: float = 0.5, data_source=None
    ):
        super().__init__(data_source)
        self.gap_ratio = gap_ratio
        self.penetration = penetration

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=60)
        if df.empty or len(df) < 3:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "open"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        signals = []
        for i in range(2, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            c1_close, c1_open = df["close"].iloc[i - 2], df["open"].iloc[i - 2]
            c2_close, c2_open = df["close"].iloc[i - 1], df["open"].iloc[i - 1]
            c3_close, c3_open = df["close"].iloc[i], df["open"].iloc[i]

            day1_bullish = c1_close > c1_open
            day2_small_body = abs(c2_close - c2_open) < abs(c1_close - c1_open)
            day3_bearish = c3_close < c3_open

            if not (day1_bullish and day2_small_body and day3_bearish):
                continue

            c2_high = max(c2_close, c2_open)
            if c2_high <= c1_close * (1 + self.gap_ratio):
                continue

            mid_day1 = (c1_close + c1_open) / 2
            if c3_close >= mid_day1:
                continue

            strength = min(
                (mid_day1 - c3_close) / max(abs(c1_close - c1_open), 1e-12), 1.0
            )
            if pd.isna(strength):
                continue
            signals.append(
                {
                    "date": date,
                    "type": "evening_star",
                    "direction": "sell",
                    "strength": strength,
                    "metadata": {
                        "day1_close": c1_close,
                        "day2_close": c2_close,
                        "day3_close": c3_close,
                    },
                }
            )

        return pd.DataFrame(signals)


class PiercingLineSignal(SignalBase):
    name = "piercing_line"
    signal_type = "candlestick"
    description = "刺透形态（底部反转）"

    def __init__(self, penetration: float = 0.5, data_source=None):
        super().__init__(data_source)
        self.penetration = penetration

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=60)
        if df.empty or len(df) < 2:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "open"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        signals = []
        for i in range(1, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            d1_open, d1_close = df["open"].iloc[i - 1], df["close"].iloc[i - 1]
            d2_open, d2_close = df["open"].iloc[i], df["close"].iloc[i]

            if d1_close >= d1_open or d2_close <= d2_open:
                continue
            if d2_open <= d1_close:
                continue

            mid = (d1_open + d1_close) / 2
            if d2_close <= mid:
                continue

            strength = min((d2_close - mid) / max(abs(d1_close - d1_open), 1e-12), 1.0)
            if pd.isna(strength):
                continue
            signals.append(
                {
                    "date": date,
                    "type": "piercing_line",
                    "direction": "buy",
                    "strength": strength,
                    "metadata": {
                        "d1_open": d1_open,
                        "d1_close": d1_close,
                        "d2_open": d2_open,
                        "d2_close": d2_close,
                    },
                }
            )

        return pd.DataFrame(signals)


class DarkCloudCoverSignal(SignalBase):
    name = "dark_cloud_cover"
    signal_type = "candlestick"
    description = "乌云盖顶（顶部反转）"

    def __init__(self, penetration: float = 0.5, data_source=None):
        super().__init__(data_source)
        self.penetration = penetration

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=60)
        if df.empty or len(df) < 2:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "open"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        signals = []
        for i in range(1, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            d1_open, d1_close = df["open"].iloc[i - 1], df["close"].iloc[i - 1]
            d2_open, d2_close = df["open"].iloc[i], df["close"].iloc[i]

            if d1_close <= d1_open or d2_close >= d2_open:
                continue
            if d2_open <= d1_close:
                continue

            mid = (d1_open + d1_close) / 2
            if d2_close >= mid:
                continue

            strength = min((mid - d2_close) / max(abs(d1_close - d1_open), 1e-12), 1.0)
            if pd.isna(strength):
                continue
            signals.append(
                {
                    "date": date,
                    "type": "dark_cloud_cover",
                    "direction": "sell",
                    "strength": strength,
                    "metadata": {
                        "d1_open": d1_open,
                        "d1_close": d1_close,
                        "d2_open": d2_open,
                        "d2_close": d2_close,
                    },
                }
            )

        return pd.DataFrame(signals)


class ThreeWhiteBlackSignal(SignalBase):
    name = "three_wb"
    signal_type = "candlestick"
    description = "三白兵/三黑鸦形态"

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
        bearish = df["close"] < df["open"]

        if self.min_body_ratio > 0:
            body = abs(df["close"] - df["open"])
            amplitude = (df["high"] - df["low"]).replace(0, np.nan)
            body_strong = (body / amplitude) >= self.min_body_ratio
            bullish = bullish & body_strong
            bearish = bearish & body_strong

        three_white = bullish & bullish.shift(1) & bullish.shift(2)
        three_black = bearish & bearish.shift(1) & bearish.shift(2)

        signals = []
        for i in range(2, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            if three_white.iloc[i]:
                cum_return = df["close"].iloc[i] / df["close"].iloc[i - 2] - 1
                signals.append(
                    {
                        "date": date,
                        "type": "three_white_soldiers",
                        "direction": "buy",
                        "strength": min(abs(cum_return) / 0.05, 1.0),
                        "metadata": {"cum_return": cum_return},
                    }
                )
            elif three_black.iloc[i]:
                cum_return = df["close"].iloc[i] / df["close"].iloc[i - 2] - 1
                signals.append(
                    {
                        "date": date,
                        "type": "three_black_crows",
                        "direction": "sell",
                        "strength": min(abs(cum_return) / 0.05, 1.0),
                        "metadata": {"cum_return": cum_return},
                    }
                )

        return pd.DataFrame(signals)


__all__ = [
    "DarkCloudCoverSignal",
    "DojiSignal",
    "EngulfingSignal",
    "EveningStarSignal",
    "HammerSignal",
    "HangingManSignal",
    "HaramiSignal",
    "InvertedHammerSignal",
    "MorningStarSignal",
    "PiercingLineSignal",
    "ShootingStarSignal",
    "ThreeWhiteBlackSignal",
]
