from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import boll, ma, macd, rsi
from .base import SignalBase


def _get_weekly(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "date" in df.columns:
        df = df.set_index("date")
    weekly = df.resample("W").agg(
        {"close": "last", "high": "max", "low": "min", "volume": "sum"}
    )
    return weekly.dropna()


class MTFCrossSignal(SignalBase):
    name = "mtf_ma_cross"
    signal_type = "multi_tf"
    description = "多时间周期均线交叉信号"

    def __init__(self, fast: int = 5, slow: int = 20, data_source=None):
        super().__init__(data_source)
        self.fast = fast
        self.slow = slow

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        daily_count = self.slow + 10
        weekly_count = self.slow * 5 + 20
        count = max(daily_count, weekly_count)
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=count)
        if df.empty or len(df) < self.slow:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low", "volume"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        weekly = _get_weekly(df)
        close = (
            df["close"] if "date" not in df.columns else df.set_index("date")["close"]
        )
        weekly_close = weekly["close"]

        daily_fast = ma(close, self.fast)
        daily_slow = ma(close, self.slow)
        weekly_fast = ma(weekly_close, self.fast)
        weekly_slow = ma(weekly_close, self.slow)

        daily_bull = daily_fast > daily_slow
        weekly_bull = weekly_fast > weekly_slow

        signals = []
        min_len = min(len(daily_bull), len(weekly_bull))
        daily_index = close.index[-min_len:] if len(close) >= min_len else close.index
        weekly_lookup = {d: w for d, w in zip(weekly_close.index, weekly_bull, strict=False)}

        for i in range(-min_len, 0):
            d = daily_index[i]
            date = d
            db = daily_bull.iloc[i]
            wb_val = None
            for wd, wbv in sorted(weekly_lookup.items()):
                if wd <= d:
                    wb_val = wbv
            if wb_val is None:
                continue

            resonance = (1 if db else 0) + (1 if wb_val else 0)
            if resonance == 0:
                continue

            last_close = close.iloc[i]
            direction = "buy" if db else "sell"
            strength = resonance / 2.0

            signals.append(
                {
                    "date": date,
                    "type": "mtf_ma_cross",
                    "direction": direction,
                    "strength": strength,
                    "metadata": {
                        "resonance": resonance,
                        "daily_bullish": bool(db),
                        "weekly_bullish": bool(wb_val),
                        "fast": self.fast,
                        "slow": self.slow,
                        "close": last_close,
                    },
                }
            )

        return pd.DataFrame(signals)


class MTFRSISignal(SignalBase):
    name = "mtf_rsi"
    signal_type = "multi_tf"
    description = "多时间周期RSI信号"

    def __init__(self, window: int = 14, data_source=None):
        super().__init__(data_source)
        self.window = window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        count = self.window * 5 + 20
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=count)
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

        weekly = _get_weekly(df)
        close = (
            df["close"] if "date" not in df.columns else df.set_index("date")["close"]
        )
        weekly_close = weekly["close"]

        daily_rsi = rsi(close, self.window)
        weekly_rsi = rsi(weekly_close, self.window)

        signals = []
        for i in range(self.window, len(daily_rsi)):
            date = daily_rsi.index[i]
            dr = daily_rsi.iloc[i]
            if pd.isna(dr):
                continue

            wr_val = None
            for wd, wrv in zip(weekly_rsi.index, weekly_rsi, strict=False):
                if wd <= date:
                    wr_val = wrv
            if wr_val is None or pd.isna(wr_val):
                continue

            daily_oversold = dr <= 30
            daily_overbought = dr >= 70
            weekly_oversold = wr_val <= 30
            weekly_overbought = wr_val >= 70

            if daily_oversold and weekly_oversold:
                signals.append(
                    {
                        "date": date,
                        "type": "mtf_rsi",
                        "direction": "buy",
                        "strength": 1.0,
                        "metadata": {
                            "daily_rsi": dr,
                            "weekly_rsi": wr_val,
                            "agreement": 2,
                        },
                    }
                )
            elif daily_overbought and weekly_overbought:
                signals.append(
                    {
                        "date": date,
                        "type": "mtf_rsi",
                        "direction": "sell",
                        "strength": 1.0,
                        "metadata": {
                            "daily_rsi": dr,
                            "weekly_rsi": wr_val,
                            "agreement": 2,
                        },
                    }
                )
            elif daily_oversold or weekly_oversold:
                signals.append(
                    {
                        "date": date,
                        "type": "mtf_rsi",
                        "direction": "buy",
                        "strength": 0.5,
                        "metadata": {
                            "daily_rsi": dr,
                            "weekly_rsi": wr_val,
                            "agreement": 1,
                        },
                    }
                )
            elif daily_overbought or weekly_overbought:
                signals.append(
                    {
                        "date": date,
                        "type": "mtf_rsi",
                        "direction": "sell",
                        "strength": 0.5,
                        "metadata": {
                            "daily_rsi": dr,
                            "weekly_rsi": wr_val,
                            "agreement": 1,
                        },
                    }
                )

        return pd.DataFrame(signals)


class MTFMACDSignal(SignalBase):
    name = "mtf_macd"
    signal_type = "multi_tf"
    description = "多时间周期MACD信号"

    def __init__(
        self, fast: int = 12, slow: int = 26, signal: int = 9, data_source=None
    ):
        super().__init__(data_source)
        self.fast = fast
        self.slow = slow
        self.signal = signal

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        count = self.slow * 5 + 20
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=count)
        if df.empty or len(df) < self.slow:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low", "volume"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        weekly = _get_weekly(df)
        close = (
            df["close"] if "date" not in df.columns else df.set_index("date")["close"]
        )
        weekly_close = weekly["close"]

        daily_dif, daily_dea, _ = macd(close, self.fast, self.slow, self.signal)
        weekly_dif, weekly_dea, _ = macd(
            weekly_close, self.fast, self.slow, self.signal
        )

        signals = []
        for i in range(self.slow, len(daily_dif)):
            date = daily_dif.index[i]
            dd = daily_dif.iloc[i]
            dde = daily_dea.iloc[i]
            if pd.isna(dd) or pd.isna(dde):
                continue

            wd_val, wde_val = None, None
            for wd, wdv, wdev in zip(weekly_dif.index, weekly_dif, weekly_dea, strict=False):
                if wd <= date:
                    wd_val, wde_val = wdv, wdev
            if wd_val is None or wde_val is None or pd.isna(wd_val) or pd.isna(wde_val):
                continue

            daily_bull = dd > dde
            weekly_bull = wd_val > wde_val

            score = (1 if daily_bull else 0) + (1 if weekly_bull else 0)

            if score == 2:
                direction = "buy"
                strength = 1.0
            elif score == 0:
                direction = "sell"
                strength = 1.0
            else:
                direction = "hold"
                strength = 0.5

            signals.append(
                {
                    "date": date,
                    "type": "mtf_macd",
                    "direction": direction,
                    "strength": strength,
                    "metadata": {
                        "daily_dif": dd,
                        "daily_dea": dde,
                        "weekly_dif": wd_val,
                        "weekly_dea": wde_val,
                        "score": score,
                        "fast": self.fast,
                        "slow": self.slow,
                        "signal": self.signal,
                    },
                }
            )

        return pd.DataFrame(signals)


class MTFBollingerSignal(SignalBase):
    name = "mtf_boll"
    signal_type = "multi_tf"
    description = "多时间周期布林带信号"

    def __init__(self, window: int = 20, num_std: float = 2.0, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.num_std = num_std

    def _close_position(self, close, upper, lower):
        denom = upper - lower
        pos = np.where(denom == 0, 0.5, (close - lower) / denom)
        result = np.clip(pos, 0, 1)
        if isinstance(close, pd.Series):
            return pd.Series(result, index=close.index)
        return result

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        count = self.window * 5 + 20
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=count)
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

        weekly = _get_weekly(df)
        close = (
            df["close"] if "date" not in df.columns else df.set_index("date")["close"]
        )
        weekly_close = weekly["close"]

        du, _dm, dl = boll(close, self.window, self.num_std)
        wu, _wm, wl = boll(weekly_close, self.window, self.num_std)

        daily_pos = self._close_position(close, du, dl)
        weekly_pos = self._close_position(weekly_close, wu, wl)

        signals = []
        weekly_lookup = {}
        for wd, wp in zip(weekly_close.index, weekly_pos, strict=False):
            for d in close.index:
                if d >= wd:
                    weekly_lookup[d] = wp
                    break

        for i in range(self.window, len(close)):
            date = close.index[i]
            dp = daily_pos.iloc[i]
            if pd.isna(dp):
                continue

            wp = weekly_lookup.get(date)
            if wp is None or pd.isna(wp):
                continue

            avg_pos = (dp + wp) / 2.0
            aligned = abs(dp - wp) < 0.3

            if avg_pos > 0.8 and aligned:
                signals.append(
                    {
                        "date": date,
                        "type": "mtf_boll_overbought",
                        "direction": "sell",
                        "strength": avg_pos,
                        "metadata": {
                            "daily_position": dp,
                            "weekly_position": wp,
                            "avg_position": avg_pos,
                            "aligned": True,
                        },
                    }
                )
            elif avg_pos < 0.2 and aligned:
                signals.append(
                    {
                        "date": date,
                        "type": "mtf_boll_oversold",
                        "direction": "buy",
                        "strength": 1.0 - avg_pos,
                        "metadata": {
                            "daily_position": dp,
                            "weekly_position": wp,
                            "avg_position": avg_pos,
                            "aligned": True,
                        },
                    }
                )
            elif avg_pos > 0.8 or avg_pos < 0.2:
                signals.append(
                    {
                        "date": date,
                        "type": "mtf_boll_extreme",
                        "direction": "sell" if avg_pos > 0.8 else "buy",
                        "strength": abs(avg_pos - 0.5) * 0.8,
                        "metadata": {
                            "daily_position": dp,
                            "weekly_position": wp,
                            "avg_position": avg_pos,
                            "aligned": False,
                        },
                    }
                )

        return pd.DataFrame(signals)


__all__ = [
    "MTFBollingerSignal",
    "MTFCrossSignal",
    "MTFMACDSignal",
    "MTFRSISignal",
]
