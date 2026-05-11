from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import atr, boll, llv, ma
from .base import SignalBase


class VolatilityRegimeSignal(SignalBase):
    name = "vol_regime"
    signal_type = "volatility"
    description = "波动率制度信号"

    def __init__(self, lookback: int = 250, window: int = 20, data_source=None):
        super().__init__(data_source)
        self.lookback = lookback
        self.window = window

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.lookback + self.window + 10
        )
        if df.empty or len(df) < self.window + 10:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        close = df["close"]
        returns = close.pct_change()
        short_vol = returns.rolling(window=self.window).std() * np.sqrt(252)

        if len(short_vol) < self.lookback:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        signals = []
        for i in range(self.lookback, len(short_vol)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            val = short_vol.iloc[i]
            if pd.isna(val):
                continue
            hist = short_vol.iloc[i - self.lookback : i]
            pctile = (hist < val).mean() * 100

            if pctile > 80:
                strength = min((pctile - 80) / 20, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "high_vol_regime",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {"volatility": val, "percentile": pctile},
                    }
                )
            elif pctile < 20:
                strength = min((20 - pctile) / 20, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "low_vol_regime",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {"volatility": val, "percentile": pctile},
                    }
                )

        return pd.DataFrame(signals)


class VIXStyleSignal(SignalBase):
    name = "fear_index"
    signal_type = "volatility"
    description = "恐慌指数信号"

    def __init__(self, data_source=None):
        super().__init__(data_source)

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        spot = self.data_source.get_market_spot(end_date)
        if spot is None or spot.empty or "change_pct" not in spot.columns:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        total = len(spot)
        if total == 0:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        limit_down = int((spot["change_pct"] < -9.5).sum())
        limit_up = int((spot["change_pct"] > 9.5).sum())
        pct_down = limit_down / total * 100
        pct_up = limit_up / total * 100

        signals = []
        if pct_down > 5:
            strength = min((pct_down - 5) / 15, 1.0)
            signals.append(
                {
                    "date": end_date,
                    "type": "fear_buying_opportunity",
                    "direction": "buy",
                    "strength": strength,
                    "metadata": {
                        "pct_limit_down": pct_down,
                        "count_limit_down": limit_down,
                        "total": total,
                    },
                }
            )
        if pct_up > 10:
            strength = min((pct_up - 10) / 20, 1.0)
            signals.append(
                {
                    "date": end_date,
                    "type": "euphoria",
                    "direction": "sell",
                    "strength": strength,
                    "metadata": {
                        "pct_limit_up": pct_up,
                        "count_limit_up": limit_up,
                        "total": total,
                    },
                }
            )

        return pd.DataFrame(signals)


class VolatilityTermSignal(SignalBase):
    name = "vol_term"
    signal_type = "volatility"
    description = "波动率期限结构信号"

    def __init__(self, short: int = 10, long: int = 30, data_source=None):
        super().__init__(data_source)
        self.short = short
        self.long = long

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.long * 3 + 10
        )
        if df.empty or len(df) < self.long + 5:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        close = df["close"]
        returns = close.pct_change()
        short_vol = returns.rolling(window=self.short).std() * np.sqrt(252)
        long_vol = returns.rolling(window=self.long).std() * np.sqrt(252)

        term_ratio = short_vol / long_vol.replace(0, np.nan)

        signals = []
        for i in range(self.long, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            tr = term_ratio.iloc[i]
            c = close.iloc[i]
            if pd.isna(tr):
                continue

            if tr > 1.2:
                strength = min((tr - 1.2) / 0.8, 1.0)
                direction = "buy" if c > close.iloc[i - 1] else "sell"
                signals.append(
                    {
                        "date": date,
                        "type": "vol_expansion",
                        "direction": direction,
                        "strength": strength,
                        "metadata": {
                            "term_ratio": tr,
                            "short_vol": short_vol.iloc[i],
                            "long_vol": long_vol.iloc[i],
                        },
                    }
                )
            elif tr < 0.8:
                strength = min((0.8 - tr) / 0.8, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "vol_contraction",
                        "direction": "hold",
                        "strength": strength,
                        "metadata": {
                            "term_ratio": tr,
                            "short_vol": short_vol.iloc[i],
                            "long_vol": long_vol.iloc[i],
                        },
                    }
                )

        return pd.DataFrame(signals)


class RVOLSignal(SignalBase):
    name = "relative_vol"
    signal_type = "volatility"
    description = "相对波动率信号"

    def __init__(self, window: int = 20, mult: float = 2.0, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.mult = mult

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.window * 3 + 10
        )
        if df.empty or len(df) < self.window + 5:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        close = df["close"]
        high = df["high"]
        low = df["low"]

        rolling_vol = atr(high, low, close, self.window) / close * 100
        current_vol = atr(high, low, close, 1) / close * 100
        rvol = current_vol / ma(rolling_vol, self.window).replace(0, np.nan)

        signals = []
        for i in range(self.window * 2, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            rv = rvol.iloc[i]
            if pd.isna(rv):
                continue

            if rv > self.mult:
                strength = min((rv - self.mult) / self.mult, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "unusual_vol",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {
                            "rvol": rv,
                            "current_vol_pct": current_vol.iloc[i],
                        },
                    }
                )
            elif rv < 1.0 / self.mult:
                strength = min((1.0 / self.mult - rv) / (1.0 / self.mult), 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "abnormally_quiet",
                        "direction": "hold",
                        "strength": strength,
                        "metadata": {
                            "rvol": rv,
                            "current_vol_pct": current_vol.iloc[i],
                        },
                    }
                )

        return pd.DataFrame(signals)


class VolatilityBreakoutSignal(SignalBase):
    name = "vol_breakout"
    signal_type = "volatility"
    description = "波动率突破信号"

    def __init__(
        self,
        bb_window: int = 20,
        squeeze_window: int = 52,
        num_std: float = 2.0,
        data_source=None,
    ):
        super().__init__(data_source)
        self.bb_window = bb_window
        self.squeeze_window = squeeze_window
        self.num_std = num_std

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        need = max(self.bb_window, self.squeeze_window) * 2 + 10
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=need)
        if df.empty or len(df) < max(self.bb_window, self.squeeze_window) + 5:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        close = df["close"]
        upper, mid, lower = boll(close, self.bb_window, self.num_std)
        band_width = (upper - lower) / mid
        min_bw = llv(band_width, self.squeeze_window)

        signals = []
        for i in range(max(self.bb_window, self.squeeze_window), len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            bw = band_width.iloc[i]
            mn = min_bw.iloc[i]
            c = close.iloc[i]
            u = upper.iloc[i]
            l = lower.iloc[i]
            m = mid.iloc[i]

            if pd.isna(bw) or pd.isna(mn) or pd.isna(u) or pd.isna(l):
                continue

            squeeze = bw <= mn
            if not squeeze:
                continue

            if c > u:
                std_dist = (
                    (c - u)
                    / (m * self.num_std * close.rolling(self.bb_window).std().iloc[i])
                    if close.rolling(self.bb_window).std().iloc[i] != 0
                    else 1.0
                )
                strength = min(std_dist, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "vol_expansion_up",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {
                            "close": c,
                            "upper": u,
                            "mid": m,
                            "lower": l,
                            "band_width": bw,
                        },
                    }
                )
            elif c < l:
                std_dist = (
                    (l - c)
                    / (m * self.num_std * close.rolling(self.bb_window).std().iloc[i])
                    if close.rolling(self.bb_window).std().iloc[i] != 0
                    else 1.0
                )
                strength = min(std_dist, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "vol_expansion_down",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {
                            "close": c,
                            "upper": u,
                            "mid": m,
                            "lower": l,
                            "band_width": bw,
                        },
                    }
                )

        return pd.DataFrame(signals)


class TailRiskSignal(SignalBase):
    name = "tail_risk"
    signal_type = "volatility"
    description = "尾部风险反转信号"

    def __init__(
        self, std_mult: float = 3.0, reversal_lookback: int = 5, data_source=None
    ):
        super().__init__(data_source)
        self.std_mult = std_mult
        self.reversal_lookback = reversal_lookback

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=100)
        if df.empty or len(df) < 30:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        close = df["close"]
        daily_returns = close.pct_change()
        rolling_std = daily_returns.rolling(window=20).std()

        signals = []
        for i in range(25, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            ret = daily_returns.iloc[i]
            std = rolling_std.iloc[i]
            if pd.isna(ret) or pd.isna(std) or std == 0:
                continue

            if ret < -self.std_mult * std:
                lookahead = min(i + self.reversal_lookback + 1, len(df))
                future_returns = daily_returns.iloc[i + 1 : lookahead]
                if len(future_returns) > 0 and future_returns.mean() > 0:
                    strength = min(abs(ret) / (self.std_mult * std), 1.0)
                    signals.append(
                        {
                            "date": date,
                            "type": "tail_reversal",
                            "direction": "buy",
                            "strength": strength,
                            "metadata": {
                                "return": ret,
                                "std": std,
                                "z_score": ret / std,
                                "future_mean_return": future_returns.mean(),
                            },
                        }
                    )

        return pd.DataFrame(signals)


__all__ = [
    "RVOLSignal",
    "TailRiskSignal",
    "VIXStyleSignal",
    "VolatilityBreakoutSignal",
    "VolatilityRegimeSignal",
    "VolatilityTermSignal",
]
