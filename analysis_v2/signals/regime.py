"""
市场状态信号

检测市场处于高波动/低波动、趋势市/震荡市等状态
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import ma
from .base import SignalBase


class RegimeVolatilitySignal(SignalBase):
    """
    波动率状态信号

    检测当前是否处于高波动状态
    基于短期波动率与长期波动率的比率判断

    使用示例:
        signal = RegimeVolatilitySignal(short_window=20, long_window=60, threshold=1.2)
        result = signal.detect("000001.SZ")
    """

    name = "regime_volatility"
    signal_type = "regime"
    description = "波动率状态（高波动/低波动）"

    def __init__(
        self,
        short_window: int = 20,
        long_window: int = 60,
        threshold: float = 1.2,
        data_source=None,
    ):
        super().__init__(data_source)
        if threshold <= 0 or threshold == 1.0:
            raise ValueError(
                f"RegimeVolatilitySignal: threshold must be >0 and !=1.0, got {threshold}"
            )
        self.short_window = short_window
        self.long_window = long_window
        self.threshold = threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.long_window + 10
        )

        if df.empty or len(df) < self.long_window:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        if "close" not in df.columns:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        returns = df["close"].pct_change(fill_method=None)
        short_vol = returns.rolling(window=self.short_window).std() * np.sqrt(252)
        long_vol = returns.rolling(window=self.long_window).std() * np.sqrt(252)

        vol_ratio = short_vol / long_vol.replace(0, np.nan)

        signals = []
        for i in range(self.long_window, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]

            if pd.isna(vol_ratio.iloc[i]):
                continue

            if vol_ratio.iloc[i] >= self.threshold:
                signals.append(
                    {
                        "date": date,
                        "type": "high_volatility_regime",
                        "direction": "sell",
                        "strength": np.clip(
                            (vol_ratio.iloc[i] - self.threshold) / (self.threshold - 1),
                            0.0,
                            1.0,
                        ),
                        "metadata": {
                            "short_vol": short_vol.iloc[i],
                            "long_vol": long_vol.iloc[i],
                            "vol_ratio": vol_ratio.iloc[i],
                            "threshold": self.threshold,
                        },
                    }
                )
            elif vol_ratio.iloc[i] <= 1 / self.threshold:
                signals.append(
                    {
                        "date": date,
                        "type": "low_volatility_regime",
                        "direction": "buy",
                        "strength": np.clip(
                            (1 / self.threshold - vol_ratio.iloc[i])
                            / (1 / self.threshold - 0.5),
                            0.0,
                            1.0,
                        ),
                        "metadata": {
                            "short_vol": short_vol.iloc[i],
                            "long_vol": long_vol.iloc[i],
                            "vol_ratio": vol_ratio.iloc[i],
                            "threshold": self.threshold,
                        },
                    }
                )

        return pd.DataFrame(signals)


class RegimeTrendSignal(SignalBase):
    """
    趋势状态信号

    检测当前市场处于趋势市还是震荡市
    基于均线排列和ADX判断

    使用示例:
        signal = RegimeTrendSignal(window=20, adx_threshold=25)
        result = signal.detect("000001.SZ")
    """

    name = "regime_trend"
    signal_type = "regime"
    description = "趋势状态（趋势市/震荡市）"

    def __init__(self, window: int = 20, adx_threshold: float = 25, data_source=None):
        super().__init__(data_source)
        self.window = window
        self.adx_threshold = adx_threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        from ..indicators import adx

        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.window + 30
        )

        if df.empty or len(df) < self.window + 14:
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
        ma_short = ma(close, self.window)
        ma_long = ma(close, self.window * 3)

        adx_val, _, _ = adx(df["high"], df["low"], df["close"], 14)

        signals = []
        for i in range(self.window + 14, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]

            if (
                pd.isna(adx_val.iloc[i])
                or pd.isna(ma_short.iloc[i])
                or pd.isna(ma_long.iloc[i])
            ):
                continue

            is_trend = adx_val.iloc[i] >= self.adx_threshold
            is_uptrend = ma_short.iloc[i] > ma_long.iloc[i]

            if is_trend:
                signals.append(
                    {
                        "date": date,
                        "type": "trending_regime",
                        "direction": "buy" if is_uptrend else "sell",
                        "strength": min(
                            (adx_val.iloc[i] - self.adx_threshold)
                            / (50 - self.adx_threshold),
                            1.0,
                        ),
                        "metadata": {
                            "adx": adx_val.iloc[i],
                            "ma_short": ma_short.iloc[i],
                            "ma_long": ma_long.iloc[i],
                            "is_uptrend": is_uptrend,
                            "window": self.window,
                        },
                    }
                )
            else:
                signals.append(
                    {
                        "date": date,
                        "type": "ranging_regime",
                        "direction": "hold",
                        "strength": 1.0
                        - min(adx_val.iloc[i] / self.adx_threshold, 1.0),
                        "metadata": {
                            "adx": adx_val.iloc[i],
                            "ma_short": ma_short.iloc[i],
                            "ma_long": ma_long.iloc[i],
                            "window": self.window,
                        },
                    }
                )

        return pd.DataFrame(signals)
