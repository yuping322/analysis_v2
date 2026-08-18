"""
极值信号

检测指标触及极值区域的信号
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import bias, cci, kdj, wr
from .base import SignalBase


class BIASExtremeSignal(SignalBase):
    """
    BIAS极值信号

    BIAS <= -5 超卖买入，BIAS >= 5 超买卖出

    使用示例:
        signal = BIASExtremeSignal(window=6)
        result = signal.detect("000001.SZ")
    """

    name = "bias_extreme"
    signal_type = "extreme"
    description = "BIAS极值信号"
    param_grid = {"window": [5, 6, 10], "overbought": [5, 8], "oversold": [-5, -8]}

    def __init__(
        self,
        window: int = 6,
        overbought: float = 5,
        oversold: float = -5,
        data_source=None,
    ):
        super().__init__(data_source)
        self.window = window
        self.overbought = overbought
        self.oversold = oversold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        """检测BIAS极值信号"""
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

        bias_value = bias(df["close"], self.window)

        signals = []
        for i in range(self.window, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            bias_val = bias_value.iloc[i]

            if pd.isna(bias_val):
                continue

            if bias_val >= self.overbought:
                signals.append(
                    {
                        "date": date,
                        "type": "bias_overbought",
                        "direction": "sell",
                        "strength": min((bias_val - self.overbought) / 10, 1.0),
                        "metadata": {"bias": bias_val, "window": self.window},
                    }
                )
            elif bias_val <= self.oversold:
                signals.append(
                    {
                        "date": date,
                        "type": "bias_oversold",
                        "direction": "buy",
                        "strength": min((self.oversold - bias_val) / 10, 1.0),
                        "metadata": {"bias": bias_val, "window": self.window},
                    }
                )

        return pd.DataFrame(signals)


class KDJSignal(SignalBase):
    """
    KDJ超买超卖信号

    使用示例:
        signal = KDJSignal(overbought=80, oversold=20)
        result = signal.detect("000001.SZ")
    """

    name = "kdj_signal"
    signal_type = "extreme"
    description = "KDJ超买超卖信号"
    param_grid = {"n": [6, 9, 14], "overbought": [80, 85], "oversold": [15, 20]}

    def __init__(
        self,
        n: int = 9,
        m1: int = 3,
        m2: int = 3,
        overbought: float = 80,
        oversold: float = 20,
        data_source=None,
    ):
        super().__init__(data_source)
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        if m1 < 1 or m2 < 1:
            msg = "m1 and m2 must be >= 1"
            raise ValueError(msg)
        self.n = n
        self.m1 = m1
        self.m2 = m2
        self.overbought = overbought
        self.oversold = oversold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        """检测KDJ信号"""
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.n + 10
        )

        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        k, d, j = kdj(df["high"], df["low"], df["close"], self.n, self.m1, self.m2)

        signals = []
        for i in range(self.n, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]

            if pd.isna(k.iloc[i]) or pd.isna(d.iloc[i]):
                continue

            # K线上穿D线（金叉）
            if k.iloc[i] > d.iloc[i] and k.iloc[i - 1] <= d.iloc[i - 1]:
                if k.iloc[i] < self.oversold:
                    # 低位金叉，更强买入信号
                    signals.append(
                        {
                            "date": date,
                            "type": "kdj_gold_cross_low",
                            "direction": "buy",
                            "strength": 1.0,
                            "metadata": {
                                "k": k.iloc[i],
                                "d": d.iloc[i],
                                "j": j.iloc[i],
                            },
                        }
                    )
                else:
                    signals.append(
                        {
                            "date": date,
                            "type": "kdj_gold_cross",
                            "direction": "buy",
                            "strength": 0.6,
                            "metadata": {
                                "k": k.iloc[i],
                                "d": d.iloc[i],
                                "j": j.iloc[i],
                            },
                        }
                    )

            # K线下穿D线（死叉）
            elif k.iloc[i] < d.iloc[i] and k.iloc[i - 1] >= d.iloc[i - 1]:
                if k.iloc[i] > self.overbought:
                    # 高位死叉，更强卖出信号
                    signals.append(
                        {
                            "date": date,
                            "type": "kdj_dead_cross_high",
                            "direction": "sell",
                            "strength": 1.0,
                            "metadata": {
                                "k": k.iloc[i],
                                "d": d.iloc[i],
                                "j": j.iloc[i],
                            },
                        }
                    )
                else:
                    signals.append(
                        {
                            "date": date,
                            "type": "kdj_dead_cross",
                            "direction": "sell",
                            "strength": 0.6,
                            "metadata": {
                                "k": k.iloc[i],
                                "d": d.iloc[i],
                                "j": j.iloc[i],
                            },
                        }
                    )

            # J值超买超卖
            elif j.iloc[i] > 100:
                signals.append(
                    {
                        "date": date,
                        "type": "kdj_j_overbought",
                        "direction": "sell",
                        "strength": 0.8,
                        "metadata": {"k": k.iloc[i], "d": d.iloc[i], "j": j.iloc[i]},
                    }
                )
            elif j.iloc[i] < 0:
                signals.append(
                    {
                        "date": date,
                        "type": "kdj_j_oversold",
                        "direction": "buy",
                        "strength": 0.8,
                        "metadata": {"k": k.iloc[i], "d": d.iloc[i], "j": j.iloc[i]},
                    }
                )

        return pd.DataFrame(signals)


class WRSignal(SignalBase):
    """
    威廉指标信号

    使用示例:
        signal = WRSignal(window=14, overbought=-20, oversold=-80)
        result = signal.detect("000001.SZ")
    """

    name = "wr_signal"
    signal_type = "extreme"
    description = "威廉指标超买超卖信号"
    param_grid = {
        "window": [6, 14, 20],
        "overbought": [-10, -20],
        "oversold": [-80, -90],
    }

    def __init__(
        self,
        window: int = 14,
        overbought: float = -20,
        oversold: float = -80,
        data_source=None,
    ):
        super().__init__(data_source)
        self.window = window
        self.overbought = overbought  # WR值高于此为超买
        self.oversold = oversold  # WR值低于此为超卖

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        """检测WR信号"""
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.window + 10
        )

        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        wr_value = wr(df["high"], df["low"], df["close"], self.window)

        signals = []
        for i in range(self.window, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            wr_val = wr_value.iloc[i]

            if pd.isna(wr_val):
                continue

            # 超买区域（WR > overbought）；WR ∈ [-100, 0]，归一化到 [0,1] 朝向 0
            if wr_val > self.overbought:
                ob_span = max(0.0 - self.overbought, 1e-9)
                signals.append(
                    {
                        "date": date,
                        "type": "wr_overbought",
                        "direction": "sell",
                        "strength": np.clip(
                            (wr_val - self.overbought) / ob_span,
                            0.0,
                            1.0,
                        ),
                        "metadata": {"wr": wr_val},
                    }
                )

            # 超卖区域（WR < oversold）；朝向 -100 归一化
            elif wr_val < self.oversold:
                os_span = max(self.oversold + 100.0, 1e-9)
                signals.append(
                    {
                        "date": date,
                        "type": "wr_oversold",
                        "direction": "buy",
                        "strength": np.clip(
                            (self.oversold - wr_val) / os_span,
                            0.0,
                            1.0,
                        ),
                        "metadata": {"wr": wr_val},
                    }
                )

        return pd.DataFrame(signals)


class CCISignal(SignalBase):
    """
    CCI顺势指标信号

    使用示例:
        signal = CCISignal(window=14)
        result = signal.detect("000001.SZ")
    """

    name = "cci_signal"
    signal_type = "extreme"
    description = "CCI顺势指标信号"
    param_grid = {
        "window": [10, 14, 20],
        "overbought": [100, 150],
        "oversold": [-100, -150],
    }

    def __init__(
        self,
        window: int = 14,
        overbought: float = 100,
        oversold: float = -100,
        data_source=None,
    ):
        super().__init__(data_source)
        self.window = window
        self.overbought = overbought
        self.oversold = oversold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        """检测CCI信号"""
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.window + 10
        )

        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        cci_value = cci(df["high"], df["low"], df["close"], self.window)

        signals = []
        for i in range(self.window, len(df)):
            date = df.index[i] if "date" not in df.columns else df["date"].iloc[i]
            cci_val = cci_value.iloc[i]

            if pd.isna(cci_val):
                continue

            # CCI > 100 超买
            if cci_val > self.overbought:
                signals.append(
                    {
                        "date": date,
                        "type": "cci_overbought",
                        "direction": "sell",
                        "strength": min(max(cci_val / 200, 0.0), 1.0),
                        "metadata": {"cci": cci_val},
                    }
                )

            # CCI < -100 超卖
            elif cci_val < self.oversold:
                signals.append(
                    {
                        "date": date,
                        "type": "cci_oversold",
                        "direction": "buy",
                        "strength": min(max(abs(cci_val) / 200, 0.0), 1.0),
                        "metadata": {"cci": cci_val},
                    }
                )

        return pd.DataFrame(signals)


__all__ = [
    "BIASExtremeSignal",
    "CCISignal",
    "KDJSignal",
    "WRSignal",
]
