from __future__ import annotations

import numpy as np
import pandas as pd

from .base import SignalBase


def _hma(values: pd.Series, period: int) -> pd.Series:
    """Hull Moving Average"""
    half = int(period / 2)
    sqrt_period = int(np.sqrt(period))
    wma_half = values.rolling(half).apply(
        lambda x: np.average(x, weights=np.arange(1, len(x) + 1)), raw=True
    )
    wma_full = values.rolling(period).apply(
        lambda x: np.average(x, weights=np.arange(1, len(x) + 1)), raw=True
    )
    diff = 2 * wma_half - wma_full
    return diff.rolling(sqrt_period).apply(
        lambda x: np.average(x, weights=np.arange(1, len(x) + 1)), raw=True
    )


class DragonTigerTimingSignal(SignalBase):
    """龙虎榜特征分布择时信号。

    参考: QuantsPlaybook/特征分布建模择时
    逻辑: HMA均线 + 机构席位净买入额加权
    """

    name = "dragon_tiger_timing"
    signal_type = "smart_money"
    description = "龙虎榜特征分布择时信号"
    timeframe = "daily"
    param_grid = {"hma_period": [20, 30, 55], "net_buy_weight": [0.3, 0.5, 0.7]}

    def __init__(
        self,
        hma_period: int = 30,
        net_buy_weight: float = 0.5,
        data_source=None,
    ):
        super().__init__(data_source)
        self.hma_period = hma_period
        self.net_buy_weight = net_buy_weight

    def _get_dragon_tiger_data(self, symbol: str, end_date: str | None) -> pd.DataFrame:
        try:
            return self.data_source.get_dragon_tiger(
                symbol, end_date=end_date, count=self.hma_period + 20
            )
        except (AttributeError, NotImplementedError):
            return pd.DataFrame()

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.hma_period + 60
        )

        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        if "close" not in df.columns:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        df = df.reset_index(drop=False)

        close = df["close"]
        hma = _hma(close, self.hma_period)

        dt_df = self._get_dragon_tiger_data(symbol, end_date)
        dt_map: dict = {}
        if not dt_df.empty:
            dt_col = "date" if "date" in dt_df.columns else dt_df.index
            for j in range(len(dt_df)):
                d = (
                    dt_col.iloc[j]
                    if isinstance(dt_col, pd.Series)
                    else dt_df["date"].iloc[j]
                )
                dt_map[pd.Timestamp(d).date()] = dt_df.iloc[j].get("net_buy", 0)

        signals = []
        for i in range(self.hma_period, len(df)):
            date = df.iloc[i]["date"]
            price = df.iloc[i]["close"]
            hma_val = hma.iloc[i]

            if pd.isna(hma_val):
                continue

            dt_signal = 0.0
            date_key = pd.Timestamp(date).date() if pd.notna(date) else None
            if date_key and date_key in dt_map:
                net_buy_val = dt_map[date_key]
                max_abs = max(abs(dt_map.get(d, 0)) for d in dt_map) if dt_map else 1
                dt_signal = np.clip(net_buy_val / max(max_abs, 1e-9), -1.0, 1.0)

            price_ratio = (price - hma_val) / max(hma_val, 1e-9)
            combined = (
                price_ratio * (1 - self.net_buy_weight)
                + dt_signal * self.net_buy_weight
            )

            if combined > 0.02:
                strength = min(combined / 0.1, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "dragon_tiger_bullish",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {
                            "hma": hma_val,
                            "price_ratio": price_ratio,
                            "dt_signal": dt_signal,
                            "combined": combined,
                        },
                    }
                )
            elif combined < -0.02:
                strength = min(abs(combined) / 0.1, 1.0)
                signals.append(
                    {
                        "date": date,
                        "type": "dragon_tiger_bearish",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {
                            "hma": hma_val,
                            "price_ratio": price_ratio,
                            "dt_signal": dt_signal,
                            "combined": combined,
                        },
                    }
                )

        return pd.DataFrame(signals)


__all__ = ["DragonTigerTimingSignal"]
