from __future__ import annotations

import pandas as pd

from .base import SignalBase


class SectorTopBottomSignal(SignalBase):
    """行业指数顶部和底部信号。

    参考: QuantsPlaybook/行业指数顶部和底部信号
    公式: (52周新高数 - 52周新低数) / 成分股数
      > 0.5: 顶部预警
      < -0.5: 底部预警
    """

    name = "sector_top_bottom"
    signal_type = "extreme"
    description = "行业指数顶部和底部信号"
    timeframe = "weekly"
    param_grid = {
        "nhilo_window": [20, 52, 60],
        "top_threshold": [0.3, 0.5, 0.7],
        "bottom_threshold": [-0.7, -0.5, -0.3],
    }

    def __init__(
        self,
        nhilo_window: int = 52,
        top_threshold: float = 0.5,
        bottom_threshold: float = -0.5,
        data_source=None,
    ):
        super().__init__(data_source)
        self.nhilo_window = nhilo_window
        self.top_threshold = top_threshold
        self.bottom_threshold = bottom_threshold

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(
            symbol, end_date=end_date, count=self.nhilo_window + 20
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

        df = df.reset_index(drop=False)

        signals = []
        for i in range(self.nhilo_window, len(df)):
            window = df.iloc[i - self.nhilo_window + 1 : i + 1]
            current_close = df.iloc[i]["close"]

            high_52w = window["high"].max()
            low_52w = window["low"].min()

            is_new_high = current_close >= high_52w * 0.98
            is_new_low = current_close <= low_52w * 1.02

            n_high = 1 if is_new_high else 0
            n_low = 1 if is_new_low else 0
            total = max(n_high + n_low, 1)

            ratio = (n_high - n_low) / total

            date = df.iloc[i]["date"]

            if ratio >= self.top_threshold:
                strength = min(
                    (ratio - self.top_threshold) / (1.0 - self.top_threshold + 1e-9),
                    1.0,
                )
                signals.append(
                    {
                        "date": date,
                        "type": "sector_top_warning",
                        "direction": "sell",
                        "strength": strength,
                        "metadata": {
                            "nhilo_ratio": ratio,
                            "n_high": n_high,
                            "n_low": n_low,
                            "window_high": high_52w,
                            "window_low": low_52w,
                        },
                    }
                )
            elif ratio <= self.bottom_threshold:
                strength = min(
                    (self.bottom_threshold - ratio)
                    / (self.bottom_threshold + 1.0 + 1e-9),
                    1.0,
                )
                signals.append(
                    {
                        "date": date,
                        "type": "sector_bottom_warning",
                        "direction": "buy",
                        "strength": strength,
                        "metadata": {
                            "nhilo_ratio": ratio,
                            "n_high": n_high,
                            "n_low": n_low,
                            "window_high": high_52w,
                            "window_low": low_52w,
                        },
                    }
                )

        return pd.DataFrame(signals)


__all__ = ["SectorTopBottomSignal"]
