from __future__ import annotations

import pandas as pd

from .base import SignalBase


class FirstBoardLowOpenSignal(SignalBase):
    """首板低开高走信号。

    昨日涨停，今日开盘 +0.5% ~ +1.5%，当日最高价 > 开盘价（确认）→ 买入。
    次日开盘卖出。
    """

    name = "first_board_low_open"
    signal_type = "limit_up"
    description = "首板低开高走信号"
    timeframe = "daily"
    param_grid = {"low_open_min": [0.3, 0.5, 0.8], "low_open_max": [1.5, 2.0, 3.0]}

    def __init__(
        self,
        low_open_min: float = 0.5,
        low_open_max: float = 1.5,
        data_source=None,
    ):
        super().__init__(data_source)
        self.low_open_min = low_open_min
        self.low_open_max = low_open_max

    def _is_limit_up(self, row: pd.Series) -> bool:
        return row.get("pct_chg", 0) >= 9.8 and row.get("close", 0) == row.get(
            "high", 0
        )

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=120)

        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low", "open", "pct_chg"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        df = df.reset_index(drop=False)

        signals = []
        for i in range(1, len(df)):
            yesterday = df.iloc[i - 1]
            today = df.iloc[i]

            if not self._is_limit_up(yesterday):
                continue

            open_pct = (today["open"] - yesterday["close"]) / yesterday["close"] * 100

            if not (self.low_open_min <= open_pct <= self.low_open_max):
                continue

            if today["high"] <= today["open"]:
                continue

            strength = 1.0 - (open_pct - self.low_open_min) / (
                self.low_open_max - self.low_open_min + 1e-9
            )
            strength = max(min(strength, 1.0), 0.1)

            signals.append(
                {
                    "date": today["date"],
                    "type": "first_board_low_open",
                    "direction": "buy",
                    "strength": strength,
                    "metadata": {
                        "open_pct": open_pct,
                        "high_vs_open_pct": (today["high"] - today["open"])
                        / today["open"]
                        * 100,
                        "yesterday_close_pct": yesterday["pct_chg"],
                    },
                }
            )

        return pd.DataFrame(signals)


__all__ = ["FirstBoardLowOpenSignal"]
