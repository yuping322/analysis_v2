from __future__ import annotations

import pandas as pd

from .base import SignalBase


class FakeWeakHighOpenSignal(SignalBase):
    """假弱高开信号。

    昨日阴线或跌幅，但今日高开 +1% ~ +3%，强势上冲 → 买入。
    """

    name = "fake_weak_high_open"
    signal_type = "limit_up"
    description = "假弱高开信号"
    timeframe = "daily"
    param_grid = {"high_open_min": [1.0, 1.5, 2.0], "high_open_max": [3.0, 5.0]}

    def __init__(
        self,
        high_open_min: float = 1.0,
        high_open_max: float = 3.0,
        weak_drop_min: float = -1.0,
        data_source=None,
    ):
        super().__init__(data_source)
        self.high_open_min = high_open_min
        self.high_open_max = high_open_max
        self.weak_drop_min = weak_drop_min

    def _is_yesterday_weak(self, row: pd.Series) -> bool:
        if row.get("pct_chg", 0) < self.weak_drop_min:
            return True
        return row.get("close", 0) < row.get("open", 0)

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

            if not self._is_yesterday_weak(yesterday):
                continue

            open_pct = (today["open"] - yesterday["close"]) / yesterday["close"] * 100

            if not (self.high_open_min <= open_pct <= self.high_open_max):
                continue

            intraday_strength = (
                (today["high"] - today["open"]) / max(today["open"], 1e-9) * 100
            )
            if intraday_strength < 0.5:
                continue

            strength = min(
                (open_pct / self.high_open_max) * 0.5 + (intraday_strength / 5.0) * 0.5,
                1.0,
            )
            strength = max(strength, 0.1)

            signals.append(
                {
                    "date": today["date"],
                    "type": "fake_weak_high_open",
                    "direction": "buy",
                    "strength": strength,
                    "metadata": {
                        "yesterday_pct": yesterday["pct_chg"],
                        "open_pct": open_pct,
                        "intraday_strength_pct": intraday_strength,
                    },
                }
            )

        return pd.DataFrame(signals)


__all__ = ["FakeWeakHighOpenSignal"]
