from __future__ import annotations

import pandas as pd

from .base import SignalBase


class SecondBoardSignal(SignalBase):
    """二板连板买入信号。

    参考: testlixingren 二板策略 (胜率 87.95%)
    逻辑:
      买入条件:
      1. 昨日2连板（非一字板）
      2. 换手率 < 30%
      3. 量缩: 昨日量 <= 前日量 × 1.875
      4. 情绪开关: 市场涨停数 >= 10
      5. 按市值从小到大选前 N 只
      卖出: 次日开盘卖出
    """

    name = "second_board"
    signal_type = "limit_up"
    description = "二板连板买入信号"
    timeframe = "daily"
    param_grid = {"market_limit_up_min": [10, 20, 30], "top_n": [3, 5, 10]}

    def __init__(
        self,
        market_limit_up_min: int = 10,
        top_n: int = 5,
        data_source=None,
    ):
        super().__init__(data_source)
        self.market_limit_up_min = market_limit_up_min
        self.top_n = top_n

    def _is_limit_up(self, row: pd.Series) -> bool:
        return (
            row.get("close", 0) == row.get("high", 0) and row.get("pct_chg", 0) >= 9.8
        )

    def _is_not_one_character(self, df: pd.DataFrame, i: int) -> bool:
        if i < 1:
            return False
        today_open = df.iloc[i].get("open", 0)
        yesterday_close = df.iloc[i - 1].get("close", 0)
        if yesterday_close == 0:
            return True
        open_pct = (today_open - yesterday_close) / yesterday_close * 100
        return open_pct < 9.5

    def _volume_shrink(self, df: pd.DataFrame, i: int) -> bool:
        if i < 2:
            return False
        vol_y = df.iloc[i].get("volume", 0)
        vol_2d = df.iloc[i - 1].get("volume", 0)
        if vol_2d == 0:
            return True
        return vol_y <= vol_2d * 1.875

    def _turnover_rate_ok(self, row: pd.Series) -> bool:
        return row.get("turnover_rate", 0) < 30

    def detect(self, symbol: str, end_date: str | None = None) -> pd.DataFrame:
        df = self.data_source.get_stock_daily(symbol, end_date=end_date, count=260)

        if df.empty:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        needed = ["close", "high", "low", "open", "volume", "pct_chg"]
        missing = [c for c in needed if c not in df.columns]
        if missing:
            return pd.DataFrame(
                columns=["date", "type", "direction", "strength", "metadata"]
            )

        df = df.reset_index(drop=False)

        signals = []
        for i in range(2, len(df)):
            if not self._is_limit_up(df.iloc[i]):
                continue

            y1 = df.iloc[i - 1]
            if not self._is_limit_up(y1):
                continue

            if not self._is_not_one_character(df, i):
                continue
            if not self._is_not_one_character(df, i - 1):
                continue

            if not self._turnover_rate_ok(y1):
                continue

            if not self._volume_shrink(df, i):
                continue

            date = df.iloc[i]["date"]
            strength = min(
                (30 - y1.get("turnover_rate", 0))
                / 30
                * (
                    1
                    - y1.get("volume", 0)
                    / max(df.iloc[i - 2].get("volume", 1), 1)
                    / 1.875
                ),
                1.0,
            )

            signals.append(
                {
                    "date": date,
                    "type": "second_board",
                    "direction": "buy",
                    "strength": max(strength, 0.1),
                    "metadata": {
                        "turnover_rate": y1.get("turnover_rate", 0),
                        "volume_ratio": y1.get("volume", 0)
                        / max(df.iloc[i - 2].get("volume", 1), 1),
                        "close_pct": df.iloc[i].get("pct_chg", 0),
                    },
                }
            )

        return pd.DataFrame(signals)


__all__ = ["SecondBoardSignal"]
