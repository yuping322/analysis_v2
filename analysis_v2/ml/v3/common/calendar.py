from __future__ import annotations

import pandas as pd


def get_sorted_trade_dates(df: pd.DataFrame) -> list[pd.Timestamp]:
    return sorted(pd.to_datetime(df["trade_date"]).unique().tolist())
