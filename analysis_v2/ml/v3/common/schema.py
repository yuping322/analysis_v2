from __future__ import annotations

from collections.abc import Iterable

REQUIRED_COLUMNS = {
    "trade_date",
    "instrument",
    "close",
    "volume",
    "is_suspended",
    "is_st",
    "risk_flag",
    "future_return_1d",
}


def validate_required_columns(columns: Iterable[str]) -> None:
    missing = REQUIRED_COLUMNS.difference(set(columns))
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
