from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

DEFAULT_PRICE_LIMIT_PCT = 0.10
GEM_PRICE_LIMIT_PCT = 0.20
STAR_PRICE_LIMIT_PCT = 0.20
ST_PRICE_LIMIT_PCT = 0.05


def identify_stock_type(codes: list[str]) -> dict[str, float]:
    result = {}
    for c in codes:
        c_str = str(c)
        if c_str.startswith(("300", "301")):
            result[c] = GEM_PRICE_LIMIT_PCT
        elif c_str.startswith(("688", "689")):
            result[c] = STAR_PRICE_LIMIT_PCT
        else:
            result[c] = DEFAULT_PRICE_LIMIT_PCT
    return result


def check_price_limit(
    date_close: pd.Series,
    prev_close: pd.Series,
    limit_pcts: dict[str, float],
) -> tuple[pd.Series, pd.Series]:
    if prev_close.empty:
        return pd.Series(index=date_close.index, dtype=bool), pd.Series(
            index=date_close.index, dtype=bool
        )

    limit_up = pd.Series(index=date_close.index, dtype=bool)
    limit_up[:] = False
    limit_down = pd.Series(index=date_close.index, dtype=bool)
    limit_down[:] = False

    for code in date_close.index:
        code_str = str(code)
        pct = limit_pcts.get(code_str, DEFAULT_PRICE_LIMIT_PCT)
        prev = prev_close.get(code, np.nan)
        if pd.isna(prev) or prev == 0:
            continue
        cur = date_close[code]
        change = (cur - prev) / prev
        if change >= pct - 0.001:
            limit_up[code] = True
        if change <= -pct + 0.001:
            limit_down[code] = True

    return limit_up, limit_down


def check_volume_feasibility(
    trade_value: pd.Series,
    adv: pd.Series,
    max_participation: float = 0.05,
) -> pd.Series:
    if adv.empty:
        result = pd.Series(index=trade_value.index, dtype=bool)
        result[:] = True
        return result
    ratio = trade_value / adv.replace(0, np.nan)
    return ratio.fillna(True) <= max_participation  # noqa: FBT003


@dataclass
class ExecutionConfig:
    price_limit_check: bool = True
    volume_check: bool = True
    max_adv_participation: float = 0.05
