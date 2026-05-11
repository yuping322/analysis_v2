from __future__ import annotations

import numpy as np
import pandas as pd


def estimate_market_impact(
    trade_value: float,
    adv: float,
    annualized_volatility: float,
) -> float:
    if adv <= 0 or trade_value <= 0:
        return 0.0
    daily_vol = (
        annualized_volatility / np.sqrt(252)
        if annualized_volatility > 1
        else annualized_volatility
    )
    participation = trade_value / adv
    return daily_vol * np.sqrt(min(participation, 1.0))


def estimate_market_impact_series(
    trade_values: pd.Series,
    adv_series: pd.Series,
    vol_series: pd.Series,
) -> pd.Series:
    daily_vol = vol_series / np.sqrt(252)
    participation = trade_values / adv_series.replace(0, np.nan)
    participation = participation.clip(upper=1.0)
    return daily_vol * np.sqrt(participation)
