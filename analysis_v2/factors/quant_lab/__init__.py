"""Quant Lab factor module — pure functions on wide panels (date x symbol).
All functions operate on pandas DataFrames. No dependencies on external data sources.
"""

from .flow import (
    baker_wurgler_proxy,
    order_imbalance_proxy,
    price_volume_corr,
    turnover,
    turnover_inv,
)
from .momentum import (
    long_term_reversal,
    momentum,
    price_10d_momentum,
    price_10d_reversal,
    reversal,
)
from .technical import macd_hist, rsi, rsi_deviation
from .transform import process_factor, standardize, winsorize
from .trend import bbic, ema_trend, ma_signal
from .volatility import (
    amihud_illiquidity,
    amount_std,
    vol_exchange_ratio,
    volatility,
    volatility_inv,
    volume_amplitude,
)

__all__ = [
    "amihud_illiquidity",
    "amount_std",
    "baker_wurgler_proxy",
    "bbic",
    "ema_trend",
    "long_term_reversal",
    "ma_signal",
    "macd_hist",
    "momentum",
    "order_imbalance_proxy",
    "price_10d_momentum",
    "price_10d_reversal",
    "price_volume_corr",
    "process_factor",
    "reversal",
    "rsi",
    "rsi_deviation",
    "standardize",
    "turnover",
    "turnover_inv",
    "vol_exchange_ratio",
    "volatility",
    "volatility_inv",
    "volume_amplitude",
    "winsorize",
]
