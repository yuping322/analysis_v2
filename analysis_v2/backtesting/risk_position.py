from __future__ import annotations

from typing import Optional

import numpy as np

from .risk_volatility import compute_volatility_summary


def kelly_criterion(
    win_rate: float,
    win_loss_ratio: float,
    fraction: float = 1.0,
) -> float:
    if win_rate <= 0 or win_rate >= 1:
        return 0.0
    if win_loss_ratio <= 0:
        return 0.0

    q = 1 - win_rate
    kelly = (win_rate * win_loss_ratio - q) / win_loss_ratio

    kelly = kelly * fraction
    kelly = max(0.0, min(kelly, 1.0))

    return float(kelly)


def risk_parity_position(
    volatilities: dict[str, float],
    target_volatility: float = 0.1,
) -> dict[str, float]:
    if not volatilities:
        return {}

    valid_vols = {k: v for k, v in volatilities.items() if v > 0}
    if not valid_vols:
        return {k: 0.0 for k in volatilities}

    inv_vols = {k: 1 / v for k, v in valid_vols.items()}
    total_inv_vol = sum(inv_vols.values())

    weights = {k: v / total_inv_vol for k, v in inv_vols.items()}
    for k in volatilities:
        if k not in weights:
            weights[k] = 0.0

    return weights


def volatility_target_position(
    symbol: str,
    target_volatility: float = 0.15,
    window: int = 20,
    end_date: Optional[str] = None,
) -> float:
    from .risk_volatility import compute_volatility_summary

    vol_data = compute_volatility_summary(symbol, window=window, end_date=end_date)
    current_vol = vol_data["volatility"]

    if np.isnan(current_vol) or current_vol == 0:
        return 0.0

    position = target_volatility / current_vol
    return min(max(position, 0.0), 1.0)


def atr_position_size(
    symbol: str,
    total_capital: float,
    risk_per_trade: float = 0.02,
    atr_multiplier: float = 2.0,
    end_date: Optional[str] = None,
) -> dict:
    from ..risk.volatility import compute_atr_stop_loss
    from ..data import get_stock_daily

    df = get_stock_daily(symbol, end_date=end_date, count=30)

    if df.empty:
        return {
            "position_size": 0,
            "shares": 0,
            "stop_loss": np.nan,
        }

    current_price = df["close"].iloc[-1]
    stop_loss_data = compute_atr_stop_loss(symbol, multiplier=atr_multiplier, end_date=end_date)
    stop_loss = stop_loss_data["stop_loss_price"]

    max_loss = total_capital * risk_per_trade

    risk_per_share = current_price - stop_loss
    if risk_per_share <= 0:
        risk_per_share = current_price * 0.1

    shares = int(max_loss / risk_per_share)
    position_size = shares * current_price

    return {
        "position_size": position_size,
        "shares": shares,
        "stop_loss": stop_loss,
        "risk_per_share": risk_per_share,
    }
