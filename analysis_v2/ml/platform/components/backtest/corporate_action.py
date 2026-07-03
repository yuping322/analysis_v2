"""Corporate action handling — vendored from v3/backtest/corporate_action.py.

Adjusts returns for stock splits, dividends, rights issues, etc.,
and handles suspension-in-weight normalization.
"""

from __future__ import annotations

import pandas as pd


def adjust_returns_for_corporate_actions(
    returns: pd.DataFrame,
    adj_factors: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Adjust returns to reflect corporate actions (adjustment factors).

    Parameters
    ----------
    returns : pd.DataFrame
        Return data with trade_date / instrument / future_return_1d columns.
    adj_factors : pd.DataFrame | None
        Adjustment factor data with trade_date / instrument / adj_factor columns.
        If None, raw returns are returned unchanged.

    Returns
    -------
    pd.DataFrame
        Adjusted returns with the same structure as input.
    """
    if adj_factors is None or adj_factors.empty:
        return returns.copy()

    out = returns.merge(
        adj_factors[["trade_date", "instrument", "adj_factor"]],
        on=["trade_date", "instrument"],
        how="left",
    )
    out["adj_factor"] = out["adj_factor"].fillna(1.0)
    out["future_return_1d"] = out["future_return_1d"] * out["adj_factor"]
    return out.drop(columns=["adj_factor"])


def handle_suspension_in_weights(
    weights: pd.DataFrame,
    market: pd.DataFrame,
) -> pd.DataFrame:
    """Zero out weights for suspended stocks and re-normalize.

    Parameters
    ----------
    weights : pd.DataFrame
        Weight data with trade_date / instrument / weight columns.
    market : pd.DataFrame
        Market data with trade_date / instrument / is_suspended columns.

    Returns
    -------
    pd.DataFrame
        Processed weights with suspended stocks set to 0 and remaining
        weights re-normalized to sum to 1 per date.
    """
    if "is_suspended" not in market.columns:
        return weights.copy()

    out = weights.merge(
        market[["trade_date", "instrument", "is_suspended"]],
        on=["trade_date", "instrument"],
        how="left",
    )
    out["is_suspended"] = out["is_suspended"].fillna(0).astype(bool)
    out.loc[out["is_suspended"], "weight"] = 0.0

    date_sum = out.groupby("trade_date")["weight"].transform("sum")
    out["weight"] = out.apply(
        lambda r: r["weight"] / date_sum[r.name] if date_sum[r.name] > 0 else 0.0,
        axis=1,
    )
    return out.drop(columns=["is_suspended"])
