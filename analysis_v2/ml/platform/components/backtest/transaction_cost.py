"""Transaction cost calculation — vendored from v3/backtest/transaction_cost.py."""

from __future__ import annotations

import pandas as pd


def apply_transaction_cost(
    returns: pd.DataFrame, turnover_bps: float
) -> pd.DataFrame:
    """Apply transaction cost to gross returns based on turnover.

    Args:
        returns: DataFrame with 'gross_return' and 'turnover' columns.
        turnover_bps: Transaction cost in basis points.

    Returns:
        DataFrame with added 'cost' and 'net_return' columns.
    """
    out = returns.copy()
    out["cost"] = out["turnover"] * (turnover_bps / 10000.0)
    out["net_return"] = out["gross_return"] - out["cost"]
    return out
