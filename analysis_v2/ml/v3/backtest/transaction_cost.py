from __future__ import annotations

import pandas as pd


def apply_transaction_cost(returns: pd.DataFrame, turnover_bps: float) -> pd.DataFrame:
    out = returns.copy()
    out["cost"] = out["turnover"] * (turnover_bps / 10000.0)
    out["net_return"] = out["gross_return"] - out["cost"]
    return out
