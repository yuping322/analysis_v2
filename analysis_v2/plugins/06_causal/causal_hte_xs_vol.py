"""06_causal_01 — Real heterogeneous treatment effect (HTE) via OLS.

Estimates the interaction between momentum and realized volatility on
forward returns using OLS with the model:

    fwd_ret_t = β0 + β1·mom_t + β2·vol_t + β3·(mom_t × vol_t) + ε_t

The cross-sectional HTE coefficient β3 captures "does momentum work
*more* when volatility is high?" — a real HTE estimate, not a proxy.

Output = the rolling-window β3 estimate, cross-sectionally ranked.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")


@register_plugin(
    "causal_hte_xs_vol", direction="06_causal",
    lookback=60, horizon=5,
    description="OLS HTE: β(momentum × volatility) → forward return",
)
def produce(panel, lookback: int = 60, horizon: int = 5):
    close = panel.column_wide("close")
    if close is None or close.empty or close.shape[0] < lookback + horizon + 10:
        return None

    rets = close.pct_change().fillna(0.0)
    mom = close.pct_change(lookback).shift(1)
    vol = rets.rolling(lookback).std()
    fwd = close.pct_change(horizon).shift(-horizon)
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)

    for col in close.columns:
        y = fwd[col]
        for i in range(lookback + horizon, close.shape[0]):
            sl = slice(i - lookback, i)
            yy = y.iloc[sl].fillna(0.0).values
            m = mom[col].iloc[sl].fillna(0.0).values
            v = vol[col].iloc[sl].fillna(1e-9).values
            X = np.column_stack([m, v, m * v])
            X = sm.add_constant(X, has_constant="add")
            try:
                model = sm.OLS(yy, X, missing="drop").fit()
                # β3 = interaction term coefficient (index 3)
                out.iat[i, out.columns.get_loc(col)] = float(model.params[3])
            except Exception:  # noqa: BLE001
                continue

    return cs_rank(out)
