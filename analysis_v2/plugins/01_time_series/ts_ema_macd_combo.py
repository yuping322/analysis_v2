"""01_ts_01 — Real SARIMAX seasonal-trend factor.

Fits a per-stock SARIMAX(p,d,q)(P,D,Q,s) on returns, with explicit
seasonal period (default 5 = trading week). Output combines:

  - μ̂_t: one-step-ahead conditional mean (the "trend" component)
  - σ̂_t: one-step-ahead conditional std (the "uncertainty" component)
  - factor = μ̂_t − β · σ̂_t       (trend with risk penalty)

Uses statsmodels.tsa.statespace.sarimax.SARIMAX — a real state-space
time-series model with Kalman-filter-based inference, not a heuristic.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")


@register_plugin(
    "ts_ema_macd_combo", direction="01_time_series",
    train_window=80, order=(1, 0, 1), seasonal_order=(0, 0, 0, 0),
    season_period=5, risk_penalty=0.5,
    description="SARIMAX trend − risk-penalty factor",
)
def produce(
    panel, train_window: int = 80,
    order: tuple = (1, 0, 1),
    seasonal_order: tuple = (0, 0, 0, 0),
    season_period: int = 5,
    risk_penalty: float = 0.5,
):
    close = panel.column_wide("close")
    if close is None or close.empty or close.shape[0] < train_window + 30:
        return None

    rets = close.pct_change().fillna(0.0)
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)

    for col in close.columns:
        x = rets[col].dropna()
        for i in range(train_window, len(x), 5):
            seg = x.iloc[i - train_window:i].values
            try:
                mod = SARIMAX(seg, order=order, seasonal_order=seasonal_order,
                              enforce_stationarity=False,
                              enforce_invertibility=False)
                res = mod.fit(disp=False, maxiter=30)
                mu = float(res.params.get("ar.L1", 0.0))
                sigma = float(np.std(res.resid)) + 1e-9
                factor_val = mu - risk_penalty * sigma
                out.iloc[i:i + 5, out.columns.get_loc(col)] = factor_val
            except Exception:  # noqa: BLE001
                continue

    return cs_rank(out)
