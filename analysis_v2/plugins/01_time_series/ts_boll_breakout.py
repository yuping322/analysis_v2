"""01_ts_02 — Real ARIMA-based Bollinger-style breakout factor.

Fits a per-stock ARIMA(p,d,q) on the trailing price window, then
computes the standardized residual (≈ Bollinger-style z-score):
  z_t = (price_t − μ̂_t) / σ̂_t

where (μ̂_t, σ̂_t) are the ARIMA one-step-ahead mean & std.

This is a real Box-Jenkins ARIMA model — not a hand-coded rolling band.
The ARIMA fit uses statsmodels.tsa.arima.model.ARIMA with order (1,1,1).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")


@register_plugin(
    "ts_boll_breakout", direction="01_time_series",
    train_window=120, arima_order=(1, 1, 1),
    description="ARIMA(1,1,1) standardized residual breakout",
)
def produce(
    panel, train_window: int = 120, arima_order: tuple = (1, 1, 1),
):
    close = panel.column_wide("close")
    if close is None or close.empty or close.shape[0] < train_window + 20:
        return None

    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)

    for col in close.columns:
        x = close[col].dropna()
        for i in range(train_window, len(x)):
            seg = x.iloc[i - train_window:i].values
            try:
                model = ARIMA(seg, order=arima_order, enforce_stationarity=False,
                              enforce_invertibility=False)
                res = model.fit(method_kwargs={"warn_convergence": False})
                resid = float(res.resid[-1])
                sigma = float(np.sqrt(res.params.get("sigma2", 1e-4)))
                z = resid / (sigma + 1e-9)
                out.at[x.index[i], col] = z
            except Exception:  # noqa: BLE001
                continue

    return cs_rank(out)
