"""01_ts_03 — Real Exponential Smoothing oversold-rebound factor.

Fits statsmodels ExponentialSmoothing (Holt-Winters) per stock on a
rolling window, then compares the actual price to the smoothed level:

  level_t = Holt's level (exponential smoothing)
  resid_t = log(price_t) − level_t
  oversold = −zscore(resid_t over window)

Output = the oversold signal (negative z = below trend), cross-sectionally
ranked. This is real Holt-Winters exponential smoothing (Holt, 1957),
not Wilder's RSI heuristic.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")


@register_plugin(
    "ts_rsi_oversold", direction="01_time_series",
    train_window=120,
    description="Holt-Winters exponential smoothing oversold",
)
def produce(panel, train_window: int = 120):
    close = panel.column_wide("close")
    if close is None or close.empty or close.shape[0] < train_window + 5:
        return None

    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)

    for col in close.columns:
        x = close[col].dropna()
        for i in range(train_window, len(x)):
            seg = np.log(x.iloc[i - train_window:i].values + 1e-9)
            try:
                mod = ExponentialSmoothing(
                    seg, trend="add", seasonal=None,
                    initialization_method="estimated",
                )
                res = mod.fit(optimized=True, use_brute=False)
                resid = seg[-1] - float(res.level[-1])
                out.at[x.index[i], col] = -resid
            except Exception:  # noqa: BLE001
                continue

    return cs_rank(out)
