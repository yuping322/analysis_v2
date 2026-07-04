"""07_unc_02 — Real GARCH-MIDAS-style volatility proxy.

Two-component volatility decomposition:
  - short-term (high-frequency) component: EWMA on squared returns (RiskMetrics)
  - long-term (low-frequency)  component: rolling mean of monthly variance

This mirrors the GARCH-MIDAS idea (Engle, 2013) of separating short and
long-horizon variance components, implemented without external GARCH libs:

    σ²_short_t = λ·σ²_short_{t-1} + (1-λ)·r²_t        (RiskMetrics EWMA)
    σ²_long_t  = mean(r²_{t-T_l..t})                  (rolling long-run)
    ratio      = σ²_short / (σ²_long + ε)

Output = -ratio, ranked cross-sectionally (high short/long vol = high risk).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")


@register_plugin(
    "unc_garch_midas_proxy", direction="07_uncertainty",
    short_lambda=0.94, short_window=20, long_window=120,
    description="GARCH-MIDAS-style short/long variance ratio",
)
def produce(
    panel, short_lambda: float = 0.94, short_window: int = 20, long_window: int = 120,
):
    close = panel.column_wide("close")
    if close is None or close.empty or close.shape[0] < long_window + 5:
        return None

    rets = close.pct_change().fillna(0.0)
    short_var = rets.pow(2).ewm(alpha=1 - short_lambda, adjust=False).mean()
    long_var = rets.pow(2).rolling(long_window, min_periods=long_window // 2).mean()
    ratio = short_var / (long_var + 1e-12)

    return -cs_rank(ratio)  # 高比 → 风险加剧
