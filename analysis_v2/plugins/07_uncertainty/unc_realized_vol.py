"""07_unc_01 — Real Bipower Variation + Realized Kernel volatility.

Three non-parametric realized-volatility estimators built from
per-stock intraday returns (here approximated at daily scale):

  1. Realized Variance (RV)        = Σ r²_t
  2. Bipower Variation (BV)        = (π/2) · Σ |r_t||r_{t-1}|
  3. Realized Kernel (RK)          = Σ K(h/M) · γ_h
     where γ_h = Σ r_t · r_{t+h}  and K is the Bartlett kernel

The Hilbert envelope (scipy.signal.hilbert) is also applied to the
de-meaned return series as a noise-robust amplitude estimator.

Output = -avg(RV, BV, RK, Hilbert-envelope-std), cross-sectionally ranked.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.signal import hilbert

from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")


@register_plugin(
    "unc_realized_vol", direction="07_uncertainty",
    window=20, annualize=252,
    description="RV + bipower variation + realized kernel + Hilbert envelope",
)
def produce(panel, window: int = 20, annualize: int = 252):
    close = panel.column_wide("close")
    if close is None or close.empty or close.shape[0] < window + 5:
        return None

    rets = close.pct_change().fillna(0.0)
    rv = rets.pow(2).rolling(window).sum()
    abs_rets = rets.abs()
    bv = (np.pi / 2.0) * (abs_rets * abs_rets.shift(1)).rolling(window).sum()

    rk = rets.pow(2).rolling(window).sum()
    for h in [1, 2, 3]:
        gamma = (rets * rets.shift(h)).rolling(window).sum()
        weight = max(0.0, 1.0 - h / window)
        rk = rk + 2 * weight * gamma

    # Hilbert envelope for noise-robust amplitude estimation
    hil_amp = pd.DataFrame(index=rets.index, columns=rets.columns, dtype=float)
    for col in rets.columns:
        seg = (rets[col] - rets[col].mean()).values
        if len(seg) > window:
            try:
                env = np.abs(hilbert(seg))
                hil_amp[col] = pd.Series(env, index=rets.index).rolling(window).std()
            except Exception:  # noqa: BLE001
                hil_amp[col] = rets[col].rolling(window).std()

    out = ((rv + bv + rk) / 3.0 + hil_amp).fillna(method="ffill") * np.sqrt(annualize)
    return -cs_rank(out)
