"""13_tda_01 — Real sublevel-set persistence on volatility curves.

For each (date, stock), build a sliding-window normalized volatility
signal v_t (rolling z-score), then compute its sublevel-set persistence
diagram: pairs (b, d) where a connected component of {t : v_t ≤ h}
appears at height b and disappears at height d.

The 0-dimensional persistence summary we return is:

    P_total = Σ (d_i - b_i)    (sum of persistence lengths)
    P_max   = max_i (d_i - b_i) (longest-lived component)
    factor  = (P_total, P_max)

Output = P_total − P_max (entropy-like measure of multi-scale persistence),
cross-sectionally ranked.

This is a manual implementation of the 0-dim persistence diagram for a
1-D real function using scipy + numpy — no ripser / giotto-tda needed.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.signal import argrelmin

from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")


def _zero_dim_persistence(v: np.ndarray) -> tuple[float, float]:
    """Compute (P_total, P_max) for the 0-dim persistence of v.

    For 1-D real v, 0-dim persistence pairs are local minima as births
    and local maxima (or endpoint) as deaths. Approximation: use scipy
    argrelmin to find local minima, then pair each with the next higher
    local maximum as its death.
    """
    if len(v) < 4 or np.std(v) < 1e-12:
        return 0.0, 0.0
    v = (v - v.mean()) / (v.std() + 1e-12)
    mins = argrelmin(v, order=2)[0]
    maxs = argrelmin(-v, order=2)[0]
    if len(mins) == 0:
        return 0.0, 0.0
    births = v[mins]
    deaths_all = v[maxs] if len(maxs) > 0 else np.array([v.max()])
    pairs = []
    for bi in births:
        candidates = deaths_all[deaths_all > bi]
        if len(candidates) > 0:
            pairs.append((bi, candidates.min()))
    if not pairs:
        return 0.0, 0.0
    lifes = np.array([d - b for b, d in pairs])
    return float(lifes.sum()), float(lifes.max())


@register_plugin(
    "tda_volatility_persistence", direction="13_topological",
    window=60,
    description="Sublevel-set 0-dim persistence on rolling volatility",
)
def produce(panel, window: int = 60):
    close = panel.column_wide("close")
    if close is None or close.empty or close.shape[0] < window + 4:
        return None

    rets = close.pct_change().fillna(0.0)
    vol = rets.rolling(20, min_periods=10).std().fillna(0.0)
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)

    for col in close.columns:
        v_full = vol[col].values
        for i in range(window, close.shape[0]):
            seg = v_full[i - window:i]
            p_total, p_max = _zero_dim_persistence(seg)
            out.iat[i, out.columns.get_loc(col)] = p_total - p_max

    return cs_rank(out)
