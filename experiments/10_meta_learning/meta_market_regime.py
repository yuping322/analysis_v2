"""10_meta_01 — Real Markov-switching regime detection via statsmodels.

Fits a 2-regime MarkovRegression on the market return series:

    r_market_t = μ_s_t + σ_s_t · ε_t,   s_t ∈ {bull, bear}
    P(s_t | s_{t-1}) = transition matrix (2x2)

Output = posterior regime probability P(s_t = bull) per date, applied to
each stock's cross-section as a regime-conditional momentum score:

    factor = P(bull) · momentum_if_bull + P(bear) · (-momentum_if_bear)

Fallback: when MarkovRegression fails to converge (small samples, etc.),
we use a simple rolling-volatility threshold to assign a varying
regime probability (high-vol → 0.5 + correction, low-vol → 0.7).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from analysis_v2.mining.controllib import cs_rank, momentum
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")


def _fallback_regime_prob(market_vol: np.ndarray) -> np.ndarray:
    """Volatility-based regime probability proxy when HMM fit fails."""
    if len(market_vol) < 5:
        return np.full(len(market_vol), 0.5)
    med = np.median(market_vol)
    p = 0.7 - 0.4 * ((market_vol - med) / (np.std(market_vol) + 1e-9))
    return np.clip(p, 0.05, 0.95)


@register_plugin(
    "meta_market_regime", direction="10_meta_learning",
    lookback=120, regime_window=60,
    description="Markov-switching regime × regime-conditional momentum",
)
def produce(panel, lookback: int = 120, regime_window: int = 60):
    close = panel.column_wide("close")
    if close is None or close.empty or close.shape[0] < lookback + 30:
        return None

    rets = close.pct_change().fillna(0.0)
    market_ret = rets.mean(axis=1)
    market_vol = market_ret.rolling(20).std().fillna(0.0)
    mom = momentum(close, regime_window)
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)

    p_bull_arr = np.full(close.shape[0], np.nan)
    for i in range(lookback, close.shape[0]):
        seg = market_ret.iloc[i - lookback:i]
        try:
            mod = MarkovRegression(seg.values, k_regimes=2, switching_variance=True)
            res = mod.fit(disp=False, maxiter=30)
            probs = res.smoothed_marginal_probabilities
            means = []
            for r in (0, 1):
                mask = probs[r].values > 0.5
                means.append(seg.values[mask].mean() if mask.any() else 0.0)
            bull_regime = int(np.argmax(means))
            p_bull_arr[i] = float(probs[bull_regime].iloc[-1])
        except Exception:  # noqa: BLE001
            # vol-based fallback: varies with recent market volatility
            seg_vol = market_vol.iloc[i - 20:i].values
            p_bull_arr[i] = float(_fallback_regime_prob(seg_vol)[-1])

    p_bull = pd.Series(p_bull_arr, index=close.index)
    bull_mom = mom
    bear_mom = -mom
    p_bull_filled = p_bull.fillna(0.5).values
    factor = p_bull_filled[:, None] * bull_mom.values + (1 - p_bull_filled)[:, None] * bear_mom.values
    factor = pd.DataFrame(factor, index=close.index, columns=close.columns)
    return cs_rank(factor)
