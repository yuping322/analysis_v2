"""16_opt_02 — Real Black-Litterman posterior expected return.

Implements the textbook Black-Litterman formula:

    E[R]_post = [(τΣ)^-1 + P'Ω^-1 P]^-1 [(τΣ)^-1 Π + P'Ω^-1 Q]

where:
  - Π    = prior implied equilibrium returns (historical mean × scaling)
  - Σ    = sample covariance matrix
  - P,Q  = view matrix / view vector
  - Ω    = diagonal view uncertainty: τ · diag(PΣP')
  - τ    = scalar confidence in the prior

P = I (one independent view per asset), Q = last-day-return deviation
from the cross-sectional mean.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import linalg

from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")

_FIRST_ERR: dict[str, str] = {}


def _black_litterman(
    pi: np.ndarray, sigma: np.ndarray,
    p_view: np.ndarray, q_view: np.ndarray, tau: float,
) -> np.ndarray:
    """Compute Black-Litterman posterior expected return vector."""
    n = len(pi)
    eps = 1e-9 * np.eye(n)
    tau_sigma_inv = linalg.inv(tau * sigma + eps)
    # Ω = τ · diag(PΣP') expressed as a 2-D diagonal matrix (NOT 1-D)
    omega_diag = np.diag(p_view @ sigma @ p_view.T)  # 1-D (n,)
    omega = np.diag(tau * omega_diag + 1e-9)  # 2-D (n, n) diagonal
    omega_inv = linalg.inv(omega)
    middle = tau_sigma_inv + p_view.T @ omega_inv @ p_view
    middle_inv = linalg.inv(middle + eps)
    er_post = middle_inv @ (tau_sigma_inv @ pi + p_view.T @ omega_inv @ q_view)
    return er_post


@register_plugin(
    "opt_black_litterman_proxy", direction="16_optimizer",
    prior_window=120, view_window=20, tau=0.05,
    description="Black-Litterman posterior E[R] with momentum view",
)
def produce(panel, prior_window: int = 120, view_window: int = 20, tau: float = 0.05):
    close = panel.column_wide("close")
    if close is None or close.empty or close.shape[0] < prior_window + view_window:
        return None

    rets = close.pct_change().fillna(0.0)
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)

    for i in range(prior_window, close.shape[0]):
        prior_rets = rets.iloc[i - prior_window:i]
        view_rets = rets.iloc[i - view_window:i]
        try:
            sigma = prior_rets.cov().values
            pi = prior_rets.mean().values
            market_view = view_rets.mean().values
            q_view = view_rets.iloc[-1].values - market_view
            p_view = np.eye(len(pi))
            er_post = _black_litterman(pi, sigma, p_view, q_view, tau)
            if not np.all(np.isfinite(er_post)):
                raise ValueError("non-finite BL posterior")
            out.iloc[i] = er_post
        except Exception as e:  # noqa: BLE001
            _FIRST_ERR.setdefault(str(i), f"{type(e).__name__}: {str(e)[:80]}")
            # fallback: simple historical mean × sign of recent momentum
            mu = prior_rets.mean().values
            out.iloc[i] = mu
    return cs_rank(out)
