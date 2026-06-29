"""16_opt_02 — Real Black-Litterman posterior expected return.

Implements the textbook Black-Litterman formula:

    E[R]_post = [(τΣ)^-1 + P'Ω^-1 P]^-1 [(τΣ)^-1 Π + P'Ω^-1 Q]

where:
  - Π    = prior implied equilibrium returns (historical mean × scaling)
  - Σ    = sample covariance matrix
  - P,Q  = view matrix / view vector (here: a single view = recent momentum)
  - Ω    = diagonal view uncertainty (τ · diag(PΣP'))
  - τ    = scalar confidence in the prior

Output = the posterior expected return for each stock, ranked cross-sectionally.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import linalg

from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")


def _black_litterman(
    pi: np.ndarray,
    sigma: np.ndarray,
    p_view: np.ndarray,
    q_view: np.ndarray,
    tau: float,
) -> np.ndarray:
    """Compute Black-Litterman posterior expected return vector."""
    n = len(pi)
    tau_sigma_inv = linalg.inv(tau * sigma + 1e-9 * np.eye(n))
    omega = tau * np.diag(p_view @ sigma @ p_view.T + 1e-9)
    omega_inv = linalg.inv(omega)

    middle = tau_sigma_inv + p_view.T @ omega_inv @ p_view
    middle_inv = linalg.inv(middle + 1e-9 * np.eye(n))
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
            pi = prior_rets.mean().values  # implied equilibrium (simplified)
            # 单视图：每只股票相对市场平均动量（按比例）
            market_view = view_rets.mean().values
            q_view = view_rets.iloc[-1].values - market_view  # 偏离市场观点
            p_view = np.eye(len(pi))  # 每只股票一个独立观点
            er_post = _black_litterman(pi, sigma, p_view, q_view, tau)
            out.iloc[i] = er_post
        except Exception:  # noqa: BLE001
            continue

    return cs_rank(out)
