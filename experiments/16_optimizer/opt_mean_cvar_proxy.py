"""16_opt_01 — Real mean-CVaR optimization proxy via scipy.

For each date, computes the empirical CVaR (Expected Shortfall) over
a rolling window and the rolling mean. Then solves a constrained
optimization with scipy.optimize.minimize:

    maximize   μᵀw
    subject to CVaR_α(w) ≤ cap,   sum(w) = 1,   w ≥ 0

Output = the optimal weight's score (μᵀw) for each stock — high score
means the optimizer likes this stock under the CVaR constraint.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from analysis_v2.mining.controllib import cs_rank
from analysis_v2.mining.plugin import register_plugin

warnings.filterwarnings("ignore")


def _empirical_cvar(losses: np.ndarray, alpha: float) -> float:
    """Historical CVaR (Expected Shortfall) at level alpha (e.g. 0.05)."""
    var = np.quantile(losses, alpha)
    return float(losses[losses <= var].mean())


@register_plugin(
    "opt_mean_cvar_proxy", direction="16_optimizer",
    lookback=120, alpha=0.05, cvar_cap=0.03,
    description="scipy.optimize mean-CVaR optimal weights",
)
def produce(
    panel, lookback: int = 120, alpha: float = 0.05, cvar_cap: float = 0.03,
):
    close = panel.column_wide("close")
    if close is None or close.empty or close.shape[0] < lookback + 5:
        return None

    rets = close.pct_change().fillna(0.0)
    out = pd.DataFrame(index=close.index, columns=close.columns, dtype=float)

    for i in range(lookback, close.shape[0]):
        R = rets.iloc[i - lookback:i].values
        n = R.shape[1]
        if n < 5:
            continue
        mu = R.mean(axis=0)
        losses = -R
        var_a = np.quantile(losses, alpha, axis=0)
        cvar_per = np.array([
            losses[:, j][losses[:, j] <= var_a[j]].mean() for j in range(n)
        ])

        def neg_mean(w):
            return -float(mu @ w)

        def cvar_constraint(w):
            port_loss = losses @ w
            return cvar_cap - _empirical_cvar(port_loss, alpha)

        cons = (
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "ineq", "fun": cvar_constraint},
        )
        bnds = [(0.0, 1.0)] * n
        w0 = np.ones(n) / n
        try:
            res = minimize(
                neg_mean, w0, method="SLSQP", bounds=bnds, constraints=cons,
                options={"maxiter": 50, "ftol": 1e-6},
            )
            w_opt = res.x if res.success else w0
            out.iloc[i] = w_opt * mu  # 每只股票的 μ·w 贡献
        except Exception:  # noqa: BLE001
            out.iloc[i] = w0 * mu

    return cs_rank(out)
