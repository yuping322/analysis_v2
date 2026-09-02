"""Portfolio optimization suite — mean-variance, risk parity, Black-Litterman, and efficient frontier."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

logger = logging.getLogger(__name__)


def ledoit_wolf_shrinkage(
    returns: pd.DataFrame,
) -> tuple[np.ndarray, float]:
    n, p = returns.shape
    if p <= 1:
        return returns.cov().values, 0.0

    sample_cov = returns.cov().values

    var_vector = np.diag(sample_cov)
    if np.max(var_vector) < 1e-12:
        return sample_cov, 0.0
    std_vector = np.sqrt(var_vector)
    correlation = sample_cov / np.outer(std_vector, std_vector)

    avg_corr = (correlation.sum().sum() - p) / (p * (p - 1)) if p > 1 else 0.0

    target = np.outer(std_vector, std_vector) * avg_corr
    np.fill_diagonal(target, var_vector)

    returns_centered = returns.values - returns.values.mean(axis=0)

    pi_sum = 0.0
    for i in range(p):
        for j in range(p):
            diff = returns_centered[:, i] * returns_centered[:, j] - sample_cov[i, j]
            var_cov = (diff**2).mean()
            pi_sum += var_cov * n / ((n - 1) ** 3)

    rho_sum = 0.0
    for i in range(p):
        for j in range(p):
            if i == j:
                continue
            diff_i = returns_centered[:, i] ** 2 - var_vector[i]
            diff_j = returns_centered[:, j] ** 2 - var_vector[j]
            var_target = (diff_i * diff_j).mean()
            rho_sum += var_target

    gamma_sum = ((sample_cov - target) ** 2).sum()

    if gamma_sum == 0:
        shrinkage = 1.0
    else:
        shrinkage = max(0.0, min(1.0, (pi_sum - rho_sum) / (n * gamma_sum)))

    shrunk_cov = (1 - shrinkage) * sample_cov + shrinkage * target

    return shrunk_cov, float(shrinkage)


def _solve_with_industry_constraints(
    mu: np.ndarray,
    Sigma: np.ndarray,
    assets: list[str],
    constraints: OptimizationConstraints,
    industry_map: dict[str, str] | None = None,
    prev_weights: np.ndarray | None = None,
) -> OptimizationResult:
    n = len(assets)

    bounds = [constraints.weight_bounds] * n
    constraints_list: list[dict[str, Any]] = [
        {"type": "eq", "fun": lambda w: w.sum() - 1.0},
    ]

    if (
        constraints.max_position_count is not None
        and constraints.max_position_count < n
    ):
        constraints_list.append(
            {
                "type": "ineq",
                "fun": lambda w: constraints.max_position_count - np.sum(w > 1e-6),
            }
        )

    if constraints.industry_bounds and industry_map:
        for industry_name, (lo, hi) in constraints.industry_bounds.items():
            industry_mask = np.array(
                [1.0 if industry_map.get(a) == industry_name else 0.0 for a in assets]
            )
            constraints_list.append(
                {
                    "type": "ineq",
                    "fun": lambda w, m=industry_mask, lo=lo: w @ m - lo,
                }
            )
            constraints_list.append(
                {
                    "type": "ineq",
                    "fun": lambda w, m=industry_mask, hi=hi: hi - w @ m,
                }
            )

    if constraints.turnover_limit is not None and prev_weights is not None:
        constraints_list.append(
            {
                "type": "ineq",
                "fun": lambda w: (
                    constraints.turnover_limit - 0.5 * np.sum(np.abs(w - prev_weights))
                ),
            }
        )

    if constraints.target_volatility is not None:
        ann_factor = np.sqrt(252)
        constraints_list.append(
            {
                "type": "ineq",
                "fun": lambda w: (
                    (constraints.target_volatility / ann_factor) ** 2 - w @ Sigma @ w
                ),
            }
        )

    def neg_sharpe(w: np.ndarray) -> float:
        port_ret = w @ mu
        port_vol = np.sqrt(w @ Sigma @ w)
        if port_vol <= 0:
            return 0.0
        return -port_ret / port_vol

    w0 = prev_weights if prev_weights is not None else np.ones(n) / n

    result = minimize(
        neg_sharpe,
        w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints_list,
        options={"maxiter": 1000, "ftol": 1e-9},
    )

    if not result.success:
        logger.warning("Optimization did not converge: %s", result.message)

    weights = result.x
    port_ret = weights @ mu
    port_vol = np.sqrt(weights @ Sigma @ weights)
    sharpe = port_ret / port_vol if port_vol > 0 else 0.0

    return OptimizationResult(
        weights={assets[i]: float(weights[i]) for i in range(n)},
        expected_return=float(port_ret),
        expected_volatility=float(port_vol),
        sharpe_ratio=float(sharpe),
        converged=result.success,
        n_iterations=result.nit if hasattr(result, "nit") else 0,
    )


@dataclass
class OptimizationConstraints:
    weight_bounds: tuple[float, float] = (0.0, 1.0)
    max_position_count: int | None = None
    industry_bounds: dict[str, tuple[float, float]] | None = None
    turnover_limit: float | None = None
    target_volatility: float | None = None


@dataclass
class OptimizationResult:
    weights: dict[str, float]
    expected_return: float
    expected_volatility: float
    sharpe_ratio: float
    converged: bool
    n_iterations: int


def _mvo_solve(
    mu: np.ndarray,
    Sigma: np.ndarray,
    assets: list[str],
    constraints: OptimizationConstraints,
    risk_aversion: float = 1.0,
    prev_weights: np.ndarray | None = None,
) -> OptimizationResult:
    n = len(assets)

    def objective(w: np.ndarray) -> float:
        port_return = float(w @ mu)
        port_risk = float(w @ Sigma @ w)
        return -(port_return - 0.5 * risk_aversion * port_risk)

    bounds = [constraints.weight_bounds] * n
    constraints_list: list[dict[str, Any]] = [
        {"type": "eq", "fun": lambda w: w.sum() - 1.0}
    ]

    if constraints.turnover_limit is not None and prev_weights is not None:

        def turnover_constraint(w: np.ndarray) -> float:
            return constraints.turnover_limit - 0.5 * float(
                np.sum(np.abs(w - prev_weights))
            )

        constraints_list.append({"type": "ineq", "fun": turnover_constraint})

    x0 = np.ones(n) / n
    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints_list,
        options={"maxiter": 1000},
    )

    w_opt = result.x
    port_return = float(w_opt @ mu)
    port_vol = (
        float(np.sqrt(w_opt @ Sigma @ w_opt)) if w_opt @ Sigma @ w_opt > 0 else 0.0
    )
    sharpe = port_return / port_vol if port_vol > 0 else 0.0

    return OptimizationResult(
        weights={a: float(w_opt[i]) for i, a in enumerate(assets)},
        expected_return=port_return,
        expected_volatility=port_vol,
        sharpe_ratio=sharpe,
        converged=result.success,
        n_iterations=result.nit,
    )


def mean_variance_optimization(
    returns: pd.DataFrame,
    constraints: OptimizationConstraints | None = None,
    risk_aversion: float = 1.0,
    prev_weights: pd.Series | None = None,
    use_shrinkage: bool = True,
    industry_map: dict[str, str] | None = None,
) -> OptimizationResult:
    """Mean-variance optimization — maximize risk-adjusted return.

    Solves: max w'μ - 0.5 * λ * w'Σw  subject to sum(w)=1, w >= 0.

    Args:
        returns: DataFrame of asset returns (columns=assets)
        constraints: Optional constraints
        risk_aversion: Risk aversion coefficient lambda
        prev_weights: Previous period weights for turnover constraint
        use_shrinkage: Use Ledoit-Wolf shrinkage covariance estimator
        industry_map: Mapping of asset -> industry name for industry bounds

    Returns:
        OptimizationResult with optimal weights and portfolio stats
    """
    if constraints is None:
        constraints = OptimizationConstraints()
    assets = list(returns.columns)
    mu = returns.mean().values
    if use_shrinkage:
        Sigma, _ = ledoit_wolf_shrinkage(returns)
    else:
        Sigma = returns.cov().values
    prev = (
        prev_weights.reindex(assets, fill_value=0.0).values
        if prev_weights is not None
        else None
    )
    if constraints.industry_bounds and industry_map:
        return _solve_with_industry_constraints(
            mu,
            Sigma,
            assets,
            constraints,
            industry_map,
            prev_weights=prev,
        )
    return _mvo_solve(mu, Sigma, assets, constraints, risk_aversion, prev_weights=prev)


def risk_parity_optimization(
    returns: pd.DataFrame,
    constraints: OptimizationConstraints | None = None,
    prev_weights: pd.Series | None = None,
    use_shrinkage: bool = True,
) -> OptimizationResult:
    """Risk parity optimization — equal risk contribution portfolio.

    Minimizes sum of squared deviations from equal risk contribution.

    Args:
        returns: DataFrame of asset returns (columns=assets)
        constraints: Optional constraints
        prev_weights: Previous period weights for turnover constraint
        use_shrinkage: Use Ledoit-Wolf shrinkage covariance estimator

    Returns:
        OptimizationResult with risk parity weights
    """
    if constraints is None:
        constraints = OptimizationConstraints()

    assets = list(returns.columns)
    n = len(assets)
    Sigma = ledoit_wolf_shrinkage(returns)[0] if use_shrinkage else returns.cov().values
    prev = (
        prev_weights.reindex(assets, fill_value=0.0).values
        if prev_weights is not None
        else None
    )

    def objective(w: np.ndarray) -> float:
        port_var = float(w @ Sigma @ w)
        port_vol = np.sqrt(port_var)
        if port_vol < 1e-12:
            return 0.0
        mrc = Sigma @ w / port_vol
        rc = w * mrc
        target_rc = port_vol / n
        return float(np.sum((rc - target_rc) ** 2))

    bounds = [constraints.weight_bounds] * n
    constraints_list: list[dict[str, Any]] = [
        {"type": "eq", "fun": lambda w: w.sum() - 1.0}
    ]

    if constraints.turnover_limit is not None and prev is not None:

        def turnover_constraint(w: np.ndarray) -> float:
            return constraints.turnover_limit - 0.5 * float(np.sum(np.abs(w - prev)))

        constraints_list.append({"type": "ineq", "fun": turnover_constraint})

    vols = returns.std().values
    inv_vols = np.where(vols > 0, 1.0 / vols, 1.0)
    x0 = inv_vols / inv_vols.sum()

    result = minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints_list,
        options={"maxiter": 1000},
    )

    w_opt = result.x
    mu = returns.mean().values
    port_return = float(w_opt @ mu)
    port_vol = (
        float(np.sqrt(w_opt @ Sigma @ w_opt)) if w_opt @ Sigma @ w_opt > 0 else 0.0
    )
    sharpe = port_return / port_vol if port_vol > 0 else 0.0

    return OptimizationResult(
        weights={a: float(w_opt[i]) for i, a in enumerate(assets)},
        expected_return=port_return,
        expected_volatility=port_vol,
        sharpe_ratio=sharpe,
        converged=result.success,
        n_iterations=result.nit,
    )


def black_litterman_optimization(
    returns: pd.DataFrame,
    views: dict[str, float],
    view_confidences: dict[str, float],
    market_caps: dict[str, float] | None = None,
    constraints: OptimizationConstraints | None = None,
    prev_weights: pd.Series | None = None,
    use_shrinkage: bool = True,
) -> OptimizationResult:
    """Black-Litterman optimization — blend market equilibrium with investor views.

    Computes implied returns from market cap weights (or equal weights),
    incorporates views using the Black-Litterman formula, then runs MVO
    on the blended returns with the original covariance matrix.

    Args:
        returns: DataFrame of asset returns (columns=assets)
        views: Dict of asset -> expected return view
        view_confidences: Dict of asset -> confidence (0 to 1)
        market_caps: Dict of asset -> market capitalization. Uses equal weights if None.
        constraints: Optional constraints
        prev_weights: Previous period weights for turnover constraint
        use_shrinkage: Use Ledoit-Wolf shrinkage covariance estimator

    Returns:
        OptimizationResult with Black-Litterman optimal weights
    """
    if constraints is None:
        constraints = OptimizationConstraints()

    assets = list(returns.columns)
    n = len(assets)
    Sigma = ledoit_wolf_shrinkage(returns)[0] if use_shrinkage else returns.cov().values
    tau = 0.05

    if market_caps is not None:
        mkt_weights = np.array([market_caps.get(a, 0.0) for a in assets])
        mkt_sum = mkt_weights.sum()
        mkt_weights = mkt_weights / mkt_sum if mkt_sum > 0 else np.ones(n) / n
    else:
        mkt_weights = np.ones(n) / n

    port_mu = returns.mean().values
    port_var = mkt_weights @ Sigma @ mkt_weights
    delta = float(port_mu @ mkt_weights / port_var) if port_var > 0 else 2.5

    implied_returns = delta * Sigma @ mkt_weights

    viewed_assets = [a for a in assets if a in views]
    k = len(viewed_assets)
    if k == 0:
        mu_bl = implied_returns
    else:
        idx_map = {a: i for i, a in enumerate(assets)}
        P = np.zeros((k, n))
        Q = np.zeros(k)
        omega_diag = np.zeros(k)
        for j, asset in enumerate(viewed_assets):
            P[j, idx_map[asset]] = 1.0
            Q[j] = views[asset]
            conf = max(min(view_confidences.get(asset, 0.5), 0.999), 0.001)
            omega_diag[j] = ((1.0 - conf) / conf) * Sigma[
                idx_map[asset], idx_map[asset]
            ]

        Omega = np.diag(omega_diag)
        tau_Sigma = tau * Sigma
        inv_tau_Sigma = np.linalg.inv(tau_Sigma)
        P_Omega = P.T @ np.linalg.solve(Omega, P)
        posterior_cov = np.linalg.inv(inv_tau_Sigma + P_Omega)
        mu_bl = posterior_cov @ (
            inv_tau_Sigma @ implied_returns + P.T @ np.linalg.solve(Omega, Q)
        )

    prev = (
        prev_weights.reindex(assets, fill_value=0.0).values
        if prev_weights is not None
        else None
    )
    return _mvo_solve(mu_bl, Sigma, assets, constraints, prev_weights=prev)


def compute_efficient_frontier(
    returns: pd.DataFrame,
    n_portfolios: int = 50,
) -> list[dict]:
    """Compute the efficient frontier for portfolio visualization.

    Varies target return from min to max individual asset return,
    minimizing portfolio variance at each target.

    Args:
        returns: DataFrame of asset returns (columns=assets)
        n_portfolios: Number of points on the frontier

    Returns:
        List of dicts with keys: return, volatility, sharpe
    """
    assets = list(returns.columns)
    n = len(assets)
    mu = returns.mean().values
    Sigma = returns.cov().values

    ret_min = float(mu.min())
    ret_max = float(mu.max())
    target_returns = np.linspace(ret_min, ret_max, n_portfolios)

    frontier: list[dict] = []
    bounds = [(0.0, 1.0)] * n
    x0 = np.ones(n) / n

    for target in target_returns:
        constraints_list: list[dict[str, Any]] = [
            {"type": "eq", "fun": lambda w: w.sum() - 1.0},
            {"type": "eq", "fun": lambda w, t=target: float(w @ mu) - t},
        ]
        result = minimize(
            lambda w: float(w @ Sigma @ w),
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints_list,
            options={"maxiter": 1000},
        )
        if result.success:
            w_opt = result.x
            r = float(w_opt @ mu)
            v = float(np.sqrt(w_opt @ Sigma @ w_opt))
            s = r / v if v > 0 else 0.0
            frontier.append({"return": r, "volatility": v, "sharpe": s})

    return frontier
