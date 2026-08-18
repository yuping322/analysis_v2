"""Risk decomposition and stress testing — decompose portfolio risk and run scenario analysis."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class RiskDecomposition:
    total_risk: float
    risk_contributions: dict[str, float]
    risk_contribution_pct: dict[str, float]
    factor_exposures: dict[str, float] | None = None


@dataclass
class StressTestResult:
    scenario_name: str
    portfolio_return: float
    max_drawdown: float
    var_95: float
    cvar_95: float


def decompose_risk(
    weights: dict[str, float],
    cov_matrix: pd.DataFrame,
) -> RiskDecomposition:
    """Decompose portfolio risk into marginal contributions per asset.

    Risk contribution = w_i * (Σw)_i / sqrt(w'Σw).
    Percentage contribution = RC_i / total_risk.

    Args:
        weights: Dict of asset -> weight
        cov_matrix: Covariance matrix (index and columns are asset names)

    Returns:
        RiskDecomposition with per-asset contributions
    """
    assets = list(cov_matrix.columns)
    w = np.array([weights.get(a, 0.0) for a in assets])
    Sigma = cov_matrix.values

    port_var = float(w @ Sigma @ w)
    port_vol = np.sqrt(port_var)

    if port_vol < 1e-12:
        contributions = dict.fromkeys(assets, 0.0)
        contributions_pct = dict.fromkeys(assets, 0.0)
        return RiskDecomposition(
            total_risk=0.0,
            risk_contributions=contributions,
            risk_contribution_pct=contributions_pct,
        )

    mrc = Sigma @ w / port_vol
    rc = w * mrc
    rc_pct = rc / port_vol

    return RiskDecomposition(
        total_risk=float(port_vol),
        risk_contributions={a: float(rc[i]) for i, a in enumerate(assets)},
        risk_contribution_pct={a: float(rc_pct[i]) for i, a in enumerate(assets)},
    )


def factor_risk_decomposition(
    weights: dict[str, float],
    factor_loadings: pd.DataFrame,
    factor_cov: pd.DataFrame,
    specific_risk: pd.Series,
) -> dict:
    """Decompose portfolio risk into factor risk and idiosyncratic risk.

    Factor risk = w' * B * Σ_f * B' * w
    Specific risk = w' * Δ * w
    Total risk = sqrt(factor_risk + specific_risk)

    Args:
        weights: Dict of asset -> weight
        factor_loadings: DataFrame of asset factor betas (index=assets, columns=factor names)
        factor_cov: Covariance matrix of factors
        specific_risk: Series of asset-specific volatilities

    Returns:
        Dict with total_risk, factor_risk, specific_risk, factor_contributions
    """
    assets = list(weights.keys())
    w = np.array([weights[a] for a in assets])
    B = factor_loadings.loc[assets].to_numpy()
    Sigma_f = factor_cov.values
    Delta = np.diag(specific_risk.loc[assets].to_numpy() ** 2)

    factor_var = float(w @ B @ Sigma_f @ B.T @ w)
    specific_var = float(w @ Delta @ w)
    total_var = factor_var + specific_var
    total_vol = np.sqrt(total_var)

    f_exp = B.T @ w
    factor_vol = np.sqrt(factor_var)

    factor_contributions: dict[str, float] = {}
    factor_names = list(factor_cov.columns)
    if factor_vol > 0:
        for i, f_name in enumerate(factor_names):
            mrc_i = float((Sigma_f @ f_exp)[i] / factor_vol)
            contrib = float(f_exp[i] * mrc_i)
            factor_contributions[f_name] = contrib
    else:
        for f_name in factor_names:
            factor_contributions[f_name] = 0.0

    return {
        "total_risk": float(total_vol),
        "factor_risk": float(factor_vol),
        "specific_risk": float(np.sqrt(specific_var)),
        "factor_contributions": factor_contributions,
    }


def run_stress_test(
    weights: dict[str, float],
    scenarios: dict[str, pd.DataFrame],
) -> list[StressTestResult]:
    """Run portfolio stress tests under specified scenarios.

    Each scenario DataFrame contains simulated asset returns
    (rows=observations, columns=assets).

    Pre-built scenario examples:
        market_crash: -20% on equities
        rate_hike: +2% bonds, -5% equities
        stagflation: -10% all assets
        recovery: +15% equities

    Args:
        weights: Dict of asset -> weight
        scenarios: Dict of scenario_name -> DataFrame of returns

    Returns:
        List of StressTestResult per scenario
    """
    results: list[StressTestResult] = []
    for scenario_name, scenario_returns in scenarios.items():
        assets = list(set(weights) & set(scenario_returns.columns))
        if not assets:
            results.append(
                StressTestResult(
                    scenario_name=scenario_name,
                    portfolio_return=0.0,
                    max_drawdown=0.0,
                    var_95=0.0,
                    cvar_95=0.0,
                )
            )
            continue

        w_arr = np.array([weights[a] for a in assets])
        port_returns = scenario_returns[assets].to_numpy() @ w_arr

        port_mean = float(port_returns.mean())

        cumulative = (1.0 + port_returns).cumprod()
        rolling_max = np.maximum.accumulate(cumulative)
        drawdowns = (cumulative - rolling_max) / rolling_max
        max_dd = float(drawdowns.min())

        var_95 = float(np.percentile(port_returns, 5))
        cvar_95 = (
            float(port_returns[port_returns <= var_95].mean())
            if np.any(port_returns <= var_95)
            else var_95
        )

        results.append(
            StressTestResult(
                scenario_name=scenario_name,
                portfolio_return=port_mean,
                max_drawdown=max_dd,
                var_95=var_95,
                cvar_95=cvar_95,
            )
        )

    return results


def monte_carlo_var(
    weights: dict[str, float],
    returns: pd.DataFrame,
    n_simulations: int = 10000,
    confidence: float = 0.95,
) -> dict:
    """Monte Carlo VaR and CVaR estimation.

    Simulates portfolio returns from multivariate normal distribution
    fitted to historical returns, then computes VaR and CVaR.

    Args:
        weights: Dict of asset -> weight
        returns: DataFrame of historical asset returns
        n_simulations: Number of Monte Carlo simulations
        confidence: Confidence level (e.g. 0.95 for 95% VaR)

    Returns:
        Dict with var, cvar, simulated_returns (list)
    """
    assets = list(weights.keys())
    w = np.array([weights[a] for a in assets])
    mu = returns[assets].mean().values
    Sigma = returns[assets].cov().values

    np.random.seed(42)
    simulated = np.random.multivariate_normal(mu, Sigma, size=n_simulations)
    port_returns = simulated @ w

    alpha = 1.0 - confidence
    var = float(np.percentile(port_returns, alpha * 100))
    cvar = (
        float(port_returns[port_returns <= var].mean())
        if np.any(port_returns <= var)
        else var
    )

    return {
        "var": var,
        "cvar": cvar,
        "simulated_returns": port_returns.tolist(),
    }
