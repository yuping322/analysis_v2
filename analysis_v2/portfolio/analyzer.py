"""Portfolio analysis — exposure analysis and weight optimization."""
from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_industry_exposure(
    positions: pd.DataFrame,
    industry_col: str = "industry",
    weight_col: str = "weight",
) -> dict[str, float]:
    """Calculate industry exposure from position weights.

    Args:
        positions: DataFrame with stock, weight, and industry columns
        industry_col: Column name for industry classification
        weight_col: Column name for position weights

    Returns:
        Dict of industry -> normalized exposure
    """
    if positions.empty or industry_col not in positions.columns:
        return {}

    if weight_col not in positions.columns:
        return {}

    industry_weights = positions.groupby(industry_col)[weight_col].sum()
    total = industry_weights.sum()
    if total > 0:
        return (industry_weights / total).to_dict()
    return industry_weights.to_dict()


def calculate_factor_exposure(
    positions: pd.DataFrame,
    factor_data: dict[str, pd.Series],
    stock_col: str = "stock",
    weight_col: str = "weight",
) -> dict[str, float]:
    """Calculate weighted average factor exposure.

    Args:
        positions: DataFrame with stock and weight columns
        factor_data: Dict of factor_name -> Series (index=stock)
        stock_col: Column name for stock identifiers
        weight_col: Column name for position weights

    Returns:
        Dict of factor_name -> weighted exposure
    """
    if positions.empty or not factor_data:
        return {}

    weights = positions.set_index(stock_col)[weight_col]
    total_weight = weights.sum()

    exposures: dict[str, float] = {}
    for factor_name, values in factor_data.items():
        common = weights.index.intersection(values.index)
        if common.empty:
            continue
        aligned_w = weights[common]
        aligned_v = values[common]
        exposure = float((aligned_w * aligned_v).sum() / total_weight) if total_weight > 0 else 0.0
        exposures[factor_name] = exposure

    return exposures


def optimize_weights(
    returns: pd.DataFrame | dict[str, pd.Series],
    method: str = "equal",
    risk_free_rate: float = 0.03,
) -> dict[str, float]:
    """Optimize portfolio weights.

    Args:
        returns: DataFrame of asset returns (columns=assets) or dict
        method: 'equal', 'ic_ir', 'min_risk', 'risk_parity'
        risk_free_rate: Annual risk-free rate

    Returns:
        Dict of asset -> weight
    """
    if isinstance(returns, dict):
        returns = pd.DataFrame(returns)

    assets = returns.columns.tolist()
    n = len(assets)

    if method == "equal":
        w = 1.0 / n
        return {a: w for a in assets}

    if method == "ic_ir":
        annualized = returns * 252
        ic_irs: dict[str, float] = {}
        for col in assets:
            mu = annualized[col].mean()
            sigma = annualized[col].std()
            ic_irs[col] = abs((mu - risk_free_rate) / sigma) if sigma > 0 else 0.0
        total = sum(ic_irs.values())
        if total > 0:
            return {a: v / total for a, v in ic_irs.items()}
        return {a: 1.0 / n for a in assets}

    if method == "min_risk":
        cov = returns.cov() * 252
        inv_cov = np.linalg.pinv(cov.values)
        ones = np.ones(n)
        w = inv_cov @ ones / (ones @ inv_cov @ ones)
        return {a: float(w[i]) for i, a in enumerate(assets)}

    if method == "risk_parity":
        vols = {a: float(returns[a].std() * np.sqrt(252)) for a in assets}
        inv_vol = {a: 1.0 / v if v > 0 else 1.0 for a, v in vols.items()}
        total = sum(inv_vol.values())
        return {a: v / total for a, v in inv_vol.items()}

    w = 1.0 / n
    return {a: w for a in assets}


def calculate_concentration(weights: dict[str, float]) -> dict[str, float]:
    """Calculate portfolio concentration metrics.

    Args:
        weights: Dict of asset -> weight

    Returns:
        Dict with top1, top3, top5 concentration and HHI index
    """
    sorted_w = sorted(weights.values(), reverse=True)
    hhi = sum(w ** 2 for w in sorted_w)

    return {
        "top1": sorted_w[0] if sorted_w else 0.0,
        "top3": sum(sorted_w[:3]) if len(sorted_w) >= 3 else sum(sorted_w),
        "top5": sum(sorted_w[:5]) if len(sorted_w) >= 5 else sum(sorted_w),
        "hhi": hhi,
        "effective_n": 1.0 / hhi if hhi > 0 else 0.0,
    }
