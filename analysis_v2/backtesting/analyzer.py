"""Portfolio analysis — exposure analysis, concentration metrics, and weight optimization."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .weights import (
    equal_weights,
    inverse_covariance_weights,
    inverse_volatility_weights,
    normalize_weight_scores,
)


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
        exposure = (
            float((aligned_w * aligned_v).sum() / total_weight)
            if total_weight > 0
            else 0.0
        )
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

    if method == "equal":
        return equal_weights(assets)

    if method == "ic_ir":
        annualized = returns * 252
        scores: dict[str, float] = {}
        for col in assets:
            mu = annualized[col].mean()
            sigma = annualized[col].std()
            scores[col] = abs((mu - risk_free_rate) / sigma) if sigma > 0 else 0.0
        return normalize_weight_scores(scores)

    if method == "min_risk":
        cov = returns.cov() * 252
        return inverse_covariance_weights(cov)

    if method == "risk_parity":
        vols = {a: float(returns[a].std() * np.sqrt(252)) for a in assets}
        return inverse_volatility_weights(vols)

    return equal_weights(assets)


def calculate_concentration(weights: dict[str, float]) -> dict[str, float]:
    """Calculate portfolio concentration metrics.

    Args:
        weights: Dict of asset -> weight

    Returns:
        Dict with top1, top3, top5 concentration and HHI index
    """
    sorted_w = sorted(weights.values(), reverse=True)
    hhi = sum(w**2 for w in sorted_w)

    return {
        "top1": sorted_w[0] if sorted_w else 0.0,
        "top3": sum(sorted_w[:3]) if len(sorted_w) >= 3 else sum(sorted_w),
        "top5": sum(sorted_w[:5]) if len(sorted_w) >= 5 else sum(sorted_w),
        "hhi": hhi,
        "effective_n": 1.0 / hhi if hhi > 0 else 0.0,
    }


def calculate_shannon_entropy(weights: dict[str, float]) -> float:
    """Normalized Shannon entropy (0-1, 1=fully diversified)."""
    if not weights:
        return 0.0
    total = sum(weights.values())
    if total <= 0:
        return 0.0
    probs = np.array([w / total for w in weights.values()])
    entropy = -np.sum(probs * np.log2(probs + 1e-10))
    n = len(probs)
    max_entropy = np.log2(n) if n > 0 else 1.0
    return float(entropy / max_entropy) if max_entropy > 0 else 0.0


def calculate_gini_coefficient(weights: dict[str, float]) -> float:
    """Gini coefficient (0=perfect equality, 1=perfect concentration)."""
    if not weights:
        return 0.0
    sorted_w = np.sort(list(weights.values()))
    n = len(sorted_w)
    if n == 0 or sorted_w.sum() == 0:
        return 0.0
    cumsum = np.cumsum(sorted_w)
    area = cumsum.sum()
    gini = (2 * area - n * sorted_w.sum()) / (n * sorted_w.sum())
    return float(gini)


def calculate_industry_rotation(
    weights_t: dict[str, float],
    weights_t1: dict[str, float],
) -> float:
    """Cosine similarity of industry weight vectors between two periods.

    1.0 = no rotation (identical weights)
    0.0 = completely different weights
    """
    all_industries = set(weights_t) | set(weights_t1)
    v1 = np.array([weights_t.get(ind, 0.0) for ind in all_industries])
    v2 = np.array([weights_t1.get(ind, 0.0) for ind in all_industries])
    norm = np.linalg.norm(v1) * np.linalg.norm(v2)
    if norm == 0:
        return 1.0
    return float(np.dot(v1, v2) / norm)


def calculate_diversification_metrics(
    positions: pd.DataFrame,
    industry_col: str = "industry",
    weight_col: str = "weight",
) -> dict[str, float]:
    """One-stop diversification: HHI + Shannon Entropy + Gini + effective positions."""
    if positions.empty or weight_col not in positions.columns:
        return {"hhi": 0.0, "entropy": 0.0, "gini": 0.0, "effective_n": 0.0}

    weights_series = positions[weight_col]
    total = weights_series.sum()
    if total <= 0:
        return {"hhi": 0.0, "entropy": 0.0, "gini": 0.0, "effective_n": 0.0}

    weight_dict = weights_series.to_dict()
    hhi = sum(w**2 for w in weight_dict.values()) / (total**2)

    concentration = calculate_concentration(
        {k: v / total for k, v in weight_dict.items()}
    )
    entropy = calculate_shannon_entropy(weight_dict)
    gini = calculate_gini_coefficient(weight_dict)

    return {
        "hhi": hhi,
        "entropy": entropy,
        "gini": gini,
        "effective_n": concentration["effective_n"],
    }
