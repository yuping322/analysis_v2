"""Portfolio weight schemes — shared weight calculation utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd


def equal_weights(keys: list[str]) -> dict[str, float]:
    """Equal weight allocation: 1/n for each key."""
    if not keys:
        return {}
    w = 1.0 / len(keys)
    return dict.fromkeys(keys, w)


def normalize_weight_scores(scores: dict[str, float]) -> dict[str, float]:
    """Normalize numeric scores to sum-to-one weights.

    Args:
        scores: Dict of key -> unnormalized score

    Returns:
        Dict of key -> weight (sums to 1). If all scores are 0, returns equal weights.
    """
    total = sum(scores.values())
    if total > 0:
        return {k: v / total for k, v in scores.items()}
    return equal_weights(list(scores.keys()))


def inverse_volatility_weights(volatilities: dict[str, float]) -> dict[str, float]:
    """Inverse volatility weighting: 1/vol, normalized to sum-to-one.

    Args:
        volatilities: Dict of key -> annualized volatility

    Returns:
        Dict of key -> weight
    """
    scores = {}
    for k, v in volatilities.items():
        if v > 0:
            scores[k] = 1.0 / v
        elif v == 0:
            raise ValueError(f"inverse_volatility_weights: zero volatility for {k}")
        else:
            raise ValueError(f"inverse_volatility_weights: negative volatility for {k}")
    return normalize_weight_scores(scores)


def inverse_covariance_weights(cov_matrix: pd.DataFrame) -> dict[str, float]:
    """Minimum variance portfolio via Moore-Penrose pseudo-inverse.

    Args:
        cov_matrix: Covariance matrix (index and columns are asset names)

    Returns:
        Dict of asset -> weight
    """
    n = len(cov_matrix)
    if n == 0:
        return {}
    assets = list(cov_matrix.columns)
    inv_cov = np.linalg.pinv(cov_matrix.values)
    ones = np.ones(n)
    w = inv_cov @ ones
    denom = ones @ w
    if np.abs(denom) < 1e-12:
        return dict.fromkeys(assets, 1.0 / n)
    w = w / denom
    return {a: float(w[i]) for i, a in enumerate(assets)}
