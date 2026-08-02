"""Lightweight feature drift monitoring using train-frozen reference stats."""

from __future__ import annotations

import pandas as pd


def missing_rate(frame: pd.DataFrame, features: list[str]) -> dict[str, float]:
    """Return per-feature missing rates for an inference batch."""
    return {
        name: float(frame[name].isna().mean()) for name in features if name in frame
    }


def mean_shift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
) -> dict[str, float]:
    """Return current mean minus reference mean for observable drift."""
    return {
        name: float(current[name].mean() - reference[name].mean())
        for name in features
        if name in reference and name in current
    }
