"""Constraint rules — vendored from v3/rules/constraint_rules.py."""

from __future__ import annotations

import pandas as pd


def cap_weights(weights: pd.DataFrame, max_weight: float) -> pd.DataFrame:
    """Cap individual weights and re-normalize to sum-to-1 per date."""
    capped = weights.copy()
    capped["weight"] = capped["weight"].clip(upper=max_weight)
    capped["weight"] = capped.groupby("trade_date")["weight"].transform(
        lambda s: s / s.sum() if s.sum() > 0 else s
    )
    return capped
