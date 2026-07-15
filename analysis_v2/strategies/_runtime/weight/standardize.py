"""Per-factor cross-section standardization helpers (raw / zscore / rank_pct).

These are stateless helpers used by the ComposeOp implementations. They take
a wide ``DataFrame(date x symbol)`` and return the transformed panel.

For ``zscore``: per-row standardization ``(x - mean) / (std + 1e-10)``;
NaN handling uses row-level skipna via ``mean`` / ``std`` (default behaviour).
For ``rank_pct``: per-row rank divided by ``len - 1`` in [0, 1]; tied values
average their ranks.
For ``raw``: identity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def raw_transform(panel: pd.DataFrame) -> pd.DataFrame:
    """Identity transform — return input unchanged."""
    return panel


def zscore_transform(panel: pd.DataFrame) -> pd.DataFrame:
    """Row-wise z-score with NaN-safe mean/std.

    NaN rows yield NaN output (the cross-section has too few valid points).
    """
    mean = panel.mean(axis=1)
    std = panel.std(axis=1)
    return panel.sub(mean, axis=0).div(std.add(1e-10), axis=0)


def rank_pct_transform(panel: pd.DataFrame) -> pd.DataFrame:
    """Row-wise percentile rank in [0, 1] (method='average' for ties).

    NaN values remain NaN after ranking.
    """
    return panel.rank(axis=1, pct=True, na_option="keep")


_TRANSFORMS = {
    "raw": raw_transform,
    "zscore": zscore_transform,
    "rank_pct": rank_pct_transform,
}


def apply_standardize(panel: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Dispatch helper."""
    if mode not in _TRANSFORMS:
        raise ValueError(
            f"unknown standardize mode {mode!r}; valid: {list(_TRANSFORMS)}"
        )
    return _TRANSFORMS[mode](panel)
