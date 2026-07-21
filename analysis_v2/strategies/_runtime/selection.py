"""Top-K selection helpers (improvement I2 §_row_topk_equal_weights).

Pure functions. No state. Same inputs -> same outputs.

The default behavior follows the legacy
``protocol._row_topk_equal_weights`` semantics:

    - For each row (date), pick top-K by score (NaN -> skip)
    - Assign weight 1/K to each picked symbol
    - NaN scores -> weight 0
    - Rows with fewer than K valid scores scale to sum to 1
    - Ties broken by lex order (via nlargest preserving original index order)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def topk_equal_weights(composite: pd.DataFrame, top_k: int) -> pd.DataFrame:
    """Convert a composite-score panel into a top-K equal-weight matrix."""
    if composite.empty:
        return pd.DataFrame()
    k = max(1, int(top_k))
    aligned = composite.copy()

    def _row_weights(row: pd.Series) -> pd.Series:
        out = pd.Series(0.0, index=row.index)
        valid = row.dropna()
        if valid.empty:
            return out
        n = min(k, len(valid))
        top = valid.nlargest(n)
        out.loc[top.index] = 1.0 / n
        return out

    weights = aligned.apply(_row_weights, axis=1)
    return weights.astype(float)


def apply_rebalance_mask(
    weights: pd.DataFrame,
    rebalance_days: int,
    anchor: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Mask out non-rebalance days; forward-fill the remaining rows.

    If ``rebalance_days <= 1``, return the matrix unchanged.
    """
    if rebalance_days <= 1:
        return weights
    if weights.empty:
        return weights
    if anchor is None:
        anchor = weights.index[0]
    delta = weights.index.searchsorted(anchor)
    mask = (np.arange(len(weights.index)) - delta) % rebalance_days == 0
    # Use NaN (not 0.0) as placeholder so ffill propagates values forward.
    out = weights.where(pd.Series(mask, index=weights.index), float("nan"))
    return out.ffill().fillna(0.0)
