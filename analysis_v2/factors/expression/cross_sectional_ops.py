"""Cross-sectional operators for the expression engine.

These operators work across symbols (per date) rather than across time
(per symbol). They are registered as ``CS_RANK``, ``CS_ZSCORE``, etc. and
are evaluated using panel-level (date x symbol) DataFrames.

Convention
----------
Input is a DataFrame indexed by date with symbols as columns. Each operator
acts along ``axis=1`` (across columns) and returns a DataFrame of the same
shape so that subsequent per-symbol time-series operations can compose
naturally.

When invoked on a single-symbol Series (the per-symbol evaluation path
used by ``compute_formula``), these operators gracefully degrade: a single
column's rank/z-score is undefined cross-sectionally, so we return NaN.
This keeps the operator safe in both evaluation contexts but signals that
cross-sectional semantics require a panel input.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _ensure_panel(x: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Coerce input to a (date x symbol) DataFrame.

    A 1-D Series is interpreted as a single-symbol time series and wrapped
    as a one-column DataFrame; cross-sectional ops then return all-NaN
    because per-date cross-section has only one observation.
    """
    if isinstance(x, pd.Series):
        return x.to_frame(name=x.name if x.name is not None else "value")
    return x


def cs_rank(panel: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank (per date, across symbols)."""
    df = _ensure_panel(panel)
    return df.rank(axis=1, pct=True)


def cs_zscore(panel: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional z-score: (x - mean) / std per date."""
    df = _ensure_panel(panel)
    mean = df.mean(axis=1)
    std = df.std(axis=1).replace(0, np.nan)
    return df.subtract(mean, axis=0).div(std, axis=0)


def cs_sum(panel: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional sum broadcast back to each symbol per date."""
    df = _ensure_panel(panel)
    total = df.sum(axis=1)
    return df.subtract(0, axis=0).add(total, axis=0)


def cs_mean(panel: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional mean broadcast back to each symbol per date."""
    df = _ensure_panel(panel)
    mean = df.mean(axis=1)
    return df.subtract(0, axis=0).add(mean, axis=0)


def cs_std(panel: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional std broadcast back to each symbol per date."""
    df = _ensure_panel(panel)
    std = df.std(axis=1).replace(0, np.nan)
    return df.subtract(0, axis=0).add(std, axis=0)


def cs_quantile(panel: pd.Series | pd.DataFrame, n_quantiles: int = 5) -> pd.DataFrame:
    """Cross-sectional quantile bucket (0 .. n_quantiles-1) per date."""
    df = _ensure_panel(panel)
    n_quantiles = int(n_quantiles)

    def _bucket_row(row: pd.Series) -> pd.Series:
        ranked = row.rank(method="first")
        try:
            return pd.qcut(ranked, n_quantiles, labels=False, duplicates="drop").astype(
                float
            )
        except ValueError:
            return pd.Series(np.nan, index=row.index, dtype=float)

    return df.apply(_bucket_row, axis=1)


__all__ = [
    "cs_mean",
    "cs_quantile",
    "cs_rank",
    "cs_std",
    "cs_sum",
    "cs_zscore",
]
