"""Cross-sectional operations for wide-panel (date × symbol) DataFrames.

Helpers used by strategy_b's factor computations and the migrated Component factors.
These operate on wide panels for vectorized cross-sectional operations.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def cross_rank(p: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank [0, 1] per date.

    Each date row is ranked independently across instruments.
    """
    return p.rank(axis=1, pct=True, na_option="keep")


def cross_zscore(p: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional z-score per date.

    Each date row is normalized independently across instruments.
    """
    mean = p.mean(axis=1)
    std = p.std(axis=1).replace(0, np.nan)
    return p.subtract(mean, axis=0).div(std, axis=0)


def negate(p: pd.DataFrame) -> pd.DataFrame:
    """Negate a panel (for factor inversion)."""
    return -p


def ind_neutralize(
    factor: pd.DataFrame,
    industry_map: dict[str, str],
) -> pd.DataFrame:
    """Cross-sectional industry neutralization via OLS residuals.

    For each date, regress factor ranks against industry dummies,
    return residuals.

    Args:
        factor: wide panel (date × symbol)
        industry_map: symbol → industry_code mapping

    Returns:
        Industry-neutralized factor panel (same shape)
    """
    result = factor.copy() * np.nan
    for date in factor.index:
        row = factor.loc[date].dropna()
        if len(row) < 10:
            continue
        inds = [industry_map.get(s, "UNKNOWN") for s in row.index]
        dummies = pd.get_dummies(inds)
        if dummies.shape[1] < 2:
            result.loc[date, row.index] = row.values
            continue
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                y = row.rank(pct=True).values
                beta = np.linalg.lstsq(dummies.values, y, rcond=None)[0]
                resid = y - dummies.values @ beta
                result.loc[date, row.index] = resid
            except np.linalg.LinAlgError:
                result.loc[date, row.index] = row.values
    return result


def safe_rank(fp: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank clipped to [0.01, 0.99].

    Matches scripts/strategy_a/lib/common.py::safe_rank.
    """
    return fp.rank(axis=1, pct=True).clip(0.01, 0.99)


def build_composite(
    factors: dict[str, pd.DataFrame],
    weights: dict[str, float],
    close: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build weighted composite score from rank-normalized wide panels.

    Args:
        factors: factor name → wide panel (date × symbol)
        weights: factor name → weight
        close: optional close panel for index alignment

    Returns:
        Composite score wide panel
    """
    if not factors:
        if close is not None:
            return pd.DataFrame(0.5, index=close.index, columns=close.columns)
        return pd.DataFrame()

    ref = next(iter(factors.values()))
    comp = pd.DataFrame(0.5, index=ref.index, columns=ref.columns)
    missing = [
        n for n in weights if n not in factors or factors[n] is None or factors[n].empty
    ]
    if missing:
        logger.warning(
            "build_composite: %d/%d weighted factors missing from panels, skipped: %s",
            len(missing),
            len(weights),
            missing,
        )
    for name, w in weights.items():
        if name in missing:
            continue
        rk = safe_rank(factors[name])
        comp += (
            rk.reindex(index=comp.index, columns=comp.columns).fillna(0.5) - 0.5
        ) * w
    if close is not None:
        comp = comp.reindex(index=close.index, columns=close.columns).sort_index()
    else:
        comp = comp.sort_index()
    return comp


def rolling_corr(
    a: pd.DataFrame,
    b: pd.DataFrame,
    window: int = 10,
) -> pd.DataFrame:
    """Rolling pairwise correlation between two wide panels.

    Computes corr(a_col, b_col) over a rolling window per column (instrument).
    Both a, b should have same index/columns.
    """
    return a.rolling(window).corr(b)


def rolling_std(p: pd.DataFrame, window: int = 60, ddof: int = 0) -> pd.DataFrame:
    """Rolling standard deviation per instrument (wide panel).

    Args:
        p: Wide panel (date x symbol).
        window: Rolling window size.
        ddof: Delta degrees of freedom. ddof=0 for population, ddof=1 for sample.

    Returns:
        Rolling std panel, same shape as input.
    """
    return p.T.rolling(window).std(ddof=ddof).T


def rolling_mean(p: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """Rolling mean per instrument (wide panel)."""
    return p.T.rolling(window).mean().T


def rolling_ewm(p: pd.DataFrame, span: int = 12) -> pd.DataFrame:
    """Exponential weighted moving average per instrument (wide panel).

    Applies pandas ewm(span=span).mean() column-wise.
    Matches the behavior needed by jq_factors.py for EMA computations.

    Returns:
        EWMA panel, same shape as input.
    """
    return p.ewm(span=span).mean()


def to_multiindex(wide: pd.DataFrame, name: str = "") -> pd.DataFrame:
    """Convert date×symbol wide panel to MultiIndex (date, symbol) format.

    Result is a single-column DataFrame suitable for Context panels.
    """
    # pandas 3.0 移除了 stack 的 dropna 参数（传了会 ValueError）。新实现
    # 本身就保留 NaN 行，等价于旧的 dropna=False——实测 2x2 含 2 个 NaN 的
    # 面板 stack() 后仍是 4 行，语义不变。
    stacked = wide.stack(future_stack=True).to_frame(name)
    stacked.index.names = ["date", "symbol"]
    return stacked


__all__ = [
    "build_composite",
    "cross_rank",
    "cross_zscore",
    "ind_neutralize",
    "negate",
    "rolling_corr",
    "rolling_ewm",
    "rolling_mean",
    "rolling_std",
    "safe_rank",
    "to_multiindex",
]
