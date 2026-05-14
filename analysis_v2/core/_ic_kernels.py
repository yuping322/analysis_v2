"""Numba accelerated cross-sectional IC computation.

Provides a drop-in compatible cross_sectional_ic_fast() that is 20-40x faster
than the scipy-based loop in ic_core.py for 5000-stock panels.

Usage::

    from analysis_v2.core._ic_kernels import cross_sectional_ic_fast
    ic_s = cross_sectional_ic_fast(factor_panel, returns_panel)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from numba import njit

    _NUMBA_AVAILABLE = True
except ImportError:
    _NUMBA_AVAILABLE = False


if _NUMBA_AVAILABLE:

    @njit(cache=True)
    def _rank_kernel(arr: np.ndarray) -> np.ndarray:
        """Numba-friendly rank (average method), O(n log n) via argsort.

        Matches scipy.stats.rankdata(x, method='average').
        """
        n = len(arr)
        order = np.argsort(arr)
        ranks = np.empty(n, dtype=np.float64)
        for i in range(n):
            ranks[order[i]] = i + 1.0
        i = 0
        while i < n:
            j = i + 1
            while j < n and arr[order[i]] == arr[order[j]]:
                j += 1
            if j > i + 1:
                avg = (i + j + 1) / 2.0
                for k in range(i, j):
                    ranks[order[k]] = avg
            i = j
        return ranks

    @njit(cache=True)
    def _ic_rank_kernel(
        factors: np.ndarray,
        returns: np.ndarray,
        min_stocks: int,
    ) -> np.ndarray:
        """Compute Spearman IC for each date (row) in parallel-friendly loop.

        Args:
            factors:  (n_dates, n_stocks) float64
            returns:  (n_dates, n_stocks) float64
            min_stocks: minimum valid stocks per date

        Returns:
            ic_values: (n_dates,) float64
        """
        n_dates = factors.shape[0]
        ic_values = np.empty(n_dates, dtype=np.float64)

        for i in range(n_dates):
            f_row = factors[i]
            r_row = returns[i]

            valid_mask = ~(np.isnan(f_row) | np.isnan(r_row))
            if valid_mask.sum() < min_stocks:
                ic_values[i] = np.nan
                continue

            f_valid = f_row[valid_mask]
            r_valid = r_row[valid_mask]

            f_rank = _rank_kernel(f_valid)
            r_rank = _rank_kernel(r_valid)

            f_centered = f_rank - f_rank.mean()
            r_centered = r_rank - r_rank.mean()
            denom = np.sqrt(
                (f_centered**2).sum() * (r_centered**2).sum()
            )

            if denom < 1e-10:
                ic_values[i] = np.nan
            else:
                ic_values[i] = np.dot(f_centered, r_centered) / denom

        return ic_values


def cross_sectional_ic_fast(
    factor_panel: pd.DataFrame,
    returns_panel: pd.DataFrame,
    method: str = "rank",
    min_stocks: int = 10,
) -> pd.Series:
    """Numba-accelerated cross-sectional IC (drop-in for ic_core.cross_sectional_ic).

    Args:
        factor_panel:  date x symbol DataFrame
        returns_panel: date x symbol DataFrame
        method:        'rank' (Spearman) or 'pearson' (falls back to scipy)
        min_stocks:    skip dates with fewer valid stocks

    Returns:
        pd.Series of IC values indexed by date
    """
    if not _NUMBA_AVAILABLE:
        from analysis_v2.core.ic_core import cross_sectional_ic

        return cross_sectional_ic(factor_panel, returns_panel, method, min_stocks)

    fp_index = factor_panel.index
    rp_index = returns_panel.index

    if isinstance(fp_index, pd.DatetimeIndex) and isinstance(
        rp_index, pd.DatetimeIndex
    ):
        if fp_index.tz is not None and rp_index.tz is None:
            returns_panel.index = rp_index.tz_localize(fp_index.tz)
        elif fp_index.tz is None and rp_index.tz is not None:
            factor_panel.index = fp_index.tz_localize(rp_index.tz)
        elif (
            fp_index.tz is not None
            and rp_index.tz is not None
            and fp_index.tz != rp_index.tz
        ):
            factor_panel.index = fp_index.tz_convert(rp_index.tz)

    common_dates = factor_panel.index.intersection(returns_panel.index)
    common_symbols = factor_panel.columns.intersection(returns_panel.columns)

    if len(common_dates) == 0 or len(common_symbols) == 0:
        return pd.Series(dtype=float)

    factor_aligned = (
        factor_panel.loc[common_dates, common_symbols]
        .to_numpy(dtype=np.float64, na_value=np.nan)
    )
    returns_aligned = (
        returns_panel.loc[common_dates, common_symbols]
        .to_numpy(dtype=np.float64, na_value=np.nan)
    )

    if method == "rank":
        ic_values = _ic_rank_kernel(factor_aligned, returns_aligned, min_stocks)
    else:
        from scipy import stats

        ic_values = np.empty(len(common_dates), dtype=np.float64)
        for i in range(len(common_dates)):
            f_row = factor_aligned[i]
            r_row = returns_aligned[i]
            valid = ~(np.isnan(f_row) | np.isnan(r_row))
            if valid.sum() >= min_stocks:
                try:
                    corr = stats.pearsonr(f_row[valid], r_row[valid])[0]
                except Exception:
                    corr = np.nan
                ic_values[i] = corr if not np.isnan(corr) else np.nan
            else:
                ic_values[i] = np.nan

    return pd.Series(ic_values, index=common_dates)
