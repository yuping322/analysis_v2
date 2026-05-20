"""Cross-sectional numba kernels — rank, zscore per date group.

Operates on (symbols × dates) matrices, computing statistics
across all symbols for each date independently.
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
    def _cross_sectional_rank(matrix):
        """Rank each column (date) across symbols. Returns percentile rank (0~1).

        Within each column, NaN values are ignored.
        """
        n_sym, n_dates = matrix.shape
        result = np.full_like(matrix, np.nan)
        for d in range(n_dates):
            col = matrix[:, d]
            vals = np.empty(n_sym)
            idxs = np.empty(n_sym, dtype=np.int64)
            cnt = 0
            for s in range(n_sym):
                if not np.isnan(col[s]):
                    vals[cnt] = col[s]
                    idxs[cnt] = s
                    cnt += 1
            if cnt < 2:
                continue
            order = np.argsort(vals[:cnt])
            for r in range(cnt):
                result[idxs[order[r]], d] = (r + 1) / cnt
        return result

    @njit(cache=True)
    def _cross_sectional_zscore(matrix):
        """Z-score each column (date) across symbols (sample std, ddof=1).

        Within each column, NaN values are ignored.
        """
        n_sym, n_dates = matrix.shape
        result = np.full_like(matrix, np.nan)
        eps = 1e-12
        for d in range(n_dates):
            col = matrix[:, d]
            s = 0.0
            sq = 0.0
            cnt = 0
            for sym in range(n_sym):
                if not np.isnan(col[sym]):
                    s += col[sym]
                    sq += col[sym] * col[sym]
                    cnt += 1
            if cnt < 2:
                continue
            mean_val = s / cnt
            var_val = sq / cnt - mean_val * mean_val
            var_val = var_val * cnt / (cnt - 1)
            std_val = np.sqrt(var_val) if var_val > eps else eps
            for sym in range(n_sym):
                if not np.isnan(col[sym]):
                    result[sym, d] = (col[sym] - mean_val) / std_val
        return result

else:

    def _cross_sectional_rank(matrix):
        n_sym, n_dates = matrix.shape
        result = np.full_like(matrix, np.nan)
        for d in range(n_dates):
            col = matrix[:, d]
            valid = ~np.isnan(col)
            n_valid = valid.sum()
            if n_valid < 2:
                continue
            order = np.argsort(col[valid])
            ranks = np.empty(n_valid)
            for r, idx in enumerate(order):
                ranks[idx] = (r + 1) / n_valid
            result[valid, d] = ranks
        return result

    def _cross_sectional_zscore(matrix):
        n_sym, n_dates = matrix.shape
        result = np.full_like(matrix, np.nan)
        eps = 1e-12
        for d in range(n_dates):
            col = matrix[:, d]
            valid = ~np.isnan(col)
            n_valid = valid.sum()
            if n_valid < 2:
                continue
            m = col[valid].mean()
            s = col[valid].std(ddof=1)
            s = max(s, eps)
            result[valid, d] = (col[valid] - m) / s
        return result


if _NUMBA_AVAILABLE:

    @njit(cache=True)
    def _cross_sectional_winsorize(matrix, n=3.0):
        """MAD-based winsorize per column (date).

        Clips values outside [median - n*scale, median + n*scale],
        scale = MAD * 1.4826.  Matches factors/preprocess.py::winsorize_series.
        """
        n_sym, n_dates = matrix.shape
        result = np.full_like(matrix, np.nan)
        for d in range(n_dates):
            col = matrix[:, d]
            vals = np.empty(n_sym)
            cnt = 0
            for s in range(n_sym):
                if not np.isnan(col[s]):
                    vals[cnt] = col[s]
                    cnt += 1
            if cnt < 3:
                continue
            # median
            order = np.argsort(vals[:cnt])
            sv = vals[order]
            if cnt % 2 == 1:
                median = sv[cnt // 2]
            else:
                median = (sv[cnt // 2 - 1] + sv[cnt // 2]) / 2.0
            # MAD (median of absolute deviations)
            abs_devs = np.empty(cnt)
            for k in range(cnt):
                abs_devs[k] = abs(vals[k] - median)
            dev_order = np.argsort(abs_devs)
            if cnt % 2 == 1:
                mad = abs_devs[dev_order[cnt // 2]]
            else:
                mad = (abs_devs[dev_order[cnt // 2 - 1]] + abs_devs[dev_order[cnt // 2]]) / 2.0
            if mad < 1e-12:
                continue
            scale = mad * 1.4826
            lower = median - n * scale
            upper = median + n * scale
            for s in range(n_sym):
                if not np.isnan(col[s]):
                    result[s, d] = max(lower, min(upper, col[s]))
        return result

    @njit(cache=True)
    def _cross_sectional_demean(matrix, gids, ng):
        """Subtract group mean per column (date).

        matrix[sym, date]: values
        gids[sym]:         integer group label for each symbol (0..ng-1)
        """
        n_sym, n_dates = matrix.shape
        result = np.full_like(matrix, np.nan)
        for d in range(n_dates):
            col = matrix[:, d]
            for g in range(ng):
                s = 0.0; cnt = 0
                for sym in range(n_sym):
                    if gids[sym] == g and not np.isnan(col[sym]):
                        s += col[sym]; cnt += 1
                if cnt > 0:
                    mean_val = s / cnt
                    for sym in range(n_sym):
                        if gids[sym] == g and not np.isnan(col[sym]):
                            result[sym, d] = col[sym] - mean_val
        return result

else:

    def _cross_sectional_winsorize(matrix, n=3.0):
        """Pure-pandas fallback for winsorize."""
        n_sym, n_dates = matrix.shape
        result = np.full_like(matrix, np.nan)
        for d in range(n_dates):
            col = matrix[:, d]
            valid = ~np.isnan(col)
            if valid.sum() < 3:
                continue
            vals = col[valid]
            med = np.median(vals)
            mad = np.median(np.abs(vals - med))
            if mad < 1e-12:
                continue
            scale = mad * 1.4826
            lower = med - n * scale
            upper = med + n * scale
            clipped = np.clip(vals, lower, upper)
            result[valid, d] = clipped
        return result

    def _cross_sectional_demean(matrix, gids, ng):
        """Pure-pandas fallback for demean."""
        n_sym, n_dates = matrix.shape
        result = np.full_like(matrix, np.nan)
        for d in range(n_dates):
            col = matrix[:, d]
            for g in range(ng):
                mask = (gids == g) & ~np.isnan(col)
                if mask.sum() > 0:
                    mean_val = col[mask].mean()
                    result[mask, d] = col[mask] - mean_val
        return result


# ── Public helpers (matrix ↔ panel) ──


def panel_to_matrix(
    series: pd.Series,
) -> tuple[np.ndarray, pd.Index, pd.Index]:
    """Convert MultiIndex (date, symbol) Series to (symbols × dates) matrix.

    Returns:
        (matrix, symbols, dates): matrix[sym_idx, date_idx] = value
    """
    idx = series.index
    symbols = idx.get_level_values("symbol").unique()
    dates = idx.get_level_values("date").unique()
    n_sym, n_dates = len(symbols), len(dates)
    sym_map = {s: i for i, s in enumerate(symbols)}
    date_map = {d: i for i, d in enumerate(dates)}
    matrix = np.full((n_sym, n_dates), np.nan)
    raw = series.values if isinstance(series, pd.Series) else series
    for (dt, sym), val in zip(idx, raw):  # noqa: B905
        if not np.isnan(val):
            si = sym_map.get(sym)
            di = date_map.get(dt)
            if si is not None and di is not None:
                matrix[si, di] = val
    return matrix, symbols, dates


def matrix_to_panel(
    matrix: np.ndarray,
    symbols: pd.Index,
    dates: pd.Index,
) -> pd.Series:
    """Flatten (symbols × dates) matrix back to MultiIndex (date, symbol) Series.

    Flattens column-major: all symbols for each date in sequence.
    """
    idx = pd.MultiIndex.from_product([dates, symbols], names=["date", "symbol"])
    return pd.Series(matrix.ravel("F"), index=idx)


# ── 公共 API: Series in → Series out ──


def cs_rank(series: pd.Series) -> pd.Series:
    """Cross-sectional rank per date. Returns percentile rank (0~1)."""
    mat, syms, dates = panel_to_matrix(series)
    return matrix_to_panel(_cross_sectional_rank(mat), syms, dates)


def cs_zscore(series: pd.Series) -> pd.Series:
    """Cross-sectional z-score per date."""
    mat, syms, dates = panel_to_matrix(series)
    return matrix_to_panel(_cross_sectional_zscore(mat), syms, dates)


def cs_winsorize(series: pd.Series, n: float = 3.0) -> pd.Series:
    """MAD-based winsorize per date. Clips at median ± n * (MAD * 1.4826)."""
    mat, syms, dates = panel_to_matrix(series)
    return matrix_to_panel(_cross_sectional_winsorize(mat, n), syms, dates)


def cs_demean(series: pd.Series, by: pd.Series) -> pd.Series:
    """Subtract group mean per date.

    Args:
        series: factor values with MultiIndex (date, symbol)
        by: group labels with same MultiIndex (e.g. industry sector)

    Returns:
        demeaned series with same index.
    """
    mat, syms, dates = panel_to_matrix(series)
    # stable group labels: first date's mapping per symbol
    by_first = by.loc[dates[0]] if isinstance(by.index, pd.MultiIndex) else by
    cats, _ = pd.factorize(by_first, sort=True)
    ng = int(cats.max()) + 1 if len(cats) > 0 else 0
    return matrix_to_panel(_cross_sectional_demean(mat, cats, ng), syms, dates)
