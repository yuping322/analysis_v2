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
        _n_sym, n_dates = matrix.shape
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
        _n_sym, n_dates = matrix.shape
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
                mad = (
                    abs_devs[dev_order[cnt // 2 - 1]] + abs_devs[dev_order[cnt // 2]]
                ) / 2.0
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
                s = 0.0
                cnt = 0
                for sym in range(n_sym):
                    if gids[sym] == g and not np.isnan(col[sym]):
                        s += col[sym]
                        cnt += 1
                if cnt > 0:
                    mean_val = s / cnt
                    for sym in range(n_sym):
                        if gids[sym] == g and not np.isnan(col[sym]):
                            result[sym, d] = col[sym] - mean_val
        return result

    @njit(cache=True)
    def _cross_sectional_regress_residual(matrix, regressor_cube):
        """OLS residual per date column. Returns y - X beta (with intercept).

        matrix[sym, date]:              dependent variable
        regressor_cube[sym, k, date]:   k regressors (first column is intercept)
        """
        n_sym, n_dates = matrix.shape
        n_coef = regressor_cube.shape[1]
        result = np.full_like(matrix, np.nan)
        eps = 1e-12

        for d in range(n_dates):
            valid_idx = np.empty(n_sym, dtype=np.int64)
            cnt = 0
            for s in range(n_sym):
                y_val = matrix[s, d]
                if np.isnan(y_val):
                    continue
                ok = True
                for k in range(n_coef):
                    if np.isnan(regressor_cube[s, k, d]):
                        ok = False
                        break
                if ok:
                    valid_idx[cnt] = s
                    cnt += 1

            if cnt < n_coef + 1:
                continue

            XtX = np.zeros((n_coef, n_coef))
            Xty = np.zeros(n_coef)

            for i in range(cnt):
                s = valid_idx[i]
                y_val = matrix[s, d]

                for k in range(n_coef):
                    x_val = regressor_cube[s, k, d]
                    Xty[k] += x_val * y_val
                    for j in range(k, n_coef):
                        v = x_val * regressor_cube[s, j, d]
                        XtX[k, j] += v
                        if j != k:
                            XtX[j, k] += v

            degenerate = False
            for k in range(n_coef):
                if XtX[k, k] < eps:
                    degenerate = True
                    break
            if degenerate:
                continue

            beta, _, _, _ = np.linalg.lstsq(XtX, Xty)

            for i in range(cnt):
                s = valid_idx[i]
                y_val = matrix[s, d]
                pred = 0.0
                for k in range(n_coef):
                    pred += beta[k] * regressor_cube[s, k, d]
                result[s, d] = y_val - pred

        return result

else:

    def _cross_sectional_winsorize(matrix, n=3.0):
        """Pure-pandas fallback for winsorize."""
        _n_sym, n_dates = matrix.shape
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
        _n_sym, n_dates = matrix.shape
        result = np.full_like(matrix, np.nan)
        for d in range(n_dates):
            col = matrix[:, d]
            for g in range(ng):
                mask = (gids == g) & ~np.isnan(col)
                if mask.sum() > 0:
                    mean_val = col[mask].mean()
                    result[mask, d] = col[mask] - mean_val
        return result

    def _cross_sectional_regress_residual(matrix, regressor_cube):
        """Pure-numpy fallback: OLS residual per date column."""
        _n_sym, n_dates = matrix.shape
        n_coef = regressor_cube.shape[1]
        result = np.full_like(matrix, np.nan)

        for d in range(n_dates):
            y = matrix[:, d]
            valid = ~np.isnan(y)
            for k in range(n_coef):
                valid &= ~np.isnan(regressor_cube[:, k, d])
            n_valid = valid.sum()
            if n_valid < n_coef + 1:
                continue

            X = regressor_cube[valid, :, d]
            y_valid = y[valid]

            try:
                beta, _res, _rank, _sv = np.linalg.lstsq(X, y_valid, rcond=None)
            except np.linalg.LinAlgError:
                continue

            pred = X @ beta
            result[valid, d] = y_valid - pred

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


def cs_regress_residual(
    series: pd.Series,
    regressors: pd.DataFrame,
    intercept: bool = True,
) -> pd.Series:
    """Cross-sectional OLS residual per date.

    For each date, regresses ``series`` on ``regressors`` (plus intercept)
    and returns the residual.  Useful for factor orthogonalization (e.g.
    Barra-style risk factor neutralization).

    Args:
        series: Factor values with MultiIndex (date, symbol).
        regressors: DataFrame with same MultiIndex; each column is one
            regressor (e.g. log(market_cap), industry dummies, ...).
        intercept: If True (default), prepend an intercept column.

    Returns:
        Residual series with same index.
    """
    mat, syms, dates = panel_to_matrix(series)
    n_reg = len(regressors.columns)
    n_cols = n_reg + (1 if intercept else 0)

    # build regressor cube (n_sym × n_cols × n_dates)
    cube = np.empty((len(syms), n_cols, len(dates)))
    cube.fill(np.nan)

    col_idx = 0
    if intercept:
        # intercept column: 1.0 for every (symbol, date) that appears
        ones = pd.Series(1.0, index=series.index)
        ones_mat, _, _ = panel_to_matrix(ones)
        cube[:, 0, :] = ones_mat
        col_idx = 1

    for col_name in regressors.columns:
        reg_series = regressors[col_name]
        if not isinstance(reg_series, pd.Series):
            reg_series = pd.Series(reg_series, index=series.index)
        reg_mat, rs, rd = panel_to_matrix(reg_series)
        # align to canonical symbols/dates
        if not rs.equals(syms) or not rd.equals(dates):
            reg_mat = _align_matrix(reg_mat, rs, rd, syms, dates)
        cube[:, col_idx, :] = reg_mat
        col_idx += 1

    return matrix_to_panel(_cross_sectional_regress_residual(mat, cube), syms, dates)


def cs_neutralize(
    series: pd.Series,
    by: pd.Series,
) -> pd.Series:
    """Cross-sectional neutralization by categorical groups.

    Regresses factor values on one-hot encoded group dummies (with intercept)
    and returns the residual.  Equivalent to subtracting group-adjusted mean.

    Args:
        series: Factor values with MultiIndex (date, symbol).
        by: Categorical group labels with same index (e.g. industry sector).

    Returns:
        Residual series with same index.
    """
    # factorize to integers, then one-hot encode (drop first to avoid Dummy Trap)
    codes, _ = by.factorize(sort=True)
    cats_sorted = sorted(set(codes) - {-1})
    if len(cats_sorted) < 2:
        # only one group or all -1: cannot neutralize
        mat, syms, dates = panel_to_matrix(series)
        result = np.full_like(mat, np.nan)
        return matrix_to_panel(result, syms, dates)

    dummies = pd.get_dummies(codes, drop_first=True)
    dummies.index = series.index
    dummies.columns = [f"_g{c}" for c in dummies.columns]

    return cs_regress_residual(series, dummies, intercept=True)


def _align_matrix(
    mat: np.ndarray,
    src_syms: pd.Index,
    src_dates: pd.Index,
    tgt_syms: pd.Index,
    tgt_dates: pd.Index,
) -> np.ndarray:
    """Reindex a (symbols × dates) matrix to a canonical symbol/date order."""
    out = np.full((len(tgt_syms), len(tgt_dates)), np.nan)
    sym_map = {s: i for i, s in enumerate(src_syms)}
    date_map = {d: j for j, d in enumerate(src_dates)}
    for ti, s in enumerate(tgt_syms):
        si = sym_map.get(s)
        if si is None:
            continue
        for tj, d in enumerate(tgt_dates):
            dj = date_map.get(d)
            if dj is not None:
                out[ti, tj] = mat[si, dj]
    return out
