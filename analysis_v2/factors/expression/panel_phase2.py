"""Panel (date × symbol) 扩展算子实现。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .functions import trade_when
from .phase2_ops import ts_regression


def panel_normalize(x: pd.DataFrame) -> pd.DataFrame:
    denom = x.abs().sum(axis=1).replace(0, np.nan)
    return x.div(denom, axis=0)


def panel_pasteurize(
    x: pd.DataFrame, lower_q: float = 0.01, upper_q: float = 0.99
) -> pd.DataFrame:
    lo = x.quantile(lower_q, axis=1)
    hi = x.quantile(upper_q, axis=1)
    return x.clip(lower=lo, upper=hi, axis=0)


def panel_bucket(x: pd.DataFrame, n_buckets: int = 5) -> pd.DataFrame:
    n_buckets = int(n_buckets)
    out = pd.DataFrame(index=x.index, columns=x.columns, dtype=float)
    for date in x.index:
        row = x.loc[date]
        ranked = row.rank(method="first")
        out.loc[date] = (
            (ranked * n_buckets / (len(row) + 1)).astype(int).clip(0, n_buckets - 1)
        )
    return out


def panel_group_rank(x: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    groups = groups.reindex(index=x.index, columns=x.columns)
    out = pd.DataFrame(index=x.index, columns=x.columns, dtype=float)
    for date in x.index:
        row = x.loc[date]
        grp = groups.loc[date]
        out.loc[date] = row.groupby(grp).rank(pct=True)
    return out


def panel_group_zscore(x: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    groups = groups.reindex(index=x.index, columns=x.columns)
    out = pd.DataFrame(index=x.index, columns=x.columns, dtype=float)
    for date in x.index:
        row = x.loc[date]
        grp = groups.loc[date]
        out.loc[date] = row.groupby(grp).transform(
            lambda s: (s - s.mean()) / (s.std() + 1e-10)
        )
    return out


def panel_group_neutralize(x: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    groups = groups.reindex(index=x.index, columns=x.columns)
    out = pd.DataFrame(index=x.index, columns=x.columns, dtype=float)
    for date in x.index:
        row = x.loc[date]
        grp = groups.loc[date]
        out.loc[date] = row - row.groupby(grp).transform("mean")
    return out


def panel_trade_when(
    cond: pd.DataFrame,
    alpha: pd.DataFrame,
    hold: float = 0.0,
) -> pd.DataFrame:
    cond = cond.reindex(columns=alpha.columns)
    alpha = alpha.reindex(index=cond.index, columns=cond.columns)
    out = pd.DataFrame(index=cond.index, columns=cond.columns, dtype=float)
    for col in cond.columns:
        out[col] = trade_when(cond[col], alpha[col], hold)
    return out


def panel_ts_regression(
    y: pd.DataFrame,
    x: pd.DataFrame,
    window: int,
    lag: int = 0,
    rettype: int = 0,
) -> pd.DataFrame:
    x = x.reindex(index=y.index, columns=y.columns)
    out = pd.DataFrame(index=y.index, columns=y.columns, dtype=float)
    for col in y.columns:
        if col in x.columns:
            out[col] = ts_regression(y[col], x[col], window, lag, rettype)
    return out


def panel_vector_neut(y: pd.DataFrame, x: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional neutralization: y - proj_x(y) per date."""
    x = x.reindex(index=y.index, columns=y.columns)
    out = pd.DataFrame(index=y.index, columns=y.columns, dtype=float)
    for date in y.index:
        yi = y.loc[date].to_numpy(dtype=float)
        xi = x.loc[date].to_numpy(dtype=float)
        mask = np.isfinite(yi) & np.isfinite(xi)
        if mask.sum() < 2:
            continue
        yv, xv = yi[mask], xi[mask]
        denom = float(np.dot(xv, xv))
        if denom < 1e-12:
            out.loc[date] = y.loc[date] - np.nanmean(yi)
            continue
        beta = float(np.dot(yv, xv) / denom)
        out.loc[date] = y.loc[date] - beta * x.loc[date]
    return out


def _stack_frames(*frames: pd.DataFrame, how: str = "inner") -> list[pd.DataFrame]:
    """Align all frames to a common (index, columns) shape."""
    if not frames:
        return []
    if how == "inner":
        common_idx = frames[0].index
        common_cols = frames[0].columns
        for f in frames[1:]:
            common_idx = common_idx.intersection(f.index)
            common_cols = common_cols.intersection(f.columns)
    else:
        common_idx = frames[0].index
        common_cols = frames[0].columns
        for f in frames[1:]:
            common_idx = common_idx.union(f.index)
            common_cols = common_cols.union(f.columns)
    return [f.reindex(index=common_idx, columns=common_cols) for f in frames]


def panel_vec_avg(*frames: pd.DataFrame) -> pd.DataFrame:
    """Element-wise mean of multiple factor DataFrames (per cell, ignoring NaN)."""
    aligned = _stack_frames(*frames)
    if not aligned:
        return pd.DataFrame()
    arr = np.stack([f.to_numpy(dtype=float) for f in aligned], axis=0)
    return pd.DataFrame(
        np.nanmean(arr, axis=0), index=aligned[0].index, columns=aligned[0].columns
    )


def panel_vec_sum(*frames: pd.DataFrame) -> pd.DataFrame:
    """Element-wise sum of multiple factor DataFrames (per cell, ignoring NaN)."""
    aligned = _stack_frames(*frames)
    if not aligned:
        return pd.DataFrame()
    arr = np.stack([f.to_numpy(dtype=float) for f in aligned], axis=0)
    return pd.DataFrame(
        np.nansum(arr, axis=0), index=aligned[0].index, columns=aligned[0].columns
    )


def _stack_apply(*frames: pd.DataFrame, reducer) -> pd.DataFrame:
    """Apply a numpy reducer (np.nanmin / np.nanmax / np.nansum / np.nanmean) element-wise."""
    aligned = _stack_frames(*frames)
    if not aligned:
        return pd.DataFrame()
    arr = np.stack([f.to_numpy(dtype=float) for f in aligned], axis=0)
    result = reducer(arr, axis=0)
    return pd.DataFrame(result, index=aligned[0].index, columns=aligned[0].columns)


def panel_vec_min(*frames: pd.DataFrame) -> pd.DataFrame:
    """Element-wise min across multiple factor DataFrames (per cell, ignoring NaN)."""
    return _stack_apply(*frames, reducer=np.nanmin)


def panel_vec_max(*frames: pd.DataFrame) -> pd.DataFrame:
    """Element-wise max across multiple factor DataFrames (per cell, ignoring NaN)."""
    return _stack_apply(*frames, reducer=np.nanmax)


def panel_group_vector_neut(
    y: pd.DataFrame, x: pd.DataFrame, groups: pd.DataFrame
) -> pd.DataFrame:
    """Per-group cross-sectional neutralization: within each (date, group),
    regress y on x, return residuals. Use indneutralize + vector_neut composition
    for separate concerns."""
    y = y.reindex(index=groups.index, columns=groups.columns)
    x = x.reindex(index=groups.index, columns=groups.columns)
    out = pd.DataFrame(index=groups.index, columns=groups.columns, dtype=float)
    for date in groups.index:
        gi = groups.loc[date]
        for g in gi.dropna().unique():
            mask = gi == g
            yv = y.loc[date, mask].to_numpy(dtype=float)
            xv = x.loc[date, mask].to_numpy(dtype=float)
            valid = np.isfinite(yv) & np.isfinite(xv)
            if valid.sum() < 2:
                continue
            denom = float(np.dot(xv[valid], xv[valid]))
            if denom < 1e-12:
                out.loc[date, mask] = yv - np.nanmean(yv)
            else:
                beta = float(np.dot(yv[valid], xv[valid]) / denom)
                out.loc[date, mask] = yv - beta * xv
    return out


def panel_apply_per_column(func, x: pd.DataFrame, *args, **kwargs) -> pd.DataFrame:
    out = pd.DataFrame(index=x.index, columns=x.columns, dtype=float)
    for col in x.columns:
        out[col] = func(x[col], *args, **kwargs)
    return out
