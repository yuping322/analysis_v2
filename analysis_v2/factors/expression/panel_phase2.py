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


def panel_apply_per_column(func, x: pd.DataFrame, *args, **kwargs) -> pd.DataFrame:
    out = pd.DataFrame(index=x.index, columns=x.columns, dtype=float)
    for col in x.columns:
        out[col] = func(x[col], *args, **kwargs)
    return out
