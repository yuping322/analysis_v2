"""Phase 2+ QuantGPT / WQ 风格扩展算子（单票 Series 实现）。"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .functions import (
    _ensure_series,
    _to_scalar,
    rank,
    ts_mean,
    ts_std,
    zscore,
)


def _roll_window(window: int) -> int:
    return max(1, int(_to_scalar(window)))


def ts_skewness(series: pd.Series, window: int) -> pd.Series:
    window = _roll_window(window)
    return (
        _ensure_series(series).rolling(window, min_periods=max(2, window // 2)).skew()
    )


def ts_kurtosis(series: pd.Series, window: int) -> pd.Series:
    window = _roll_window(window)
    return (
        _ensure_series(series).rolling(window, min_periods=max(4, window // 2)).kurt()
    )


def ts_ir(series: pd.Series, window: int) -> pd.Series:
    window = _roll_window(window)
    m = ts_mean(series, window)
    s = ts_std(series, window)
    return m / (s + 1e-10)


def ts_backfill(series: pd.Series, window: int) -> pd.Series:
    """窗口内用最近有效观测向前填充当前值。"""
    window = _roll_window(window)
    series = _ensure_series(series)

    def _bf(arr: np.ndarray) -> float:
        valid = arr[~np.isnan(arr)]
        return float(valid[-1]) if len(valid) else np.nan

    return series.rolling(window, min_periods=1).apply(_bf, raw=True)


def _fit_ols_1d(y: np.ndarray, x: np.ndarray, rettype: int) -> float:
    mask = np.isfinite(y) & np.isfinite(x)
    if mask.sum() < 2:
        return np.nan
    xv, yv = x[mask], y[mask]
    if np.std(xv) < 1e-12 or np.std(yv) < 1e-12:
        return np.nan
    try:
        slope, intercept = np.polyfit(xv, yv, 1)
    except np.linalg.LinAlgError:
        return np.nan
    y_hat = slope * xv + intercept
    resid = yv - y_hat
    if rettype == 0:
        return float(resid[-1])
    if rettype == 1:
        return float(slope)
    if rettype == 2:
        return float(intercept)
    if rettype == 3:
        ss_res = float(np.sum(resid**2))
        ss_tot = float(np.sum((yv - yv.mean()) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else np.nan
    return float(resid[-1])


def ts_regression(
    y: pd.Series,
    x: pd.Series,
    window: int,
    lag: int = 0,
    rettype: int = 0,
) -> pd.Series:
    """滚动 OLS：rettype 0=残差 1=斜率 2=截距 3=R²。"""
    window = _roll_window(window)
    lag = int(_to_scalar(lag))
    rettype = int(_to_scalar(rettype))
    y = _ensure_series(y)
    x = _ensure_series(x)
    if lag:
        x = x.shift(lag)
    y_vals = y.to_numpy(dtype=float)
    x_vals = x.to_numpy(dtype=float)
    out = np.full(len(y_vals), np.nan)
    for i in range(len(y_vals)):
        start = max(0, i - window + 1)
        yi = y_vals[start : i + 1]
        xi = x_vals[start : i + 1]
        if len(yi) < 2 or np.all(np.isnan(xi)):
            continue
        out[i] = _fit_ols_1d(yi, xi, rettype)
    return pd.Series(out, index=y.index)


def normalize(series: pd.Series) -> pd.Series:
    """L1 归一化：x / sum(|x|)（单票序列）。"""
    series = _ensure_series(series)
    denom = series.abs().sum()
    return series / (denom + 1e-10)


def quantile(series: pd.Series, q: float, window: int | None = None) -> pd.Series:
    """滚动分位数；window 缺省时为全样本分位阈值序列。"""
    series = _ensure_series(series)
    q = float(_to_scalar(q))
    if window is None:
        thr = series.quantile(q)
        return pd.Series(thr, index=series.index)
    window = _roll_window(window)
    return series.rolling(window, min_periods=1).quantile(q)


def pasteurize(
    series: pd.Series, lower_q: float = 0.01, upper_q: float = 0.99
) -> pd.Series:
    """按分位数截断极端值。"""
    series = _ensure_series(series)
    lo = series.quantile(float(_to_scalar(lower_q)))
    hi = series.quantile(float(_to_scalar(upper_q)))
    return series.clip(lower=lo, upper=hi)


def bucket(series: pd.Series, n_buckets: int = 5) -> pd.Series:
    """分桶编号 0..n-1（qcut）。"""
    series = _ensure_series(series)
    n_buckets = int(_to_scalar(n_buckets))
    ranked = series.rank(method="first")
    return (ranked * n_buckets / (len(series) + 1)).astype(int).clip(0, n_buckets - 1)


def days_from_last_change(series: pd.Series) -> pd.Series:
    """距上次取值变化的天数。"""
    series = _ensure_series(series)
    changed = series != series.shift(1)
    out = np.zeros(len(series), dtype=float)
    last = 0
    for i in range(len(series)):
        if i == 0 or changed.iloc[i]:
            last = 0
        else:
            last += 1
        out[i] = last
    return pd.Series(out, index=series.index)


def last_diff_value(series: pd.Series, window: int) -> pd.Series:
    """窗口内最近一次与当前值不同的历史值。"""
    window = _roll_window(window)
    series = _ensure_series(series)

    def _ldv(arr: np.ndarray) -> float:
        if len(arr) < 2:
            return np.nan
        cur = arr[-1]
        for v in arr[-2::-1]:
            if np.isfinite(v) and v != cur:
                return float(v)
        return np.nan

    return series.rolling(window, min_periods=1).apply(_ldv, raw=True)


def humpdecay(series: pd.Series, hump: float = 0.01) -> pd.Series:
    """限制日变化幅度（简化 hump）。"""
    series = _ensure_series(series)
    hump = float(_to_scalar(hump))
    diff = series.diff().fillna(0.0).clip(-hump, hump)
    return diff.cumsum() + series.iloc[0]


def vector_neut(y: pd.Series, x: pd.Series) -> pd.Series:
    """向量中性化：y - proj_x(y)（全样本）。"""
    y, x = _ensure_series(y), _ensure_series(x)
    mask = y.notna() & x.notna()
    if mask.sum() < 2:
        return pd.Series(np.nan, index=y.index)
    xv = x[mask].to_numpy(dtype=float)
    yv = y[mask].to_numpy(dtype=float)
    denom = float(np.dot(xv, xv))
    if denom < 1e-12:
        return y - y.mean()
    beta = float(np.dot(yv, xv) / denom)
    return y - beta * x


def group_neutralize(series: pd.Series, group: pd.Series) -> pd.Series:
    """组内去均值；单票时 group 为分组标签序列。"""
    series = _ensure_series(series)
    group = _ensure_series(group)
    return series - series.groupby(group).transform("mean")


def indneutralize(series: pd.Series, industry: pd.Series) -> pd.Series:
    return group_neutralize(series, industry)


def group_mean(series: pd.Series, group: pd.Series) -> pd.Series:
    series = _ensure_series(series)
    group = _ensure_series(group)
    return series.groupby(group).transform("mean")


def group_vector_neut(y: pd.Series, x: pd.Series, group: pd.Series) -> pd.Series:
    """组内向量中性化：先 vector_neut 再组内去均值。"""
    return group_neutralize(vector_neut(y, x), group)


def vec_avg(*series_args: pd.Series) -> pd.Series:
    frames = [_ensure_series(s) for s in series_args]
    return pd.concat(frames, axis=1).mean(axis=1)


def vec_sum(*series_args: pd.Series) -> pd.Series:
    frames = [_ensure_series(s) for s in series_args]
    return pd.concat(frames, axis=1).sum(axis=1)


def vec_min(*series_args: pd.Series) -> pd.Series:
    frames = [_ensure_series(s) for s in series_args]
    return pd.concat(frames, axis=1).min(axis=1)


def vec_max(*series_args: pd.Series) -> pd.Series:
    frames = [_ensure_series(s) for s in series_args]
    return pd.concat(frames, axis=1).max(axis=1)


def group_rank_cs(series: pd.Series, group: Any = None) -> pd.Series:
    """带分组标签的 rank；无 group 时等同 rank。"""
    series = _ensure_series(series)
    if group is None:
        return rank(series)
    group = _ensure_series(group)
    return series.groupby(group).rank(pct=True)


def group_zscore_cs(series: pd.Series, group: Any = None) -> pd.Series:
    series = _ensure_series(series)
    if group is None:
        return zscore(series)
    group = _ensure_series(group)
    return series.groupby(group).transform(lambda s: (s - s.mean()) / (s.std() + 1e-10))


PHASE2_FUNCS: dict[str, Any] = {
    "ts_skewness": ts_skewness,
    "TS_SKEWNESS": ts_skewness,
    "ts_kurtosis": ts_kurtosis,
    "TS_KURTOSIS": ts_kurtosis,
    "ts_ir": ts_ir,
    "TS_IR": ts_ir,
    "ts_backfill": ts_backfill,
    "TS_BACKFILL": ts_backfill,
    "ts_regression": ts_regression,
    "TS_REGRESSION": ts_regression,
    "normalize": normalize,
    "NORMALIZE": normalize,
    "quantile": quantile,
    "QUANTILE": quantile,
    "pasteurize": pasteurize,
    "PASTEURIZE": pasteurize,
    "bucket": bucket,
    "BUCKET": bucket,
    "days_from_last_change": days_from_last_change,
    "DAYS_FROM_LAST_CHANGE": days_from_last_change,
    "last_diff_value": last_diff_value,
    "LAST_DIFF_VALUE": last_diff_value,
    "humpdecay": humpdecay,
    "HUMPDECAY": humpdecay,
    "vector_neut": vector_neut,
    "VECTOR_NEUT": vector_neut,
    "group_neutralize": group_neutralize,
    "GROUP_NEUTRALIZE": group_neutralize,
    "group_mean": group_mean,
    "GROUP_MEAN": group_mean,
    "group_vector_neut": group_vector_neut,
    "GROUP_VECTOR_NEUT": group_vector_neut,
    "indneutralize": indneutralize,
    "INDNEUTRALIZE": indneutralize,
    "vec_avg": vec_avg,
    "VEC_AVG": vec_avg,
    "vec_sum": vec_sum,
    "VEC_SUM": vec_sum,
    "vec_min": vec_min,
    "VEC_MIN": vec_min,
    "vec_max": vec_max,
    "VEC_MAX": vec_max,
}
