"""横截面变换——公开 API

纯函数，输入/输出 pd.Series（symbol index），专供脚本直接从 analysis_v2.factors import。

用法:
    from analysis_v2.factors import rank, zscore, winsorize, neutralize

    ranked = rank(factor_series)
    zscored = zscore(factor_series)
    clipped = winsorize(factor_series, limits=(0.01, 0.01))
    resid = neutralize(factor_series, [mcap_series, industry_series])
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

_EPS = 1e-10


def rank(series: pd.Series) -> pd.Series:
    """截面百分位排名，1=最大。NaN 保留。"""
    arr = series.to_numpy(dtype=float, na_value=np.nan)
    mask = ~np.isnan(arr)
    n_valid = float(mask.sum())
    if n_valid == 0:
        return pd.Series(np.nan, index=series.index, name=series.name)
    result = 1.0 - stats.rankdata(arr, nan_policy="omit") / n_valid
    return pd.Series(result, index=series.index, name=series.name)


def zscore(series: pd.Series) -> pd.Series:
    """截面 z-score 标准化。NaN 保留。"""
    arr = series.to_numpy(dtype=float, na_value=np.nan)
    mask = np.isfinite(arr)
    if mask.sum() < 5:
        return pd.Series(np.nan, index=series.index, name=series.name)
    mean = np.mean(arr[mask])
    std = np.std(arr[mask])
    if std < _EPS:
        return pd.Series(np.zeros(len(arr)), index=series.index, name=series.name)
    result = (arr - mean) / std
    return pd.Series(result, index=series.index, name=series.name)


def winsorize(
    series: pd.Series, limits: tuple[float, float] = (0.01, 0.01)
) -> pd.Series:
    """截面 winsorize（极值缩尾）。NaN 保留。"""
    arr = series.to_numpy(dtype=float, na_value=np.nan)
    mask = np.isfinite(arr)
    if mask.sum() == 0:
        return pd.Series(np.nan, index=series.index, name=series.name)
    lo, hi = np.quantile(arr[mask], [limits[0], 1.0 - limits[1]])
    result = np.clip(arr, lo, hi)
    return pd.Series(result, index=series.index, name=series.name)


def rank_pct(panel: pd.DataFrame) -> pd.DataFrame:
    """截面百分位排名 (宽表: index=date, columns=symbol)."""
    return panel.rank(axis=1, pct=True)


def rank_standardize_with_fill(
    panel: pd.DataFrame, fill_value: float = 0.5
) -> pd.DataFrame:
    """截面百分位排名 + NaN 填充指定值."""
    return panel.rank(axis=1, pct=True).fillna(fill_value)


def zscore_cross_section(panel: pd.DataFrame, eps: float = 1e-10) -> pd.DataFrame:
    """截面 z-score 标准化 (宽表: index=date, columns=symbol)."""
    mu = panel.mean(axis=1)
    sigma = panel.std(axis=1)
    return panel.sub(mu, axis=0).div(sigma.add(eps), axis=0)


def neutralize(
    series: pd.Series,
    factors: list[pd.Series],
) -> pd.Series:
    """OLS 回归残差：剔除 factor 影响后的 orthogonal 信号。

    series:     目标因子
    factors:    待剔除的因子列表（市值、行业等），至少一个
    """
    y = series.to_numpy(dtype=float, na_value=np.nan)
    x_arr = np.column_stack([f.to_numpy(dtype=float, na_value=np.nan) for f in factors])

    mask = np.isfinite(y) & np.all(np.isfinite(x_arr), axis=1)
    if mask.sum() < 10:
        return pd.Series(np.nan, index=series.index, name=series.name)

    model = LinearRegression().fit(x_arr[mask], y[mask])
    residual = np.full_like(y, np.nan)
    residual[mask] = y[mask] - model.predict(x_arr[mask])
    return pd.Series(residual, index=series.index, name=series.name)
