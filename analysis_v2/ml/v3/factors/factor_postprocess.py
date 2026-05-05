"""因子后处理：去极值、标准化、中性化。

复制自 v2/preprocessing/factor_preprocessor.py 的核心逻辑，
适配 v3 列名标准（trade_date / instrument）。
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy.stats import rankdata

logger = logging.getLogger(__name__)


def winsorize_cross_section(
    df: pd.DataFrame,
    factor_cols: list[str],
    mad_multiplier: float = 5.0,
    date_col: str = "trade_date",
) -> pd.DataFrame:
    """按日截面对因子列执行 robust winsor（median ± mad_multiplier * MAD）。"""
    if not factor_cols:
        return df.copy()

    result = df.copy()
    factor_arr = result[factor_cols].values.astype(float)
    date_codes, _ = pd.factorize(result[date_col], sort=True)

    for d in np.unique(date_codes):
        mask = date_codes == d
        X = factor_arr[mask]
        median = np.nanmedian(X, axis=0)
        abs_dev = np.abs(X - median)
        mad = np.nanmedian(abs_dev, axis=0)
        valid_mad = mad > 0
        if valid_mad.any():
            lower = median - mad_multiplier * mad
            upper = median + mad_multiplier * mad
            X[:, valid_mad] = np.clip(X[:, valid_mad], lower[valid_mad], upper[valid_mad])
        factor_arr[mask] = X

    result[factor_cols] = factor_arr
    return result


def impute_cross_section(
    df: pd.DataFrame,
    factor_cols: list[str],
    date_col: str = "trade_date",
) -> pd.DataFrame:
    """截面中位数填补缺失值。"""
    if not factor_cols:
        return df.copy()

    result = df.copy()
    factor_arr = result[factor_cols].values.astype(float)
    date_codes, _ = pd.factorize(result[date_col], sort=True)

    for d in np.unique(date_codes):
        mask = date_codes == d
        X = factor_arr[mask]
        col_medians = np.nanmedian(X, axis=0)
        nan_mask = np.isnan(X)
        if nan_mask.any():
            rows, cols = np.where(nan_mask)
            valid_fill = ~np.isnan(col_medians[cols])
            rows, cols = rows[valid_fill], cols[valid_fill]
            X[rows, cols] = col_medians[cols]
        factor_arr[mask] = X

    result[factor_cols] = factor_arr
    return result


def rank_standardize(
    df: pd.DataFrame,
    factor_cols: list[str],
    date_col: str = "trade_date",
) -> pd.DataFrame:
    """截面 rank 标准化：rank(x) / (N+1) - 0.5，结果范围约 (-0.5, +0.5)。"""
    if not factor_cols:
        return df.copy()

    result = df.copy()
    factor_arr = df[factor_cols].values.astype(float)
    date_codes, _ = pd.factorize(df[date_col], sort=True)
    rank_arr = np.full_like(factor_arr, np.nan)

    for d in np.unique(date_codes):
        mask = date_codes == d
        X = factor_arr[mask]
        for k in range(X.shape[1]):
            col_vals = X[:, k]
            valid = ~np.isnan(col_vals)
            n_valid = valid.sum()
            if n_valid > 0:
                ranks = rankdata(col_vals[valid], method="average")
                col_rank = np.full(len(col_vals), np.nan)
                col_rank[valid] = ranks / (n_valid + 1) - 0.5
                rank_arr[mask, k] = col_rank

    result[factor_cols] = rank_arr
    return result


def zscore_standardize(
    df: pd.DataFrame,
    factor_cols: list[str],
    date_col: str = "trade_date",
    eps: float = 1e-8,
) -> pd.DataFrame:
    """截面 robust zscore：(x - median) / (MAD + eps)。"""
    if not factor_cols:
        return df.copy()

    result = df.copy()
    factor_arr = df[factor_cols].values.astype(float)
    date_codes, _ = pd.factorize(df[date_col], sort=True)
    zscore_arr = np.full_like(factor_arr, np.nan)

    for d in np.unique(date_codes):
        mask = date_codes == d
        X = factor_arr[mask]
        median = np.nanmedian(X, axis=0)
        mad = np.nanmedian(np.abs(X - median), axis=0)
        zscore_arr[mask] = (X - median) / (mad + eps)

    result[factor_cols] = zscore_arr
    return result


def preprocess_factors(
    df: pd.DataFrame,
    factor_cols: list[str],
    winsor: bool = True,
    impute: bool = True,
    standardize: str = "rank",  # "rank" | "zscore" | "none"
    date_col: str = "trade_date",
) -> pd.DataFrame:
    """一站式因子预处理：去极值 → 填补 → 标准化。

    参数
    ----
    df : pd.DataFrame
        含 trade_date / instrument 及因子列的数据框。
    factor_cols : list[str]
        需要处理的因子列名。
    winsor : bool
        是否执行去极值，默认 True。
    impute : bool
        是否执行缺失值填补，默认 True。
    standardize : str
        标准化方式："rank"（默认）、"zscore"、"none"。
    date_col : str
        日期列名，默认 "trade_date"。

    返回
    ----
    pd.DataFrame
        处理后的数据框（副本）。
    """
    out = df.copy()

    if winsor:
        out = winsorize_cross_section(out, factor_cols, date_col=date_col)
        logger.debug("去极值完成")

    if impute:
        out = impute_cross_section(out, factor_cols, date_col=date_col)
        logger.debug("缺失值填补完成")

    if standardize == "rank":
        out = rank_standardize(out, factor_cols, date_col=date_col)
        logger.debug("rank 标准化完成")
    elif standardize == "zscore":
        out = zscore_standardize(out, factor_cols, date_col=date_col)
        logger.debug("zscore 标准化完成")

    return out
