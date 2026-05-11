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
            X[:, valid_mad] = np.clip(
                X[:, valid_mad], lower[valid_mad], upper[valid_mad]
            )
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


def orthogonalize_factors(
    df: pd.DataFrame,
    factor_cols: list[str],
    n_components: float = 0.95,
    date_col: str = "trade_date",
    instrument_col: str = "instrument",
) -> pd.DataFrame:
    """PCA 正交化，去除因子间共线性。

    参数
    ----
    df : pd.DataFrame
        含 trade_date / instrument 及因子列的数据框。
    factor_cols : list[str]
        需要正交化的因子列名。
    n_components : int | float
        PCA 保留的主成分数：
        - int: 保留前 N 个主成分
        - float (0 < x <= 1): 保留解释方差比例
    date_col : str
        日期列名，默认 "trade_date"。
    instrument_col : str
        股票代码列名，默认 "instrument"。

    返回
    ----
    pd.DataFrame
        添加了 pc_0, pc_1, ... 列的数据框（原始因子被替换）
    """
    from sklearn.decomposition import PCA

    if not factor_cols:
        return df.copy()

    valid_cols = [c for c in factor_cols if c in df.columns]
    if not valid_cols:
        return df.copy()

    result = df.copy()
    date_codes, unique_dates = pd.factorize(result[date_col], sort=True)

    # 存储每个截面的 PCA 结果
    pc_columns = []
    pca_results = []

    for d in np.unique(date_codes):
        mask = date_codes == d
        sub_df = result.loc[mask, valid_cols].fillna(0)

        try:
            if isinstance(n_components, float):
                pca = PCA(n_components=n_components)
            else:
                pca = PCA(n_components=min(n_components, len(valid_cols)))

            X_pca = pca.fit_transform(sub_df.values)

            # 添加列名
            n_pcs = X_pca.shape[1]
            pcs = [f"pc_{i}" for i in range(n_pcs)]
            pc_columns.extend(pcs)

            # 存储结果
            for i, pc in enumerate(pcs):
                result.loc[mask, pc] = X_pca[:, i]

            pca_results.append(
                {
                    "date": unique_dates[d],
                    "n_components": n_pcs,
                    "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
                }
            )

        except Exception as e:
            logger.warning(f"PCA 失败 (date={unique_dates[d]}): {e}")

    # 删除原始因子列，保留 PC 列
    if pc_columns:
        result = result.drop(columns=valid_cols)
        logger.info(
            f"PCA 正交化完成：{len(valid_cols)} → {len(set(pc_columns))} 个主成分"
        )

    return result


def neutralize_cross_section(
    df: pd.DataFrame,
    factor_cols: list[str],
    industry_col: str = "industry",
    size_col: str | None = "circulating_market_cap",
    date_col: str = "trade_date",
) -> pd.DataFrame:
    """截面中性化：行业中性 + 市值中性。

    对每个截面，将因子对行业和市值回归，残差作为中性化后的因子。

    参数
    ----
    df : pd.DataFrame
        含 trade_date / instrument 及因子列的数据框。
    factor_cols : list[str]
        需要中性化的因子列名。
    industry_col : str
        行业列名。
    size_col : str | None
        市值列名，为 None 则不进行市值中性化。
    date_col : str
        日期列名，默认 "trade_date"。

    返回
    ----
    pd.DataFrame
        中性化后的数据框
    """
    from sklearn.linear_model import LinearRegression

    if not factor_cols:
        return df.copy()

    valid_cols = [c for c in factor_cols if c in df.columns]
    if not valid_cols:
        return df.copy()

    result = df.copy()
    date_codes, unique_dates = pd.factorize(result[date_col], sort=True)

    for d in np.unique(date_codes):
        mask = date_codes == d
        sub_df = result.loc[mask].copy()

        # 准备控制变量
        has_controls = False
        if industry_col in sub_df.columns:
            # 行业 dummy 变量
            industry_dummies = pd.get_dummies(
                sub_df[industry_col], prefix="ind", drop_first=True
            )
            has_controls = True

        if size_col and size_col in sub_df.columns:
            # 市值取 log
            size_series = np.log(sub_df[size_col].fillna(sub_df[size_col].median()) + 1)
            has_controls = True

        if not has_controls:
            continue

        # 构建控制矩阵
        control_matrix = []
        if industry_col in sub_df.columns:
            control_matrix.append(industry_dummies.values)
        if size_col and size_col in sub_df.columns:
            control_matrix.append(size_series.values.reshape(-1, 1))

        if control_matrix:
            controls = np.hstack(control_matrix)
        else:
            continue

        # 对每个因子回归
        for col in valid_cols:
            y = sub_df[col].fillna(0).values
            try:
                lr = LinearRegression(fit_intercept=True)
                lr.fit(controls, y)
                residuals = y - lr.predict(controls)
                result.loc[mask, col] = residuals
            except Exception as e:
                logger.warning(f"中性化失败 ({col}, date={unique_dates[d]}): {e}")

    return result


def preprocess_with_pca(
    df: pd.DataFrame,
    factor_cols: list[str],
    n_components: float = 0.95,
    date_col: str = "trade_date",
    instrument_col: str = "instrument",
) -> pd.DataFrame:
    """完整预处理 + PCA 正交化。

    流程：winsorize → impute → standardize → PCA

    参数
    ----
    df : pd.DataFrame
        含 trade_date / instrument 及因子列的数据框。
    factor_cols : list[str]
        需要处理的因子列名。
    n_components : int | float
        PCA 保留的主成分数。
    date_col : str
        日期列名，默认 "trade_date"。
    instrument_col : str
        股票代码列名，默认 "instrument"。

    返回
    ----
    pd.DataFrame
        PCA 后的数据框
    """
    # 先预处理
    out = preprocess_factors(
        df, factor_cols, winsor=True, impute=True, standardize="rank"
    )

    # 再正交化
    out = orthogonalize_factors(
        out, factor_cols, n_components, date_col, instrument_col
    )

    return out
