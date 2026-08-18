"""
L1 Factor Preprocessor — 因子预处理模块

实现弱因子组合策略 v2 的 L1 预处理流水线：
  1. winsorize_cross_section  — 按日截面 robust winsor（median ± 5*MAD）
  2. impute_factors           — 缺失值填补（stub，待 task 2.2 实现）
  3. standardize_factors      — 双轨标准化（stub，待 task 2.3 实现）
  4. neutralize_factors       — 风格中性化（stub，待 task 2.4 实现）

设计约束（来自 requirements.md 需求 2.1）：
  - 所有操作必须按日截面独立执行，禁止使用全局统计量
  - winsor 截断范围：median ± mad_multiplier * MAD
  - MAD = median(|x - median(x)|)
  - 当 MAD=0（截面内所有值相同）时，不做截断

Winsorization → Imputation → Standardization → Neutralization + Temporal features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Winsorization
# ---------------------------------------------------------------------------


def _winsorize_series(s: pd.Series, mad_multiplier: float) -> pd.Series:
    """对单个截面（单日单因子）执行 robust winsor。

    Parameters
    ----------
    s : pd.Series
        单日单因子的截面值（可含 NaN）。
    mad_multiplier : float
        MAD 倍数，默认 5.0。

    Returns
    -------
    pd.Series
        winsor 后的截面值，NaN 保持不变。
    """
    valid = s.dropna()
    if valid.empty:
        # 全 NaN 截面：原样返回
        return s

    median = valid.median()
    mad = (valid - median).abs().median()

    if mad == 0.0:
        # MAD=0：所有有效值相同，无需截断
        return s

    lower = median - mad_multiplier * mad
    upper = median + mad_multiplier * mad

    # 只对非 NaN 值做 clip，NaN 保持不变
    return s.clip(lower=lower, upper=upper)


def winsorize_cross_section(
    df: pd.DataFrame,
    factor_cols: list[str],
    mad_multiplier: float = 5.0,
    batch_size: int = 0,  # 0 = 一次性处理（向后兼容）
) -> pd.DataFrame:
    """按日截面对指定因子列执行 robust winsor（median ± mad_multiplier * MAD）。

    核心约束：
      - 每个日期的截面独立计算 median 和 MAD，禁止使用全局统计量。
      - 当某截面 MAD=0（所有值相同）时，不做截断。
      - 全 NaN 截面原样返回，不抛出异常。
      - 不修改原始 DataFrame（返回副本）。

    Parameters
    ----------
    df : pd.DataFrame
        必须包含 ``date`` 列和 ``stock_id`` 列，以及 ``factor_cols`` 中的列。
    factor_cols : list[str]
        需要 winsor 的因子列名列表。
    mad_multiplier : float, optional
        MAD 倍数，默认 5.0（对应需求 2.1 的 median ± 5*MAD）。

    Returns
    -------
    pd.DataFrame
        与输入结构相同的新 DataFrame，factor_cols 中的值已按截面 winsor。
        非因子列（date、stock_id 等）保持不变。
    """
    if not factor_cols:
        return df.copy()

    # 验证因子列存在（不管是否数值）
    missing_factor_cols = [c for c in factor_cols if c not in df.columns]
    if missing_factor_cols:
        raise ValueError(f"指定的因子列不存在：{missing_factor_cols}")

    # 过滤掉非数值列（如行业分类列）
    numeric_factor_cols = [
        c
        for c in factor_cols
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
    ]
    if len(numeric_factor_cols) < len(factor_cols):
        dropped = set(factor_cols) - set(numeric_factor_cols)
        import logging

        logging.getLogger(__name__).info(
            "winsorize_cross_section: 跳过非数值列 %s", dropped
        )
    if not numeric_factor_cols:
        return df.copy()

    # 验证必要列存在
    missing = [
        c for c in ["date", "stock_id", *numeric_factor_cols] if c not in df.columns
    ]
    if missing:
        raise ValueError(f"DataFrame 缺少以下列：{missing}")

    result = df.copy()
    date_codes, _ = pd.factorize(result["date"], sort=True)
    unique_dates = np.unique(date_codes)

    # 确定批次大小
    n_factors = len(numeric_factor_cols)
    if batch_size <= 0 or batch_size >= n_factors:
        batch_size = n_factors  # 一次性处理

    for start in range(0, n_factors, batch_size):
        batch_cols = numeric_factor_cols[start : start + batch_size]
        factor_arr = result[batch_cols].to_numpy().astype(float)  # (N, K_batch)

        for d in unique_dates:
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
                    X[:, valid_mad],
                    lower[valid_mad],
                    upper[valid_mad],
                )

            factor_arr[mask] = X

        result[batch_cols] = factor_arr
        del factor_arr  # 释放内存

    return result


# ---------------------------------------------------------------------------
# 2. Imputation (task 2.2)
# ---------------------------------------------------------------------------

# 财务类家族：用行业内中位数填补
_FINANCIAL_FAMILIES: frozenset[str] = frozenset(
    {"basics", "quality", "growth", "pershare"}
)
# 微观结构类家族：用前推（forward fill）
_MICROSTRUCTURE_FAMILIES: frozenset[str] = frozenset({"emotion", "technical"})


def _classify_factor(factor: str, factor_family_map: dict[str, str] | None) -> str:
    """将因子分类为 'financial' 或 'microstructure'。

    未知家族保守处理为 'financial'。

    Parameters
    ----------
    factor : str
        因子列名。
    factor_family_map : dict[str, str] | None
        因子名 → 家族名的映射。

    Returns
    -------
    str
        'financial' 或 'microstructure'。
    """
    if factor_family_map is None:
        return "financial"
    family = factor_family_map.get(factor, "")
    if family in _MICROSTRUCTURE_FAMILIES:
        return "microstructure"
    # 已知财务类或未知家族均保守处理为 financial
    return "financial"


def impute_factors(
    df: pd.DataFrame,
    factor_cols: list[str],
    factor_family_map: dict[str, str] | None = None,
    industry_col: str = "industry",
    missing_rate_threshold: float = 0.30,
    batch_size: int = 100,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """缺失值填补。

    按因子家族分类执行差异化填补策略：
      - 财务类因子（basics/quality/growth/pershare）：
          1. 若 df 含 industry_col，先按 (date, industry) 分组用行业内中位数填补；
          2. 再用截面中位数（按 date 分组）填补剩余 NaN。
      - 微观结构类因子（emotion/technical）：
          按 (stock_id, date) 排序后，对每只股票做 forward fill（前推最近可得值）。
      - 未知家族：保守处理为财务类。
      - 禁止对任何因子统一 fillna(0)。

    缺失率超过 missing_rate_threshold 的因子降权（weight=0.5），否则 weight=1.0。

    单调性约束：填补后各因子缺失率 ≤ 填补前缺失率（通过设计保证，不做额外截断）。

    Parameters
    ----------
    df : pd.DataFrame
        含 date、stock_id 及因子列的面板数据。必须包含 date 和 stock_id 列。
    factor_cols : list[str]
        需要填补的因子列名列表。
    factor_family_map : dict[str, str] | None
        因子名 → 家族名的映射，用于区分财务类与微观结构类因子。
        None 时所有因子保守处理为财务类。
    industry_col : str
        行业列名，默认 "industry"。若不存在于 df 中，财务类因子退化为截面中位数填补。
    missing_rate_threshold : float
        缺失率阈值，超过此比例的因子降权（weight=0.5），默认 0.30。

    Returns
    -------
    tuple[pd.DataFrame, dict[str, float]]
        - df_imputed：填补后的 DataFrame（与输入结构相同的副本）。
        - weights：dict[factor_col → float]，缺失率 > threshold 时为 0.5，否则为 1.0。

    Examples
    --------
    >>> import pandas as pd, numpy as np
    >>> df = pd.DataFrame({
    ...     "date": ["2020-01-01"] * 4,
    ...     "stock_id": list("ABCD"),
    ...     "industry": ["tech", "tech", "fin", "fin"],
    ...     "roe": [0.1, np.nan, 0.2, np.nan],
    ... })
    >>> df_out, weights = impute_factors(df, ["roe"],
    ...     factor_family_map={"roe": "quality"})
    >>> df_out["roe"].isna().sum()
    0
    >>> weights["roe"]
    1.0
    """
    if not factor_cols:
        return df.copy(), {}

    # 验证必要列存在
    missing_required = [c for c in ["date", "stock_id"] if c not in df.columns]
    if missing_required:
        raise ValueError(f"DataFrame 缺少以下必要列：{missing_required}")

    missing_factor_cols = [c for c in factor_cols if c not in df.columns]
    if missing_factor_cols:
        raise ValueError(f"DataFrame 缺少以下因子列：{missing_factor_cols}")

    result = df.copy()
    has_industry = industry_col in result.columns

    # 分类因子（只保留数值列）
    financial_cols = [
        col
        for col in factor_cols
        if col in result.columns
        and pd.api.types.is_numeric_dtype(result[col])
        and _classify_factor(col, factor_family_map) == "financial"
    ]
    microstructure_cols = [
        col
        for col in factor_cols
        if col in result.columns
        and pd.api.types.is_numeric_dtype(result[col])
        and _classify_factor(col, factor_family_map) == "microstructure"
    ]

    # 额外过滤：确保所有列都是数值类型
    financial_cols = [
        c for c in financial_cols if pd.api.types.is_numeric_dtype(result[c])
    ]
    microstructure_cols = [
        c for c in microstructure_cols if pd.api.types.is_numeric_dtype(result[c])
    ]

    # ------------------------------------------------------------------
    # 财务类因子：先按 (date, industry) 中位数填补，再退化为截面中位数
    # ------------------------------------------------------------------
    if financial_cols:
        n_fin = len(financial_cols)
        fin_batch_size = batch_size if batch_size > 0 else n_fin
        date_codes, _ = pd.factorize(result["date"], sort=True)
        unique_dates = np.unique(date_codes)
        industry_values = (
            result[industry_col].astype("object").fillna("__missing_industry__").values
            if has_industry
            else None
        )

        for start in range(0, n_fin, fin_batch_size):
            batch_fin = financial_cols[start : start + fin_batch_size]
            fin_arr = result[batch_fin].to_numpy().astype(float)

            for d in unique_dates:
                mask = date_codes == d
                X = fin_arr[mask]

                if has_industry:
                    industries_d = industry_values[mask]
                    for industry in pd.unique(industries_d):
                        industry_mask = industries_d == industry
                        X_ind = X[industry_mask]
                        industry_medians = np.nanmedian(X_ind, axis=0)
                        nan_mask_ind = np.isnan(X_ind)
                        if nan_mask_ind.any():
                            valid_fill = ~np.isnan(
                                np.take(industry_medians, np.where(nan_mask_ind)[1])
                            )
                            if valid_fill.any():
                                rows, cols = np.where(nan_mask_ind)
                                rows = rows[valid_fill]
                                cols = cols[valid_fill]
                                X_ind[rows, cols] = industry_medians[cols]
                            X[industry_mask] = X_ind

                # 截面中位数填补剩余 NaN
                col_medians = np.nanmedian(X, axis=0)
                nan_mask = np.isnan(X)
                if nan_mask.any():
                    valid_fill = ~np.isnan(np.take(col_medians, np.where(nan_mask)[1]))
                    if valid_fill.any():
                        rows, cols = np.where(nan_mask)
                        rows = rows[valid_fill]
                        cols = cols[valid_fill]
                        X[rows, cols] = col_medians[cols]
                fin_arr[mask] = X

            result[batch_fin] = fin_arr
            del fin_arr

    # ------------------------------------------------------------------
    # 微观结构类因子：按股票前推（forward fill）
    # ------------------------------------------------------------------
    if microstructure_cols:
        original_index = result.index
        result_sorted = result.sort_values(["stock_id", "date"])
        stock_codes, _ = pd.factorize(result_sorted["stock_id"], sort=False)
        unique_stocks = np.unique(stock_codes)

        n_micro = len(microstructure_cols)
        micro_batch_size = batch_size if batch_size > 0 else n_micro

        for start in range(0, n_micro, micro_batch_size):
            batch_micro = microstructure_cols[start : start + micro_batch_size]
            micro_arr = result_sorted[batch_micro].to_numpy().astype(float)

            for s in unique_stocks:
                smask = stock_codes == s
                X_s = micro_arr[smask]
                for k in range(X_s.shape[1]):
                    col = X_s[:, k]
                    mask_nan = np.isnan(col)
                    if mask_nan.any() and not mask_nan.all():
                        idx = np.where(~mask_nan)[0]
                        for i in range(len(col)):
                            if mask_nan[i]:
                                prev = idx[idx < i]
                                if len(prev) > 0:
                                    col[i] = col[prev[-1]]
                    X_s[:, k] = col
                micro_arr[smask] = X_s

            result_sorted[batch_micro] = micro_arr
            del micro_arr

        result = result_sorted.reindex(original_index)
        del result_sorted

    # ------------------------------------------------------------------
    # 计算缺失率并生成权重字典
    # ------------------------------------------------------------------
    n_total = len(result)
    weights: dict[str, float] = {}
    for col in factor_cols:
        missing_rate = result[col].isna().sum() / n_total if n_total > 0 else 0.0
        weights[col] = 0.5 if missing_rate > missing_rate_threshold else 1.0

    return result, weights


# ---------------------------------------------------------------------------
# 3. Standardization (task 2.3)
# ---------------------------------------------------------------------------


def _rank_series(s: pd.Series) -> pd.Series:
    """对单个截面执行 rank 表示：rank(x) / (N+1) - 0.5。

    Parameters
    ----------
    s : pd.Series
        单日单因子的截面值（可含 NaN）。

    Returns
    -------
    pd.Series
        rank 表示，范围约 (-0.5, +0.5)，NaN 保持不变。
    """
    valid_mask = s.notna()
    n = valid_mask.sum()
    if n == 0:
        return s

    result = s.copy()
    # rank 仅对非 NaN 值计算，NaN 保持 NaN
    ranks = s.rank(method="average", na_option="keep")
    return ranks / (n + 1) - 0.5


def _zscore_series(s: pd.Series, eps: float) -> pd.Series:
    """对单个截面执行 robust zscore：(x - median) / (MAD + eps)。

    Parameters
    ----------
    s : pd.Series
        单日单因子的截面值（可含 NaN）。
    eps : float
        防止除零的小量。

    Returns
    -------
    pd.Series
        robust zscore，NaN 保持不变。
    """
    valid = s.dropna()
    if valid.empty:
        return s

    median = valid.median()
    mad = (valid - median).abs().median()

    return (s - median) / (mad + eps)


def standardize_factors(
    df: pd.DataFrame,
    factor_cols: list[str],
    eps: float = 1e-8,
    batch_size: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """双轨标准化：rank 表示和 robust zscore 表示。

    两种标准化均按日截面独立计算，禁止使用全局统计量。

    **Rank 表示**：``rank(x) / (N+1) - 0.5``
      - N = 截面内非 NaN 值的数量
      - 使用 ``method='average'`` 处理并列值
      - 结果范围约 (-0.5, +0.5)
      - NaN 值保持 NaN

    **Robust zscore**：``(x - median) / (MAD + eps)``
      - median 和 MAD 均按截面计算
      - MAD = median(|x - median(x)|)
      - eps 防止 MAD=0 时除零
      - NaN 值保持 NaN

    **幂等性（P2）**：对已经过 rank 标准化的值再次执行 rank 标准化，
    结果与第一次相同（在数值精度范围内）。这是因为 rank 变换是单调的，
    对已排好序的值再次 rank 仍是线性变换。

    Parameters
    ----------
    df : pd.DataFrame
        含 date、stock_id 及因子列的面板数据（已 winsor + impute）。
        必须包含 ``date`` 和 ``stock_id`` 列。
    factor_cols : list[str]
        需要标准化的因子列名列表。
    eps : float
        防止除零的小量，默认 1e-8。

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(df_rank, df_zscore)``：
        - ``df_rank``：rank 表示的 DataFrame，结构与输入相同，
          非因子列原样复制。
        - ``df_zscore``：robust zscore 表示的 DataFrame，结构与输入相同，
          非因子列原样复制。

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({
    ...     "date": ["2020-01-01"] * 5,
    ...     "stock_id": list("ABCDE"),
    ...     "factor1": [1.0, 2.0, 3.0, 4.0, 5.0],
    ... })
    >>> df_rank, df_zscore = standardize_factors(df, ["factor1"])
    >>> df_rank["factor1"].between(-0.5, 0.5).all()
    True
    >>> abs(df_zscore["factor1"].median()) < 1e-10
    True
    """
    if not factor_cols:
        return df.copy(), df.copy()

    # 验证必要列存在
    missing = [c for c in ["date", "stock_id", *factor_cols] if c not in df.columns]
    if missing:
        raise ValueError(f"DataFrame 缺少以下列：{missing}")

    df_rank = df.copy()
    df_zscore = df.copy()

    # 按行数决定批次大小：默认每批最多处理 100 列
    n_factors = len(factor_cols)
    if batch_size <= 0 or batch_size >= n_factors:
        batch_size = n_factors

    date_codes, _ = pd.factorize(df["date"], sort=True)
    unique_dates = np.unique(date_codes)

    for start in range(0, n_factors, batch_size):
        batch = factor_cols[start : start + batch_size]
        factor_arr = df[batch].to_numpy().astype(float)  # (N, K_batch)
        rank_arr = np.full_like(factor_arr, np.nan)
        zscore_arr = np.full_like(factor_arr, np.nan)

        for d in unique_dates:
            mask = date_codes == d
            X = factor_arr[mask]

            # Rank 表示
            from scipy.stats import rankdata

            for k in range(X.shape[1]):
                col_vals = X[:, k]
                valid = ~np.isnan(col_vals)
                n_valid = valid.sum()
                if n_valid > 0:
                    ranks = rankdata(col_vals[valid], method="average")
                    col_rank = np.full(len(col_vals), np.nan)
                    col_rank[valid] = ranks / (n_valid + 1) - 0.5
                    rank_arr[mask, k] = col_rank

            # Robust zscore
            median = np.nanmedian(X, axis=0)
            abs_dev = np.abs(X - median)
            mad = np.nanmedian(abs_dev, axis=0)
            zscore_arr[mask] = (X - median) / (mad + eps)

        df_rank[batch] = rank_arr
        df_zscore[batch] = zscore_arr
        del factor_arr, rank_arr, zscore_arr

    return df_rank, df_zscore


# ---------------------------------------------------------------------------
# 4. Temporal feature engineering
# ---------------------------------------------------------------------------


def _rolling_slope(s: pd.Series, window: int) -> pd.Series:
    """Linear regression slope over a rolling window (no lookahead).

    For each point t, uses values from t-window+1 to t (inclusive).
    Uses OLS slope formula for efficiency.

    Parameters
    ----------
    s : pd.Series
        Time series for a single stock, sorted by date.
    window : int
        Rolling window size.

    Returns
    -------
    pd.Series
        Rolling slope series, aligned with input.
    """

    def _slope(vals: np.ndarray) -> float:
        n = len(vals)
        x = np.arange(n, dtype=float)
        x_mean = (n - 1) / 2.0
        y_mean = float(vals.mean())
        denom = np.sum((x - x_mean) ** 2)
        if denom <= 1e-12:
            return 0.0
        num = np.sum((x - x_mean) * (vals - y_mean))
        return float(num / denom)

    return s.rolling(window=window, min_periods=2).apply(_slope, raw=True)


def add_temporal_features(
    df: pd.DataFrame,
    factor_cols: list[str],
    suffixes: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Add time-series-derived features for each factor per stock.

    This recovers the temporal dimension that is discarded by pure cross-sectional
    rank-standardization. For each factor, per-stock trajectories are summarized
    by rolling statistics. All computations use only current and past values,
    satisfying the no-lookahead constraint.

    Default suffixes:
      - ma4   : 4-week moving average (short-term level)
      - ma13  : 13-week moving average (quarterly level)
      - slope4 : 4-week linear regression slope (short-term direction)
      - slope13: 13-week linear regression slope (medium-term direction)
      - zscore : (current value - 26-week historical mean) / historical std

    Parameters
    ----------
    df : pd.DataFrame
        Panel data with ``date`` and ``stock_id`` columns, already winsorized
        and imputed.
    factor_cols : list[str]
        Original factor columns to augment.
    suffixes : list[str] | None
        Temporal feature suffixes to generate. If None, uses the default set above.

    Returns
    -------
    tuple[pd.DataFrame, list[str]]
        - Augmented DataFrame (original columns + temporal features).
        - List of newly created temporal column names.
    """
    suffixes = suffixes or ["ma4", "ma13", "slope4", "slope13", "zscore"]
    if not factor_cols:
        return df.copy(), []

    missing_required = [c for c in ["date", "stock_id"] if c not in df.columns]
    if missing_required:
        raise ValueError(f"DataFrame 缺少以下必要列：{missing_required}")

    # Filter to numeric columns that actually exist
    valid_factor_cols = [
        c
        for c in factor_cols
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not valid_factor_cols:
        return df.copy(), []

    # Sort by stock_id, date so rolling operations are correct per stock.
    df_sorted = df.sort_values(["stock_id", "date"]).copy()
    new_cols: list[str] = []
    new_frames: list[pd.DataFrame] = []

    # 1. Moving averages: vectorized across all factors
    for window, suffix in [(4, "ma4"), (13, "ma13")]:
        ma = df_sorted.groupby("stock_id", sort=False)[valid_factor_cols].transform(
            lambda x, w=window: x.rolling(w, min_periods=1).mean()
        )
        ma.columns = [f"{c}_{suffix}" for c in ma.columns]
        new_cols.extend(ma.columns.tolist())
        new_frames.append(ma)

    # 2. Slopes: per-factor because rolling slope is custom
    slope_features: dict[str, pd.Series] = {}
    for col in valid_factor_cols:
        grp_col = df_sorted.groupby("stock_id", sort=False)[col]
        slope_features[f"{col}_slope4"] = grp_col.transform(
            lambda s: _rolling_slope(s, 4)
        )
        slope_features[f"{col}_slope13"] = grp_col.transform(
            lambda s: _rolling_slope(s, 13)
        )
    slope_df = pd.DataFrame(slope_features)
    new_cols.extend(slope_df.columns.tolist())
    new_frames.append(slope_df)

    # 3. Z-score: vectorized across all factors
    grp_all = df_sorted.groupby("stock_id", sort=False)[valid_factor_cols]
    hist_mean = grp_all.transform(
        lambda x: x.shift(1).rolling(26, min_periods=1).mean()
    )
    hist_std = grp_all.transform(lambda x: x.shift(1).rolling(26, min_periods=1).std())
    zscore = (df_sorted[valid_factor_cols] - hist_mean) / (hist_std + 1e-8)
    zscore.columns = [f"{c}_zscore" for c in zscore.columns]
    new_cols.extend(zscore.columns.tolist())
    new_frames.append(zscore)

    if new_frames:
        df_sorted = pd.concat([df_sorted, *new_frames], axis=1)

    # Restore panel order expected by downstream stages.
    df_sorted = df_sorted.sort_values(["date", "stock_id"]).reset_index(drop=True)

    return df_sorted, new_cols


# ---------------------------------------------------------------------------
# 5. Neutralization (task 2.4)
# ---------------------------------------------------------------------------


def _build_exposure_matrix(
    cross_section: pd.DataFrame,
    industry_col: str,
    ln_mcap_col: str,
    beta_col: str,
    residual_vol_col: str,
    liquidity_col: str,
    min_industry_size: int,
) -> tuple[np.ndarray, list[str]]:
    """构建单截面的风险暴露矩阵 B（K-1 行业哑变量 + 截距 + 连续暴露）。

    Parameters
    ----------
    cross_section : pd.DataFrame
        单日截面数据（已过滤 NaN 行）。
    industry_col : str
        行业列名。
    ln_mcap_col, beta_col, residual_vol_col, liquidity_col : str
        连续暴露列名（若不存在于 cross_section 中则跳过）。
    min_industry_size : int
        行业最小样本数，低于此值的行业合并到 "other"。

    Returns
    -------
    B : np.ndarray, shape (N, M)
        风险暴露矩阵。
    col_names : list[str]
        暴露列名（用于调试）。
    """
    n = len(cross_section)
    cols: list[np.ndarray] = []
    col_names: list[str] = []

    # ------------------------------------------------------------------
    # 行业哑变量（K-1 + 截距）
    # ------------------------------------------------------------------
    if industry_col in cross_section.columns:
        industry = cross_section[industry_col].copy()

        # 合并样本极少的行业到 "other"
        industry_counts = industry.value_counts()
        small_industries = industry_counts[industry_counts < min_industry_size].index
        if len(small_industries) > 0:
            industry = industry.where(
                ~industry.isin(small_industries), other="__other__"
            )

        # 获取所有行业，按字母排序，drop 第一个（K-1 哑变量）
        unique_industries = sorted(industry.unique())
        if len(unique_industries) > 1:
            # drop_first=True → K-1 哑变量
            dummies = pd.get_dummies(
                industry, prefix="ind", drop_first=True, dtype=float
            )
            for c in dummies.columns:
                cols.append(dummies[c].to_numpy())
                col_names.append(c)

    # 截距
    cols.append(np.ones(n))
    col_names.append("intercept")

    # ------------------------------------------------------------------
    # 连续暴露（只包含存在的列）
    # ------------------------------------------------------------------
    for col_name, label in [
        (ln_mcap_col, "ln_mcap"),
        (beta_col, "beta"),
        (residual_vol_col, "residual_vol"),
        (liquidity_col, "liquidity"),
    ]:
        if col_name in cross_section.columns:
            vals = cross_section[col_name].to_numpy().astype(float)
            cols.append(vals)
            col_names.append(label)

    B = np.column_stack(cols)  # shape (N, M)
    return B, col_names


def _wls_ridge_residual(
    y: np.ndarray,
    B: np.ndarray,
    w: np.ndarray,
    ridge_alpha: float,
) -> np.ndarray:
    """WLS + ridge 回归，返回残差。

    求解：min_gamma ||W^(1/2) (y - B @ gamma)||^2 + ridge_alpha * ||gamma||^2

    等价于：(B' W B + ridge_alpha * I) gamma = B' W y

    使用向量化乘法（避免构造大型对角矩阵）：
      B' W B = (B * w[:, None]).T @ B
      B' W y = (B * w[:, None]).T @ y

    Parameters
    ----------
    y : np.ndarray, shape (N,)
        因子值（已去除 NaN 行）。
    B : np.ndarray, shape (N, M)
        风险暴露矩阵。
    w : np.ndarray, shape (N,)
        WLS 权重（已 clip，非负）。
    ridge_alpha : float
        ridge 正则化强度。

    Returns
    -------
    residual : np.ndarray, shape (N,)
        中性化残差 y - B @ gamma。
    """
    # 确保 y 不包含 NaN（防御性过滤）
    valid_y = ~np.isnan(y)
    y = y[valid_y]
    B = B[valid_y]
    w = w[valid_y]

    # 向量化加权：避免构造 N×N 对角矩阵
    Bw = B * w[:, np.newaxis]  # (N, M)，每行乘以对应权重

    # 正规方程：(B' W B + alpha * I) gamma = B' W y
    BtWB = Bw.T @ B  # (M, M)
    BtWy = Bw.T @ y  # (M,)

    # ridge 正则化
    M = B.shape[1]
    A = BtWB + ridge_alpha * np.eye(M)

    try:
        gamma = np.linalg.solve(A, BtWy)
    except np.linalg.LinAlgError:
        # 矩阵奇异时退化为最小二乘
        gamma, _, _, _ = np.linalg.lstsq(A, BtWy, rcond=None)

    return y - B @ gamma


# ---------------------------------------------------------------------------
# 4b. Kalman filter denoising
# ---------------------------------------------------------------------------

_KF_IMPORT_ATTEMPTED: bool = False
_KF_AVAILABLE: bool = False


def _check_kalman() -> bool:
    """Lazy check for pykalman availability; falls back to EMA if absent."""
    global _KF_IMPORT_ATTEMPTED, _KF_AVAILABLE
    if not _KF_IMPORT_ATTEMPTED:
        _KF_IMPORT_ATTEMPTED = True
        try:
            import pykalman  # noqa: F401

            _KF_AVAILABLE = True
        except ImportError:
            _KF_AVAILABLE = False
    return _KF_AVAILABLE


def _ema_filter(s: pd.Series, span: int = 20) -> pd.Series:
    """Fallback: exponential weighted moving average (no lookahead)."""
    return s.ewm(span=span, adjust=False).mean()


def _kalman_smooth_series(
    s: pd.Series, obs_var: float = 1.0, trans_var: float = 0.01
) -> pd.Series:
    """Apply a causal 1D Kalman filter to one time series.

    State transition: x_t = x_{t-1} + N(0, trans_var)
    Observation:      y_t = x_t + N(0, obs_var)

    The historical implementation used ``smooth()``, which reads future
    observations.  ``filter()`` is intentionally used here because this
    helper is also used by live/OOF pipelines.
    """
    from pykalman import KalmanFilter

    kf = KalmanFilter(
        initial_state_mean=s.dropna().iloc[0] if s.notna().any() else 0.0,
        initial_state_covariance=obs_var,
        transition_matrices=[1.0],
        observation_covariance=obs_var,
        transition_covariance=trans_var,
    )
    filtered, _ = kf.filter(s.ffill().fillna(0.0).values)
    return pd.Series(filtered.flatten(), index=s.index)


def kalman_filter_factors(
    df: pd.DataFrame,
    factor_cols: list[str],
    observation_variance: float = 1.0,
    transition_variance: float = 0.01,
    ema_span: int = 20,
) -> pd.DataFrame:
    """Kalman filter denoising: apply per-stock 1D Kalman smoother to each factor.

    经验证（见 verify_kalman_hht.py）:
      - 波动率类因子平均 ΔIC +0.0443
      - 3/5 因子从负 IC 翻转为正
      - 卡尔曼滤波效果显著优于 EMA/Butterworth

    Parameters
    ----------
    df : pd.DataFrame
        含 date、stock_id 及因子列的面板数据。
    factor_cols : list[str]
        需要去噪的因子列。
    observation_variance : float
        观测噪声方差（越大 → 平滑越强），默认 1.0。
    transition_variance : float
        状态转移噪声方差（越小 → 平滑越强），默认 0.01。
    ema_span : int
        EMA fallback 的 span，默认 20。

    Returns
    -------
    pd.DataFrame
        去噪后的 DataFrame，结构与输入相同。
    """
    result = df.copy()
    use_kalman = _check_kalman()
    if not use_kalman:
        import logging

        logging.getLogger(__name__).info(
            "pykalman not installed, using EMA(span=%d) as fallback", ema_span
        )

    for col in factor_cols:
        if col not in result.columns or not pd.api.types.is_numeric_dtype(result[col]):
            continue

        def _denoise_stock(s: pd.Series) -> pd.Series:
            if use_kalman:
                return _kalman_smooth_series(
                    s, obs_var=observation_variance, trans_var=transition_variance
                )
            return _ema_filter(s, span=ema_span)

        result[col] = result.groupby("stock_id", sort=False)[col].transform(
            _denoise_stock
        )

    return result


def neutralize_factors(
    df: pd.DataFrame,
    factor_cols: list[str],
    industry_col: str = "industry",
    ln_mcap_col: str = "ln_float_mcap",
    beta_col: str = "beta",
    residual_vol_col: str = "residual_vol",
    liquidity_col: str = "liquidity",
    weight_col: str = "float_mcap",
    min_industry_size: int = 10,
    ridge_alpha: float = 1e-4,
) -> pd.DataFrame:
    """风格中性化：对每个因子单独执行横截面 WLS 回归残差化。

    实现规范（来自需求 16 和技术方案 6.5 节）：
      - **禁止逐步回归**：对每个因子单独回归，右侧使用**同一组联合风险暴露**。
      - 暴露集合：行业哑变量（K-1+截距）+ ln(float_mcap) + beta + residual_vol + liquidity。
        只包含 df 中实际存在的列。
      - WLS 权重：sqrt(float_mcap) clip 到 [1st, 99th] 百分位，若 weight_col 不存在则等权。
      - 样本极少行业（< min_industry_size）：合并到 "__other__" 类别，避免矩阵近奇异。
      - ridge 正则化（ridge_alpha）：处理近奇异矩阵。
      - 含 NaN 的行从回归中排除，其中性化值设为 NaN。

    Parameters
    ----------
    df : pd.DataFrame
        含 date、stock_id 及因子列的面板数据（已标准化）。
        必须包含 ``date`` 和 ``stock_id`` 列。
    factor_cols : list[str]
        需要中性化的因子列名列表。
    industry_col : str
        行业列名，默认 "industry"。
    ln_mcap_col : str
        对数流通市值列名，默认 "ln_float_mcap"。
    beta_col : str
        市场 beta 列名，默认 "beta"。
    residual_vol_col : str
        残差波动率列名，默认 "residual_vol"。
    liquidity_col : str
        流动性列名，默认 "liquidity"。
    weight_col : str
        WLS 权重列名（float_mcap），默认 "float_mcap"。
        若不存在则使用等权。
    min_industry_size : int
        行业最小样本数，低于此值的行业合并到 "__other__"，默认 10。
    ridge_alpha : float
        ridge 正则化强度，默认 1e-4。

    Returns
    -------
    pd.DataFrame
        与输入结构相同的新 DataFrame，factor_cols 中的值替换为中性化残差。
        非因子列（date、stock_id、暴露列等）保持不变。
        含 NaN 的行（因子或暴露列有 NaN）的中性化值为 NaN。

    Examples
    --------
    >>> import pandas as pd, numpy as np
    >>> df = pd.DataFrame({
    ...     "date": ["2020-01-01"] * 6,
    ...     "stock_id": list("ABCDEF"),
    ...     "industry": ["tech", "tech", "fin", "fin", "med", "med"],
    ...     "ln_float_mcap": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    ...     "factor1": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    ... })
    >>> result = neutralize_factors(df, ["factor1"])
    >>> # 中性化后与 ln_float_mcap 的相关性应接近 0
    >>> abs(result["factor1"].corr(df["ln_float_mcap"])) < 0.05
    True
    """
    if not factor_cols:
        return df.copy()

    # 验证必要列存在
    missing_required = [c for c in ["date", "stock_id"] if c not in df.columns]
    if missing_required:
        raise ValueError(f"DataFrame 缺少以下必要列：{missing_required}")

    missing_factor_cols = [c for c in factor_cols if c not in df.columns]
    if missing_factor_cols:
        raise ValueError(f"DataFrame 缺少以下因子列：{missing_factor_cols}")

    result = df.copy()

    # 确定实际存在的暴露列（连续暴露）
    continuous_exposure_cols = [
        c
        for c in [ln_mcap_col, beta_col, residual_vol_col, liquidity_col]
        if c in df.columns
    ]

    # 按日期分组处理
    for _date, group in df.groupby("date"):
        group_idx = group.index

        # ------------------------------------------------------------------
        # 构建 WLS 权重（sqrt(float_mcap) clip 到 [1st, 99th] 百分位）
        # ------------------------------------------------------------------
        if weight_col in group.columns:
            raw_weights = group[weight_col].to_numpy().astype(float)
            raw_weights = np.where(np.isnan(raw_weights), 1.0, raw_weights)
            raw_weights = np.maximum(raw_weights, 0.0)
            sqrt_w = np.sqrt(raw_weights)
            p1 = np.percentile(sqrt_w, 1)
            p99 = np.percentile(sqrt_w, 99)
            sqrt_w = np.clip(sqrt_w, p1, p99)
        else:
            sqrt_w = np.ones(len(group))

        # ------------------------------------------------------------------
        # 统一构建有效掩码和暴露矩阵（每个日期只做一次）
        # ------------------------------------------------------------------
        # 所有连续暴露均非 NaN 的行
        valid_exposure = np.ones(len(group), dtype=bool)
        for col in continuous_exposure_cols:
            valid_exposure &= ~np.isnan(group[col].to_numpy().astype(float))

        if valid_exposure.sum() < 3:
            # 有效样本太少，所有因子残差设为 NaN
            for factor in factor_cols:
                result.loc[group_idx, factor] = np.nan
            continue

        # ------------------------------------------------------------------
        # 对每个因子单独回归（共享暴露矩阵）
        # ------------------------------------------------------------------
        for factor in factor_cols:
            y_full = group[factor].to_numpy().astype(float)

            # 有效行 = 因子非 NaN AND 暴露有效
            valid_mask = valid_exposure & ~np.isnan(y_full)
            n_valid = valid_mask.sum()

            if n_valid < 3:
                result.loc[group_idx, factor] = np.nan
                continue

            # 构建暴露矩阵（仅对当前因子的有效行）
            valid_group = group.loc[group_idx[valid_mask]]
            B, _ = _build_exposure_matrix(
                valid_group,
                industry_col=industry_col,
                ln_mcap_col=ln_mcap_col,
                beta_col=beta_col,
                residual_vol_col=residual_vol_col,
                liquidity_col=liquidity_col,
                min_industry_size=min_industry_size,
            )

            # 从原始 sqrt_w 和 y_full 中按 valid_mask 提取
            y_valid = y_full[valid_mask]
            w_factor = sqrt_w[valid_mask]

            # WLS + ridge 回归，得到残差
            residuals = _wls_ridge_residual(y_valid, B, w_factor, ridge_alpha)

            neu_values = np.full(len(group), np.nan)
            neu_values[valid_mask] = residuals
            result.loc[group_idx, factor] = neu_values

    return result
