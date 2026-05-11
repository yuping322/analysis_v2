"""
IC 计算工具（已弃用，请使用 core/ic_core.cross_sectional_ic_long）。

迁移路径:
    from analysis_v2.core.ic_core import cross_sectional_ic_long

保留此文件为向后兼容。新代码请勿调用本模块。
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats


def compute_ic_series(
    df: pd.DataFrame,
    factor_col: str,
    label_col: str,
    date_col: str = "date",
    min_samples: int = 5,
) -> pd.Series:
    """已弃用: 请使用 core/ic_core.cross_sectional_ic_long 替代。"""
    warnings.warn(
        "ml.utils.compute_ic_series 已弃用，请使用 "
        "core.ic_core.cross_sectional_ic_long",
        DeprecationWarning,
        stacklevel=2,
    )
    if df.empty:
        return pd.Series(dtype=float)

    ic_dict = {}
    for date_val, group in df.groupby(date_col):
        valid = group[[factor_col, label_col]].dropna()
        if len(valid) < min_samples:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            corr, _ = stats.spearmanr(valid[factor_col], valid[label_col])
        if not np.isnan(corr):
            ic_dict[date_val] = float(corr)

    return pd.Series(ic_dict, name="ic").sort_index()
