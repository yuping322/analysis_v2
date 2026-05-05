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
