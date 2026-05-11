"""Factor deduplication helpers."""
from __future__ import annotations

import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd


def compute_rank_ic(factor_wide: "pd.DataFrame", rets: "pd.DataFrame") -> "pd.Series":
    """Compute daily cross-sectional rank IC between factor and forward returns.

    Parameters
    ----------
    factor_wide : DataFrame with dates as index, symbols as columns
    rets        : Forward return DataFrame with same index/column structure

    Returns
    -------
    Series of daily rank IC values (indexed by date).
    """
    import pandas as pd

    common_d = factor_wide.index.intersection(rets.index)
    common_s = factor_wide.columns.intersection(rets.columns)
    if len(common_d) < 5 or len(common_s) < 30:
        return pd.Series(dtype=float)
    f = factor_wide.loc[common_d, common_s]
    r = rets.loc[common_d, common_s]
    rank_ic = f.rank(axis=1).corrwith(r.rank(axis=1), axis=1).dropna()
    return rank_ic
