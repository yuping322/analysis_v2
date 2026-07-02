"""Percentile / rank-based primitives."""
import numpy as np
import pandas as pd

from analysis_v2.ml.platform.protocols.component import component


@component(name="rolling_rank", category="primitive", lifecycle="CORE")
def rolling_rank(
    s: pd.Series,
    instrument: pd.Series,
    window: int = 20,
    min_periods: int | None = None,
) -> pd.Series:
    """Rolling percentile rank [0, 1] per instrument."""
    if min_periods is None:
        min_periods = window

    def _rank(grp: pd.Series) -> pd.Series:
        rolled = grp.rolling(window, min_periods=min_periods)
        return rolled.apply(lambda x: (x.rank(pct=True).iloc[-1]), raw=False)

    return s.groupby(instrument).transform(_rank)


@component(name="rolling_zscore", category="primitive", lifecycle="CORE")
def rolling_zscore(
    s: pd.Series,
    instrument: pd.Series,
    window: int = 20,
    min_periods: int | None = None,
) -> pd.Series:
    """Rolling z-score per instrument."""
    if min_periods is None:
        min_periods = window
    mean_ = s.groupby(instrument).rolling(window, min_periods=min_periods).mean()
    std_ = s.groupby(instrument).rolling(window, min_periods=min_periods).std()
    return ((s - mean_.reset_index(level=0, drop=True))
            .div(std_.reset_index(level=0, drop=True))
            .fillna(0).replace([np.inf, -np.inf], 0.0))


@component(name="cross_sectional_rank", category="primitive", lifecycle="CORE")
def cross_sectional_rank(
    s: pd.Series,
    *,
    pct: bool = True,
) -> pd.Series:
    """Cross-sectional rank (default: percentile [0, 1]) at each timestamp."""
    grp = s.groupby(level="datetime" if "datetime" in s.index.names else s.index.names)
    if pct:
        return grp.rank(pct=True)
    return grp.rank()
