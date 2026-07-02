"""Return calculation primitives."""
import numpy as np
import pandas as pd

from analysis_v2.ml.platform.protocols.component import component


def _per_inst_rolling(
    s: pd.Series,
    instrument: pd.Series,
    window: int,
    agg: str,
    min_periods: int | None = None,
) -> pd.Series:
    if min_periods is None:
        min_periods = window
    grp = s.groupby(instrument)
    out = getattr(grp.rolling(window, min_periods=min_periods), agg)()
    return out.reset_index(level=0, drop=True).reindex(s.index)


@component(name="pct_change", category="primitive", lifecycle="CORE")
def pct_change(
    close: pd.Series,
    instrument: pd.Series,
    periods: int = 1,
) -> pd.Series:
    grp = close.groupby(instrument)
    return grp.pct_change(periods)


@component(name="log_return", category="primitive", lifecycle="CORE")
def log_return(
    close: pd.Series,
    instrument: pd.Series,
    periods: int = 1,
) -> pd.Series:
    grp = close.groupby(instrument)
    return np.log(grp.pct_change(periods).add(1))


@component(name="rolling_volatility", category="primitive", lifecycle="CORE")
def rolling_volatility(
    close: pd.Series,
    instrument: pd.Series,
    window: int = 20,
    min_periods: int | None = None,
) -> pd.Series:
    ret = pct_change(close, instrument, periods=1)
    return _per_inst_rolling(ret, instrument, window, "std", min_periods)
