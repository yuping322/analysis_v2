"""Rolling statistics primitives."""
import pandas as pd

from analysis_v2.ml.platform.primitives.returns import _per_inst_rolling
from analysis_v2.ml.platform.protocols.component import component


@component(name="rolling_mean", category="primitive", lifecycle="CORE")
def rolling_mean(
    s: pd.Series,
    instrument: pd.Series,
    window: int = 20,
    min_periods: int | None = None,
) -> pd.Series:
    return _per_inst_rolling(s, instrument, window, "mean", min_periods)


@component(name="rolling_std", category="primitive", lifecycle="CORE")
def rolling_std(
    s: pd.Series,
    instrument: pd.Series,
    window: int = 20,
    min_periods: int | None = None,
) -> pd.Series:
    return _per_inst_rolling(s, instrument, window, "std", min_periods)


@component(name="rolling_sum", category="primitive", lifecycle="CORE")
def rolling_sum(
    s: pd.Series,
    instrument: pd.Series,
    window: int = 20,
    min_periods: int | None = None,
) -> pd.Series:
    return _per_inst_rolling(s, instrument, window, "sum", min_periods)


@component(name="rolling_min", category="primitive", lifecycle="CORE")
def rolling_min(
    s: pd.Series,
    instrument: pd.Series,
    window: int = 20,
    min_periods: int | None = None,
) -> pd.Series:
    return _per_inst_rolling(s, instrument, window, "min", min_periods)


@component(name="rolling_max", category="primitive", lifecycle="CORE")
def rolling_max(
    s: pd.Series,
    instrument: pd.Series,
    window: int = 20,
    min_periods: int | None = None,
) -> pd.Series:
    return _per_inst_rolling(s, instrument, window, "max", min_periods)
