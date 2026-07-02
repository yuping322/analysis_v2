"""Moving average primitives."""
import pandas as pd

from analysis_v2.ml.platform.primitives.rolling_stats import rolling_mean
from analysis_v2.ml.platform.protocols.component import component


@component(name="sma", category="primitive", lifecycle="CORE")
def sma(
    s: pd.Series,
    instrument: pd.Series,
    window: int = 20,
) -> pd.Series:
    return rolling_mean(s, instrument, window)


@component(name="ema", category="primitive", lifecycle="CORE")
def ema(
    s: pd.Series,
    instrument: pd.Series,
    window: int = 12,
    *,
    adjust: bool = True,
) -> pd.Series:
    """Exponential moving average via pandas ewm."""
    grp = s.groupby(instrument)
    if adjust:
        out = grp.transform(lambda x: x.ewm(span=window, adjust=True).mean())
    else:
        out = grp.transform(lambda x: x.ewm(span=window, adjust=False).mean())
    return out


@component(name="wma", category="primitive", lifecycle="EXPERIMENTAL")
def wma(
    s: pd.Series,
    instrument: pd.Series,
    window: int = 20,
) -> pd.Series:
    """Weighted moving average — linearly decreasing weights."""
    weights = pd.Series(range(1, window + 1), index=range(window))
    weights = weights / weights.sum()

    def _wma_apply(grp: pd.Series) -> pd.Series:
        return grp.rolling(window).apply(lambda x: (x * weights.values).sum(), raw=True)

    return s.groupby(instrument).transform(_wma_apply)
