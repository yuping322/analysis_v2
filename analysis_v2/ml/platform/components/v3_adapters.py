"""V3 Adapters — wrap ml/v3/ factors and rules as platform Components."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform import Context

from analysis_v2.ml.platform import ComponentBase, ComponentMeta
from analysis_v2.ml.platform.ml.v3_ml.factors.price_volume_factors import (
    compute_mom_1m,
    compute_mom_3m,
    compute_turnover_rate,
    compute_vol_20d,
)


class V3Volatility20d(ComponentBase):
    meta = ComponentMeta(
        name="v3_vol_20d",
        category="factor",
        lifecycle="CORE",
        description="20-day rolling volatility (V3)",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        ohlcv = ctx.panel("market_data")
        raw = compute_vol_20d(ohlcv)
        return pd.DataFrame({"v3_vol_20d": raw}, index=ohlcv.index)


class V3Momentum1m(ComponentBase):
    meta = ComponentMeta(
        name="v3_mom_1m",
        category="factor",
        lifecycle="CORE",
        description="1-month momentum (V3)",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        ohlcv = ctx.panel("market_data")
        raw = compute_mom_1m(ohlcv)
        return pd.DataFrame({"v3_mom_1m": raw}, index=ohlcv.index)


class V3Momentum3m(ComponentBase):
    meta = ComponentMeta(
        name="v3_mom_3m",
        category="factor",
        lifecycle="CORE",
        description="3-month momentum (V3)",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        ohlcv = ctx.panel("market_data")
        raw = compute_mom_3m(ohlcv)
        return pd.DataFrame({"v3_mom_3m": raw}, index=ohlcv.index)


class V3TurnoverRate(ComponentBase):
    meta = ComponentMeta(
        name="v3_turnover",
        category="factor",
        lifecycle="EXPERIMENTAL",
        description="Turnover rate (V3)",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        ohlcv = ctx.panel("market_data")
        raw = compute_turnover_rate(ohlcv)
        return pd.DataFrame({"v3_turnover": raw}, index=ohlcv.index)
