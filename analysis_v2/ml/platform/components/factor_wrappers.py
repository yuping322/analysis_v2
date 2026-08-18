"""Factor wrappers — adapter components wrapping existing factors/."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform import Context

from analysis_v2.ml.platform import ComponentBase, ComponentMeta


class Alpha158MA5(ComponentBase):
    meta = ComponentMeta(
        name="alpha158_ma5",
        category="factor",
        lifecycle="CORE",
        description="5-period SMA of close (Alpha158)",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        close = ctx.panel("market_data")["close"]
        grp = close.groupby(level="instrument")
        result = grp.rolling(5).mean().reset_index(level=0, drop=True)
        return pd.DataFrame({"alpha158_ma5": result}, index=close.index)


class Alpha158MA10(ComponentBase):
    meta = ComponentMeta(
        name="alpha158_ma10",
        category="factor",
        lifecycle="CORE",
        description="10-period SMA of close (Alpha158)",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        close = ctx.panel("market_data")["close"]
        grp = close.groupby(level="instrument")
        result = grp.rolling(10).mean().reset_index(level=0, drop=True)
        return pd.DataFrame({"alpha158_ma10": result}, index=close.index)


class Alpha158RSI(ComponentBase):
    meta = ComponentMeta(
        name="alpha158_rsi",
        category="factor",
        lifecycle="CORE",
        description="14-period RSI",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        close = ctx.panel("market_data")["close"]
        delta = close.groupby(level="instrument").diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)

        def _avg(grp: pd.Series, window: int = 14) -> pd.Series:
            return grp.rolling(window).mean()

        avg_gain = gain.groupby(level="instrument").transform(_avg)
        avg_loss = loss.groupby(level="instrument").transform(_avg)
        rs = avg_gain / avg_loss.replace(0, 1e-10)
        rsi = 100 - (100 / (1 + rs))
        return pd.DataFrame({"alpha158_rsi": rsi}, index=close.index)


class Alpha158MACD(ComponentBase):
    meta = ComponentMeta(
        name="alpha158_macd",
        category="factor",
        lifecycle="CORE",
        description="MACD (12, 26, 9)",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        close = ctx.panel("market_data")["close"]

        def _macd_line(s: pd.Series) -> pd.Series:
            ema12 = s.ewm(span=12, adjust=False).mean()
            ema26 = s.ewm(span=26, adjust=False).mean()
            return ema12 - ema26

        result = close.groupby(level="instrument").transform(_macd_line)
        return pd.DataFrame({"alpha158_macd": result}, index=close.index)


class MomentumFactor(ComponentBase):
    meta = ComponentMeta(
        name="momentum_12m",
        category="factor",
        lifecycle="EXPERIMENTAL",
        description="12-month momentum return",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        close = ctx.panel("market_data")["close"]
        grp = close.groupby(level="instrument")
        result = grp.pct_change(periods=252)
        return pd.DataFrame({"momentum_12m": result}, index=close.index)


class VolatilityFactor(ComponentBase):
    meta = ComponentMeta(
        name="volatility_20d",
        category="factor",
        lifecycle="CORE",
        description="20-day rolling volatility",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        close = ctx.panel("market_data")["close"]
        ret = close.groupby(level="instrument").pct_change()

        def _vol(s: pd.Series) -> pd.Series:
            return s.rolling(20).std()

        result = ret.groupby(level="instrument").transform(_vol)
        return pd.DataFrame({"volatility_20d": result}, index=close.index)


class BarraBeta(ComponentBase):
    meta = ComponentMeta(
        name="barra_beta",
        category="factor",
        lifecycle="EXPERIMENTAL",
        description="Barra-style 60-day beta",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        close = ctx.panel("market_data")["close"]
        ret = close.groupby(level="instrument").pct_change()
        market_ret = ret.groupby(level="datetime").mean()

        def _beta(s: pd.Series) -> pd.Series:
            joined = s.to_frame("stock").join(market_ret.to_frame("market"))
            cov = joined["stock"].rolling(60).cov(joined["market"])
            var = joined["market"].rolling(60).var().replace(0, 1e-10)
            return (cov / var).fillna(1.0)

        result = ret.groupby(level="instrument").transform(_beta)
        return pd.DataFrame({"barra_beta": result}, index=close.index)


class RSRSSignal(ComponentBase):
    """RSRS slope × R² (18-day) — delegates to signal_wrappers."""

    meta = ComponentMeta(
        name="rsrs_signal",
        category="signal",
        lifecycle="EXPERIMENTAL",
        description="RSRS slope × R² (18-day)",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        from analysis_v2.ml.platform.components.signal_wrappers import (
            RSRSSignal as _RSRSSignal,
        )

        return _RSRSSignal().__call__(ctx)
