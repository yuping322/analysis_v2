"""Demo components for the sma_cross scenario."""

import pandas as pd

from analysis_v2.ml.platform import ComponentBase, ComponentMeta, Context


class SMA20(ComponentBase):
    meta = ComponentMeta(name="sma_20", category="primitive", lifecycle="CORE")

    def __call__(self, ctx: Context) -> pd.DataFrame:
        close = ctx.panel("market_data")["close"]
        grp = close.groupby(level="instrument")
        sma = grp.transform(lambda x: x.rolling(3, min_periods=1).mean())
        return pd.DataFrame({"sma": sma}, index=close.index)


class SMA50(ComponentBase):
    meta = ComponentMeta(name="sma_50", category="primitive", lifecycle="CORE")

    def __call__(self, ctx: Context) -> pd.DataFrame:
        close = ctx.panel("market_data")["close"]
        grp = close.groupby(level="instrument")
        sma = grp.transform(lambda x: x.rolling(5, min_periods=1).mean())
        return pd.DataFrame({"sma": sma}, index=close.index)


class CrossSignal(ComponentBase):
    meta = ComponentMeta(
        name="cross_signal",
        category="signal",
        lifecycle="CORE",
        depends_on=("sma_20", "sma_50"),
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:
        s20 = ctx.panel("sma_20")["sma"]
        s50 = ctx.panel("sma_50")["sma"]
        signal = (s20 > s50).astype(int)
        return pd.DataFrame({"signal": signal}, index=s20.index)


class VolFilter(ComponentBase):
    meta = ComponentMeta(
        name="vol_filter",
        category="risk",
        lifecycle="EXPERIMENTAL",
        depends_on=("sma_20", "sma_50"),
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:
        md = ctx.panel("market_data")
        ret = md["close"].groupby(level="instrument").pct_change()
        vol = ret.groupby(level="instrument").rolling(3, min_periods=1).std()
        vol = vol.reset_index(level=0, drop=True)
        return pd.DataFrame(
            {"high_vol": (vol > vol.median()).fillna(value=False).astype(int)},
            index=md.index,
        )


class DailyReport(ComponentBase):
    meta = ComponentMeta(
        name="daily_report",
        category="report",
        lifecycle="PERIPHERY",
        depends_on=("cross_signal",),
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:
        sig = ctx.panel("cross_signal")
        md = ctx.panel("market_data")
        out = md[["close"]].copy()
        out["signal"] = sig["signal"]
        out["trade"] = out["signal"]
        return out
