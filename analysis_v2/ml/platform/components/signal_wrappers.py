"""Signal wrappers — self-contained panel-based signal components."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from analysis_v2.ml.platform import Context

from analysis_v2.ml.platform import ComponentBase, ComponentMeta

# ------------------------------------------------------------------
# Cross signals (MA-based)
# ------------------------------------------------------------------


class GoldenCrossSignal(ComponentBase):
    """Golden cross: short MA crosses above long MA."""

    meta = ComponentMeta(
        name="golden_cross",
        category="signal",
        lifecycle="CORE",
        description="Golden cross: MA5 crosses above MA20",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        close = ctx.panel("market_data")["close"]
        inst = close.index.get_level_values("instrument")
        ma5 = close.groupby(inst).rolling(5).mean().reset_index(level=0, drop=True)
        ma20 = close.groupby(inst).rolling(20).mean().reset_index(level=0, drop=True)
        prev_ma5 = ma5.groupby(inst).shift(1)
        prev_ma20 = ma20.groupby(inst).shift(1)
        signal = ((ma5 > ma20) & (prev_ma5 <= prev_ma20)).astype(int)
        return pd.DataFrame({"golden_cross": signal}, index=close.index)


class DeathCrossSignal(ComponentBase):
    """Death cross: short MA crosses below long MA."""

    meta = ComponentMeta(
        name="death_cross",
        category="signal",
        lifecycle="CORE",
        description="Death cross: MA5 crosses below MA20",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        close = ctx.panel("market_data")["close"]
        inst = close.index.get_level_values("instrument")
        ma5 = close.groupby(inst).rolling(5).mean().reset_index(level=0, drop=True)
        ma20 = close.groupby(inst).rolling(20).mean().reset_index(level=0, drop=True)
        prev_ma5 = ma5.groupby(inst).shift(1)
        prev_ma20 = ma20.groupby(inst).shift(1)
        signal = ((ma5 < ma20) & (prev_ma5 >= prev_ma20)).astype(int)
        return pd.DataFrame({"death_cross": signal}, index=close.index)


class EMACrossSignal(ComponentBase):
    """EMA cross: EMA12 crosses EMA26."""

    meta = ComponentMeta(
        name="ema_cross",
        category="signal",
        lifecycle="CORE",
        description="EMA12 crosses EMA26",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        close = ctx.panel("market_data")["close"]
        inst = close.index.get_level_values("instrument")

        def _ema(s, span):
            return s.ewm(span=span, adjust=False).mean()

        ema12 = close.groupby(inst).transform(lambda s: _ema(s, 12))
        ema26 = close.groupby(inst).transform(lambda s: _ema(s, 26))
        prev12 = ema12.groupby(inst).shift(1)
        prev26 = ema26.groupby(inst).shift(1)
        signal = ((ema12 > ema26) & (prev12 <= prev26)).astype(int)
        return pd.DataFrame({"ema_cross": signal}, index=close.index)


class MACrossSignal(ComponentBase):
    """Generic MA cross with configurable windows."""

    meta = ComponentMeta(
        name="ma_cross",
        category="signal",
        lifecycle="CORE",
        description="MA cross (short=5, long=20)",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        close = ctx.panel("market_data")["close"]
        inst = close.index.get_level_values("instrument")
        ma_s = close.groupby(inst).rolling(5).mean().reset_index(level=0, drop=True)
        ma_l = close.groupby(inst).rolling(20).mean().reset_index(level=0, drop=True)
        signal = (ma_s > ma_l).astype(int)
        return pd.DataFrame({"ma_cross": signal}, index=close.index)


class RSICrossSignal(ComponentBase):
    """RSI overbought/oversold (above 70 / below 30)."""

    meta = ComponentMeta(
        name="rsi_cross",
        category="signal",
        lifecycle="CORE",
        description="RSI overbought (>70) / oversold (<30)",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        close = ctx.panel("market_data")["close"]
        inst = close.index.get_level_values("instrument")
        delta = close.groupby(inst).diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)
        avg_gain = gain.groupby(inst).transform(lambda s: s.rolling(14).mean())
        avg_loss = loss.groupby(inst).transform(lambda s: s.rolling(14).mean())
        rs = avg_gain / avg_loss.replace(0, 1e-10)
        rsi = 100 - (100 / (1 + rs))
        overbought = (rsi > 70).astype(int)
        oversold = (rsi < 30).astype(int)
        combined = overbought * 2 + oversold  # 2=overbought, 1=oversold, 0=normal
        return pd.DataFrame({"rsi_cross": combined}, index=close.index)


class RSIDivergence(ComponentBase):
    """RSI divergence: price makes higher high but RSI makes lower high."""

    meta = ComponentMeta(
        name="rsi_divergence",
        category="signal",
        lifecycle="EXPERIMENTAL",
        description="RSI bearish divergence",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        close = ctx.panel("market_data")["close"]
        inst = close.index.get_level_values("instrument")
        delta = close.groupby(inst).diff()
        gain = delta.where(delta > 0, 0.0)
        loss = (-delta).where(delta < 0, 0.0)
        avg_gain = gain.groupby(inst).transform(lambda s: s.rolling(14).mean())
        avg_loss = loss.groupby(inst).transform(lambda s: s.rolling(14).mean())
        rs = avg_gain / avg_loss.replace(0, 1e-10)
        rsi = 100 - (100 / (1 + rs))

        price_high = (
            close.groupby(inst).rolling(5).max().reset_index(level=0, drop=True)
        )
        rsi_low = rsi.groupby(inst).rolling(5).min().reset_index(level=0, drop=True)
        prev_price_high = price_high.groupby(inst).shift(1)
        prev_rsi_low = rsi_low.groupby(inst).shift(1)
        div = ((price_high > prev_price_high) & (rsi_low < prev_rsi_low)).astype(int)
        return pd.DataFrame({"rsi_divergence": div}, index=close.index)


class VolumeRatioSignal(ComponentBase):
    """Volume ratio: today volume / 5-day average volume."""

    meta = ComponentMeta(
        name="volume_ratio",
        category="signal",
        lifecycle="CORE",
        description="Volume ratio (today / 5d avg)",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        ohlcv = ctx.panel("market_data")
        vol = (
            ohlcv["volume"]
            if "volume" in ohlcv
            else ohlcv.get("close", ohlcv.iloc[:, 0])
        )
        inst = (
            vol.index.get_level_values("instrument")
            if vol.index.nlevels > 1
            else pd.Series([0] * len(vol))
        )
        avg5 = vol.groupby(inst).transform(lambda s: s.rolling(5).mean())
        ratio = (vol / avg5.replace(0, 1)).fillna(1.0)
        return pd.DataFrame({"volume_ratio": ratio}, index=vol.index)


class CMFSignal(ComponentBase):
    """Chaikin Money Flow (21-day)."""

    meta = ComponentMeta(
        name="cmf_signal",
        category="signal",
        lifecycle="EXPERIMENTAL",
        description="Chaikin Money Flow (21-day)",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        ohlcv = ctx.panel("market_data")
        high, low, close, vol = (
            ohlcv["high"],
            ohlcv["low"],
            ohlcv["close"],
            ohlcv["volume"],
        )
        inst = high.index.get_level_values("instrument")
        mf_mult = ((close - low) - (high - close)) / (high - low).replace(0, 1)
        mf_vol = mf_mult * vol
        cmf = mf_vol.groupby(inst).rolling(21).sum().reset_index(
            level=0, drop=True
        ) / vol.groupby(inst).rolling(21).sum().reset_index(level=0, drop=True).replace(
            0, 1
        )
        return pd.DataFrame({"cmf_signal": cmf.fillna(0)}, index=high.index)


class BreakoutSignal(ComponentBase):
    """Price breakout: close breaks above 20-day high."""

    meta = ComponentMeta(
        name="breakout",
        category="signal",
        lifecycle="EXPERIMENTAL",
        description="Close above 20-day high",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        ohlcv = ctx.panel("market_data")
        high = ohlcv["high"]
        close = ohlcv["close"]
        inst = high.index.get_level_values("instrument")
        hh20 = high.groupby(inst).rolling(20).max().reset_index(level=0, drop=True)
        prev_hh20 = hh20.groupby(inst).shift(1)
        signal = ((close > prev_hh20) & (prev_hh20.notna())).astype(int)
        return pd.DataFrame({"breakout": signal}, index=high.index)


class VolumeBreakoutSignal(ComponentBase):
    """Volume breakout: volume spikes above 2× 20-day avg."""

    meta = ComponentMeta(
        name="volume_breakout",
        category="signal",
        lifecycle="EXPERIMENTAL",
        description="Volume > 2× 20-day average",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        ohlcv = ctx.panel("market_data")
        vol = (
            ohlcv["volume"]
            if "volume" in ohlcv
            else ohlcv.get("close", ohlcv.iloc[:, 0])
        )
        inst = vol.index.get_level_values("instrument")
        avg20 = vol.groupby(inst).transform(lambda s: s.rolling(20).mean())
        signal = ((vol > 2 * avg20) & avg20.notna()).astype(int)
        return pd.DataFrame({"volume_breakout": signal}, index=vol.index)


class RSRSSignal(ComponentBase):
    """RSRS signal: OLS of high ~ low (slope × R², 18-day)."""

    meta = ComponentMeta(
        name="rsrs_signal",
        category="signal",
        lifecycle="EXPERIMENTAL",
        description="RSRS slope × R² (18-day window)",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        high = ctx.panel("market_data")["high"]
        low = ctx.panel("market_data")["low"]
        inst = high.index.get_level_values("instrument")

        result = pd.Series(np.nan, index=high.index)
        for inst_name in high.index.get_level_values("instrument").unique():
            mask = inst == inst_name
            hvals, lvals = high[mask], low[mask]
            out = pd.Series(0.0, index=hvals.index)
            for i in range(18, len(hvals)):
                x = lvals.iloc[i - 18 : i].values.reshape(-1, 1)
                y = hvals.iloc[i - 18 : i].values
                x = np.concatenate([x, np.ones((18, 1))], axis=1)
                try:
                    beta = np.linalg.lstsq(x, y, rcond=None)[0]
                    y_pred = x @ beta
                    r2 = 1 - np.sum((y - y_pred) ** 2) / max(
                        np.sum((y - y.mean()) ** 2), 1e-10
                    )
                    out.iloc[i] = beta[0] * r2
                except np.linalg.LinAlgError:
                    out.iloc[i] = 0.0
            result[mask] = out.values
        return pd.DataFrame({"rsrs_signal": result.fillna(0)}, index=high.index)


class SupportBounceSignal(ComponentBase):
    """Support bounce: close bounces from recent low."""

    meta = ComponentMeta(
        name="support_bounce",
        category="signal",
        lifecycle="PERIPHERY",
        description="Close bounces from 10-day low",
    )

    def __call__(self, ctx: Context) -> pd.DataFrame:  # type: ignore[override]
        ohlcv = ctx.panel("market_data")
        close = ohlcv["close"]
        low = ohlcv["low"]
        inst = close.index.get_level_values("instrument")
        ll10 = low.groupby(inst).rolling(10).min().reset_index(level=0, drop=True)
        was_at_low = (close <= ll10 * 1.005).astype(int)
        prev_was_low = was_at_low.groupby(inst).shift(1)
        bounce = ((close > ll10 * 1.01) & (prev_was_low == 1)).astype(int)
        return pd.DataFrame({"support_bounce": bounce}, index=close.index)
