"""Regime style gate — vendored from v3/rules/regime_gating_rules.py.

Maps market regime labels to per-style multipliers for portfolio construction.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from analysis_v2.core.component import ComponentBase, ComponentMeta, Lifecycle

if TYPE_CHECKING:
    from analysis_v2.ml.platform.protocols.context import Context

logger = logging.getLogger(__name__)

STYLES: tuple[str, ...] = (
    "momentum",
    "trend",
    "small_cap",
    "quality",
    "value",
    "low_vol",
    "dividend",
    "reversal",
)

STYLE_MULTIPLIER_BY_REGIME: dict[str, dict[str, float]] = {
    "high_volatility": {
        "momentum": 0.5,
        "trend": 0.5,
        "small_cap": 0.6,
        "quality": 1.2,
        "value": 1.1,
        "low_vol": 1.3,
        "dividend": 1.2,
        "reversal": 0.9,
    },
    "low_volatility": {
        "momentum": 1.2,
        "trend": 1.1,
        "small_cap": 1.1,
        "quality": 0.9,
        "value": 0.9,
        "low_vol": 0.7,
        "dividend": 0.8,
        "reversal": 1.1,
    },
    "trending_up": {
        "momentum": 1.3,
        "trend": 1.3,
        "small_cap": 1.0,
        "quality": 1.0,
        "value": 0.9,
        "low_vol": 0.8,
        "dividend": 0.9,
        "reversal": 0.7,
    },
    "trending_down": {
        "momentum": 0.5,
        "trend": 0.4,
        "small_cap": 0.7,
        "quality": 1.2,
        "value": 1.2,
        "low_vol": 1.2,
        "dividend": 1.3,
        "reversal": 0.8,
    },
    "ranging": {
        "momentum": 0.7,
        "trend": 0.7,
        "small_cap": 1.0,
        "quality": 1.0,
        "value": 1.0,
        "low_vol": 0.9,
        "dividend": 1.0,
        "reversal": 1.3,
    },
}

_NEUTRAL_MULTIPLIER: dict[str, float] = dict.fromkeys(STYLES, 1.0)
STYLE_MULTIPLIER_BY_REGIME["neutral"] = _NEUTRAL_MULTIPLIER


def _empty_out(df: pd.DataFrame, reason: str) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    if {"trade_date", "instrument"}.issubset(df.columns):
        out["trade_date"] = df["trade_date"].values
        out["instrument"] = df["instrument"].values
    else:
        out["trade_date"] = pd.NaT
        out["instrument"] = ""
    out["pass_flag"] = 0
    out["reject_reason"] = reason
    out["rule_id"] = "regime_style_gate"
    out["rule_level"] = "L1"
    out["regime"] = ""
    for style in STYLES:
        out[f"mult_{style}"] = np.nan
    return out


def _per_instrument_rolling(
    s: pd.Series, instrument: pd.Series, window: int, agg: str = "std"
) -> pd.Series:
    grp = s.groupby(instrument).rolling(window, min_periods=window)
    return getattr(grp, agg)().reset_index(level=0, drop=True).reindex(s.index)


def compute_volatility_regime(
    df: pd.DataFrame,
    *,
    short_window: int = 20,
    long_window: int = 60,
    threshold: float = 1.2,
) -> pd.Series:
    out = pd.Series("neutral", index=df.index, dtype=object)
    if "close" not in df.columns or "instrument" not in df.columns:
        return out
    if short_window <= 0 or long_window <= short_window or threshold <= 1.0:
        return out
    ret = df["close"].pct_change()
    short_vol = _per_instrument_rolling(ret, df["instrument"], short_window, "std")
    long_vol = _per_instrument_rolling(ret, df["instrument"], long_window, "std")
    ratio = short_vol / long_vol.replace(0, np.nan)
    out = out.copy()
    out[ratio >= threshold] = "high_volatility"
    out[ratio <= 1.0 / threshold] = "low_volatility"
    return out


def compute_trend_regime(
    df: pd.DataFrame,
    *,
    ma_short: int = 20,
    ma_long: int = 60,
) -> pd.Series:
    out = pd.Series("neutral", index=df.index, dtype=object)
    if "close" not in df.columns or "instrument" not in df.columns:
        return out
    if ma_short <= 0 or ma_long <= ma_short:
        return out
    ma_s = _per_instrument_rolling(df["close"], df["instrument"], ma_short, "mean")
    ma_l = _per_instrument_rolling(df["close"], df["instrument"], ma_long, "mean")
    out = out.copy()
    out[ma_s > ma_l] = "trending_up"
    out[ma_s < ma_l] = "trending_down"
    return out


def apply_regime_style_gate(
    df: pd.DataFrame,
    *,
    regime_col: str = "regime",
) -> pd.DataFrame:
    """Translate df[regime_col] to v3/rules schema + per-style multiplier."""
    if not {"trade_date", "instrument"}.issubset(df.columns):
        return _empty_out(df, "missing_cols trade_date/instrument")
    if regime_col not in df.columns:
        return _empty_out(df, f"missing_cols {regime_col}")

    out = df[["trade_date", "instrument"]].copy()
    out["pass_flag"] = 1
    out["reject_reason"] = ""
    out["rule_id"] = "regime_style_gate"
    out["rule_level"] = "L1"
    out["regime"] = df[regime_col].astype(str).values

    regime_str = df[regime_col].astype(str)
    for style in STYLES:
        out[f"mult_{style}"] = regime_str.map(
            lambda r, s=style: STYLE_MULTIPLIER_BY_REGIME.get(r, _NEUTRAL_MULTIPLIER)[s]
        ).values
    return out


def compose_regime(
    df: pd.DataFrame,
    *,
    vol_kw: dict | None = None,
    trend_kw: dict | None = None,
) -> pd.DataFrame:
    """One-shot: inline detect volatility + trend, then apply regime gate."""
    vol = compute_volatility_regime(df, **(vol_kw or {}))
    trend = compute_trend_regime(df, **(trend_kw or {}))

    composed = pd.Series("neutral", index=df.index, dtype=object)
    composed = composed.mask(trend != "neutral", trend)
    composed = composed.mask((composed == "neutral") & (vol != "neutral"), vol)

    df2 = df.copy()
    df2["regime"] = composed
    return apply_regime_style_gate(df2)


class RegimeGateComponent(ComponentBase):
    """Regime style gate as a Component.

    Required context panels:
        - ``market_data``: raw panel with close/instrument columns.

    Produces panel:
        - ``regime_multipliers``: per-style multipliers for portfolio.
    """

    meta = ComponentMeta(
        name="regime_gate",
        category="filtering",
        lifecycle=Lifecycle.EXPERIMENTAL,
        depends_on=("market_data",),
        description="Regime → style multiplier gate",
    )

    def __init__(
        self,
        regime_col: str = "regime",
        auto_detect: bool = True,
        vol_kw: dict | None = None,
        trend_kw: dict | None = None,
    ):
        self.regime_col = regime_col
        self.auto_detect = auto_detect
        self.vol_kw = vol_kw or {}
        self.trend_kw = trend_kw or {}

    def __call__(self, ctx: Context) -> pd.DataFrame:
        md = ctx.panel("market_data")
        logger.info(
            "RegimeGate: regime_col=%s auto_detect=%s",
            self.regime_col,
            self.auto_detect,
        )
        if self.auto_detect or self.regime_col not in md.columns:
            return compose_regime(md, vol_kw=self.vol_kw, trend_kw=self.trend_kw)
        return apply_regime_style_gate(md, regime_col=self.regime_col)


__all__ = [
    "STYLES",
    "STYLE_MULTIPLIER_BY_REGIME",
    "RegimeGateComponent",
    "apply_regime_style_gate",
    "compose_regime",
    "compute_trend_regime",
    "compute_volatility_regime",
]
