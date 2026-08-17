"""ETF-specific feature implementations and feature-bundle assembly."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from ..base import BaseFeature, BaseFeatureProvider
from ..types import (
    DecisionContext,
    FeatureBundle,
    FeatureSpec,
    MarketDataBundle,
    UniverseSnapshot,
)


class R2MomentumFeature(BaseFeature):
    """Annualized log-price slope multiplied by regression R²."""

    def __init__(self, window: int = 20) -> None:
        if window < 5:
            msg = "R2 momentum window must be >= 5"
            raise ValueError(msg)
        self.window = int(window)
        self.spec = FeatureSpec(
            name="etf_r2_momentum",
            params={"window": self.window},
            direction="higher",
            normalization="percentile",
            normalize_within="sleeve",
            missing_policy="exclude",
            min_history=self.window,
        )

    def required_fields(self) -> set[str]:
        return {"close"}

    def required_history(self) -> int:
        return self.window

    def compute(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
    ) -> pd.DataFrame:
        close = _latest_panel(data.panels.get("close"), context.as_of)
        return _latest_values(close, self.window, _r2_momentum)


class CumulativeReturnFeature(BaseFeature):
    """Plain trailing return used as a deliberately simple ETF baseline."""

    def __init__(self, window: int = 20) -> None:
        if window < 1:
            msg = "return window must be >= 1"
            raise ValueError(msg)
        self.window = int(window)
        self.spec = FeatureSpec(
            name=f"return_{self.window}",
            params={"window": self.window},
            direction="higher",
            normalization="percentile",
            normalize_within="sleeve",
            missing_policy="exclude",
            min_history=self.window + 1,
        )

    def required_fields(self) -> set[str]:
        return {"close"}

    def required_history(self) -> int:
        return self.window + 1

    def compute(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
    ) -> pd.DataFrame:
        close = _latest_panel(data.panels.get("close"), context.as_of)
        if close.empty:
            return pd.DataFrame(index=[pd.Timestamp(context.as_of)])
        values = close.iloc[-1] / close.shift(self.window).iloc[-1] - 1.0
        return values.to_frame().T.set_axis([pd.Timestamp(context.as_of)])


class VolatilityFeature(BaseFeature):
    """Annualized log-return volatility; lower values are better."""

    def __init__(self, window: int = 20) -> None:
        if window < 2:
            msg = "volatility window must be >= 2"
            raise ValueError(msg)
        self.window = int(window)
        self.spec = FeatureSpec(
            name=f"volatility_{self.window}",
            params={"window": self.window},
            direction="lower",
            normalization="percentile",
            normalize_within="sleeve",
            missing_policy="exclude",
            min_history=self.window + 1,
        )

    def required_fields(self) -> set[str]:
        return {"close"}

    def required_history(self) -> int:
        return self.window + 1

    def compute(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
    ) -> pd.DataFrame:
        close = _latest_panel(data.panels.get("close"), context.as_of)
        values = {}
        for symbol in close.columns:
            series = close[symbol].dropna().tail(self.window + 1)
            if len(series) < self.window + 1:
                values[symbol] = np.nan
                continue
            values[symbol] = float(np.log(series).diff().dropna().std() * np.sqrt(252))
        return pd.DataFrame([values], index=[pd.Timestamp(context.as_of)])


class BBIDistanceFeature(BaseFeature):
    """Distance of price above a four-window BBI average."""

    def __init__(self, windows: tuple[int, int, int, int] = (3, 6, 12, 24)) -> None:
        if any(window < 2 for window in windows):
            msg = "BBI windows must be >= 2"
            raise ValueError(msg)
        self.windows = tuple(int(window) for window in windows)
        self.spec = FeatureSpec(
            name="bbi_distance",
            params={"windows": self.windows},
            direction="higher",
            normalization="percentile",
            normalize_within="sleeve",
            missing_policy="exclude",
            min_history=max(self.windows),
        )

    def required_fields(self) -> set[str]:
        return {"close"}

    def required_history(self) -> int:
        return max(self.windows)

    def compute(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
    ) -> pd.DataFrame:
        close = _latest_panel(data.panels.get("close"), context.as_of)
        values = {}
        for symbol in close.columns:
            series = close[symbol].dropna()
            if len(series) < max(self.windows):
                values[symbol] = np.nan
                continue
            bbi = np.mean(
                [series.rolling(window).mean().iloc[-1] for window in self.windows]
            )
            values[symbol] = float(series.iloc[-1] / bbi - 1.0) if bbi else np.nan
        return pd.DataFrame([values], index=[pd.Timestamp(context.as_of)])


class PremiumDiscountFeature(BaseFeature):
    """Price/NAV premium using the latest available NAV observation."""

    def __init__(self) -> None:
        self.spec = FeatureSpec(
            name="premium_discount",
            # The selector applies the threshold and deliberately chooses
            # the most negative raw premium.  Do not invert it here.
            direction="neutral",
            normalization="none",
            missing_policy="exclude",
            min_history=2,
        )

    def required_fields(self) -> set[str]:
        return {"close", "nav"}

    def required_history(self) -> int:
        return 2

    def compute(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
    ) -> pd.DataFrame:
        close = _latest_panel(data.panels.get("close"), context.as_of)
        nav = _latest_panel(data.panels.get("nav"), context.as_of)
        if close.empty or nav.empty:
            return pd.DataFrame(index=[pd.Timestamp(context.as_of)])
        known_nav = nav.shift(1).iloc[-1]
        current = close.iloc[-1]
        result = current / known_nav.reindex(current.index) - 1.0
        return result.to_frame().T.set_axis([pd.Timestamp(context.as_of)])


class StandardETFFeatureProvider(BaseFeatureProvider):
    """Compute one-row feature panels and apply declared direction/normalization."""

    def required_fields(self, features: Sequence[BaseFeature]) -> set[str]:
        fields: set[str] = set()
        for feature in features:
            fields.update(feature.required_fields())
        return fields

    def required_history(self, features: Sequence[BaseFeature]) -> int:
        return max((feature.required_history() for feature in features), default=1)

    def compute(
        self,
        context: DecisionContext,
        universe: UniverseSnapshot,
        data: MarketDataBundle,
        features: Sequence[BaseFeature],
    ) -> FeatureBundle:
        values: dict[str, pd.DataFrame] = {}
        valid: dict[str, pd.DataFrame] = {}
        lineage: dict[str, dict[str, object]] = {}
        symbols = list(universe.eligible_symbols)
        for feature in features:
            raw = feature.compute(context, universe, data)
            raw = raw.reindex(columns=symbols)
            valid_mask = raw.notna()
            normalized = _normalize_feature(raw, feature.spec)
            values[feature.spec.name] = normalized
            valid[feature.spec.name] = valid_mask
            lineage[feature.spec.name] = {
                "class": (
                    f"{feature.__class__.__module__}.{feature.__class__.__qualname__}"
                ),
                "spec": {
                    "name": feature.spec.name,
                    "params": dict(feature.spec.params),
                    "direction": feature.spec.direction,
                    "normalization": feature.spec.normalization,
                    "version": feature.spec.version,
                },
            }
        return FeatureBundle(
            values=values,
            effective_at={name: pd.Timestamp(context.as_of) for name in values},
            valid_mask=valid,
            lineage=lineage,
        )


def _latest_panel(panel: pd.DataFrame | None, as_of: pd.Timestamp) -> pd.DataFrame:
    if panel is None or panel.empty:
        return pd.DataFrame()
    result = panel.copy()
    result.index = pd.to_datetime(result.index)
    return result.loc[result.index <= pd.Timestamp(as_of)].sort_index()


def _latest_values(
    panel: pd.DataFrame,
    window: int,
    function: Callable[[np.ndarray], float],
) -> pd.DataFrame:
    values: dict[str, float] = {}
    for symbol in panel.columns:
        series = panel[symbol].dropna().tail(window)
        values[symbol] = (
            float(function(series.to_numpy(dtype=float)))
            if len(series) >= window
            else np.nan
        )
    index = [panel.index[-1]] if len(panel.index) else [pd.NaT]
    return pd.DataFrame([values], index=index)


def _r2_momentum(values: np.ndarray) -> float:
    if len(values) < 5 or np.any(values <= 0) or not np.isfinite(values).all():
        return np.nan
    y = np.log(values)
    x = np.arange(len(y), dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope * x + intercept)
    total = float(np.sum((y - y.mean()) ** 2))
    if total <= 1e-12:
        return np.nan
    r2 = max(0.0, 1.0 - float(np.sum(residual**2)) / total)
    return float((math.exp(slope * 250.0) - 1.0) * r2)


def _normalize_feature(panel: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    result = panel.astype(float).copy()
    if spec.direction == "lower":
        result = -result
    if spec.normalization in {"rank", "percentile"}:
        result = result.rank(axis=1, pct=True, method="average")
    elif spec.normalization in {"zscore", "robust_zscore"}:
        mean = result.mean(axis=1)
        if spec.normalization == "robust_zscore":
            center = result.median(axis=1)
            scale = result.sub(center, axis=0).abs().median(axis=1) * 1.4826
            result = result.sub(center, axis=0).div(scale.replace(0, np.nan), axis=0)
        else:
            result = result.sub(mean, axis=0).div(
                result.std(axis=1).replace(0, np.nan), axis=0
            )
    if spec.missing_policy == "neutral":
        result = result.fillna(
            0.5 if spec.normalization in {"rank", "percentile"} else 0.0
        )
    elif spec.missing_policy == "worst":
        result = result.fillna(0.0)
    return result


__all__ = [
    "BBIDistanceFeature",
    "CumulativeReturnFeature",
    "PremiumDiscountFeature",
    "R2MomentumFeature",
    "StandardETFFeatureProvider",
    "VolatilityFeature",
]
